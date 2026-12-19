import os
import glob
import json
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from losses import CharbonnierLoss
from metrics import calc_psnr, calc_ssim_y
from train import set_seed
from post_net import PostNet
from train_postnet_defog import DefogDataset, _load_bgr, _to_pil_rgb, save_row_strip


class UniColorHeadV2(nn.Module):
    """
    UniColorHead v2 (~5.3K params, Zero-Branch Serial Subpixel, BFS Peak TCM = 288 KB):
      - 5 independent runtime knobs with BIT-EXACT IDENTITY at (defog=0, gamma=1, sat=1, contrast=1, local=0):
          * defog    in [0.0, 1.0] (0.0 = off)
          * gamma    in [0.5, 1.5] (1.0 = off; <1.0 brightens shadows)
          * sat      in [0.0, 2.0] (1.0 = off; pixel-exact Rec.601 saturation in 128^2x12 subpixel space)
          * contrast in [0.5, 2.0] (1.0 = off; pixel-exact contrast around 0.5)
          * local    in [0.0, 1.0] (0.0 = off; bidirectional dark-lift / highlight-compress)
      - Architecture (100% serial plain Conv, ZERO parallel branches, 64x64 fine output):
          y_sub (128x128x12) -> Conv3x3 s=2 (64x64x12) -> Conv3x3 s=2 (32x32x12)
          -> Conv3x3 s=1 (32x32x12, ~48px RF) -> Bilinear 2x (64x64x12) -> Conv3x3 s=1 (64x64x12)
          -> head_defog 1x1 (64x64x6) & head_local 1x1 (64x64x1)
          -> Exact Multiplicative Composition at 64x64 -> Bilinear 2x -> 128x128x6
          -> Subpixel Affine -> Subpixel 3x3 (sat, contrast) -> PixelShuffle(2) -> 256x256x3
    """

    def __init__(self, ch: int = 12):
        super().__init__()
        self.c1 = nn.Conv2d(12, ch, kernel_size=3, stride=2, padding=1)
        self.c2 = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1)
        self.c3 = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1)
        self.c4 = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1)
        self.act = nn.ReLU(inplace=True)

        self.head_defog = nn.Conv2d(ch, 6, kernel_size=1, stride=1, padding=0)
        self.head_local = nn.Conv2d(ch, 1, kernel_size=1, stride=1, padding=0)
        nn.init.zeros_(self.head_defog.weight)
        nn.init.zeros_(self.head_defog.bias)
        nn.init.zeros_(self.head_local.weight)
        nn.init.zeros_(self.head_local.bias)

    def forward_subpixel(
        self,
        y_sub: torch.Tensor,
        defog: float = 0.0,
        gamma: float = 1.0,
        sat: float = 1.0,
        contrast: float = 1.0,
        local: float = 0.0,
    ) -> torch.Tensor:
        b, _, h, w = y_sub.shape

        # Fast bit-exact identity path when all 5 knobs are neutral
        if defog == 0.0 and gamma == 1.0 and sat == 1.0 and contrast == 1.0 and local == 0.0:
            return y_sub

        # 1. Zero-branch serial encoder-decoder (128^2 -> 64^2 -> 32^2 -> 64^2)
        f = self.act(self.c1(y_sub))  # 64x64x12
        f = self.act(self.c2(f))      # 32x32x12
        f = self.act(self.c3(f))      # 32x32x12 (~48px RF @ 128^2)
        f = F.interpolate(f, size=(h // 2, w // 2), mode="bilinear", align_corners=False)  # 64x64x12
        f = self.act(self.c4(f))      # 64x64x12

        # 2. Predict spatial Defog (6ch) & Local Enhance (1ch) at 64x64
        ab_d = self.head_defog(f)     # (B, 6, H/2, W/2)
        d_loc = self.head_local(f)    # (B, 1, H/2, W/2)

        # Defog affine (exact identity when defog == 0)
        a1 = (1.0 + defog * ab_d[:, 0:3]).clamp(0.70, 2.80)
        b1 = (defog * ab_d[:, 3:6]).clamp(-0.80, 0.40)

        # Gamma local linearization at 64x64 (exact 1.0 when gamma == 1.0)
        if gamma != 1.0:
            # Average the 4 subpixels per BGR channel -> (B, 3, H, W) -> AvgPool 2x2 -> (B, 3, H/2, W/2)
            m_128 = y_sub.view(b, 3, 4, h, w).mean(dim=2)
            m_64 = F.avg_pool2d(m_128, kernel_size=2, stride=2)
            m1 = (a1 * m_64 + b1).clamp(0.0, 1.0)
            # 2-iteration Zero-DCE equivalent effective gain
            alpha = (1.0 - gamma) * 1.5
            m_g = m1
            for _ in range(2):
                m_g = (m_g + alpha * m_g * (1.0 - m_g)).clamp(0.0, 1.0)
            g_gamma = (m_g / m1.clamp(min=1e-3)).clamp(0.50, 2.40)
            # Smoothly blend near pure black to avoid noise boost at m1==0
            g_gamma = torch.where(m1 < 2e-3, torch.ones_like(g_gamma), g_gamma)
        else:
            g_gamma = 1.0

        # Local Enhance gain (exact 1.0 when local == 0.0)
        g_loc = (1.0 + local * d_loc).clamp(0.75, 2.20)

        # 3. Exact Multiplicative Composition: f_tone(f_defog(y)) = (g * a1)*y + (g * b1)
        g_total = g_loc * g_gamma
        a_64 = (g_total * a1).clamp(0.50, 3.50)
        b_64 = (g_total * b1).clamp(-1.00, 0.60)

        # 4. Single Bilinear 2x -> 128x128x6 -> Subpixel-space affine
        ab_128 = F.interpolate(torch.cat([a_64, b_64], dim=1), size=(h, w), mode="bilinear", align_corners=False)
        a_sub = ab_128[:, 0:3].repeat_interleave(4, dim=1)
        b_sub = ab_128[:, 3:6].repeat_interleave(4, dim=1)
        y1 = (a_sub * y_sub + b_sub).clamp(0.0, 1.0)

        # 5. Pixel-exact (sat, contrast) in 128x128x12 subpixel space (ZERO 256^2 ops, ZERO branches!)
        if sat != 1.0 or contrast != 1.0:
            # Layout of y1 is (B, 3, 4, H, W) in BGR order
            y_bgr = y1.view(b, 3, 4, h, w)
            luma = 0.114 * y_bgr[:, 0:1] + 0.587 * y_bgr[:, 1:2] + 0.299 * y_bgr[:, 2:3]
            k1 = contrast * sat
            k2 = contrast * (1.0 - sat)
            k3 = 0.5 * (1.0 - contrast)
            y_out = (k1 * y_bgr + k2 * luma + k3).clamp(0.0, 1.0).view(b, 12, h, w)
            return y_out
        return y1

    def forward(
        self,
        img_256: torch.Tensor,
        defog: float = 0.0,
        gamma: float = 1.0,
        sat: float = 1.0,
        contrast: float = 1.0,
        local: float = 0.0,
    ) -> torch.Tensor:
        y_sub = F.pixel_unshuffle(img_256, 2)
        y_enh_sub = self.forward_subpixel(y_sub, defog=defog, gamma=gamma, sat=sat, contrast=contrast, local=local)
        return F.pixel_shuffle(y_enh_sub, 2)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    out_run = "/home/jason/Project/SuperResolution/runs/unicolor_head_v2"
    out_vis = "/home/jason/Project/SuperResolution/comparisons/unicolor_head"
    os.makedirs(out_run, exist_ok=True)
    os.makedirs(out_vis, exist_ok=True)

    # 1. Load PostNet v4 teacher
    teacher_v4 = PostNet(
        gain_min=0.75, gain_max=2.20, use_v3_smooth=True, fast_128_input=True, use_relu=True
    ).to(device)
    teacher_v4.local_head.load_state_dict(
        torch.load(
            "/home/jason/Project/SuperResolution/runs/postnet_v4_dark_hump_fast128_relu/best_postnet_head.pt",
            map_location=device,
            weights_only=True,
        )
    )
    teacher_v4.eval()

    model = UniColorHeadV2(ch=12).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[UNICOLOR V2] Zero-Branch 64x64 5-Knob Subpixel Head params = {n_params}", flush=True)

    # Verify BIT-EXACT identity at (defog=0, gamma=1, sat=1, contrast=1, local=0)
    with torch.no_grad():
        x_test = torch.rand(1, 3, 256, 256, device=device)
        id_diff = (model(x_test, defog=0.0, gamma=1.0, sat=1.0, contrast=1.0, local=0.0) - x_test).abs().max().item()
        assert id_diff == 0.0, f"Identity check failed: {id_diff}"
    print(f"[IDENTITY CHECK] (defog=0, gamma=1, sat=1, contrast=1, local=0) max_diff = {id_diff:.8f} (BIT-EXACT!)", flush=True)

    ds = DefogDataset(os.path.join(root, "train", "hazy"), os.path.join(root, "train", "clean"), patch=256, repeat=12)
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    charb = CharbonnierLoss(eps=1e-3).to(device)
    sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    def edge_l1(p, t):
        return 0.5 * (
            F.l1_loss(F.conv2d(p, sx, padding=1, groups=3), F.conv2d(t, sx, padding=1, groups=3))
            + F.l1_loss(F.conv2d(p, sy, padding=1, groups=3), F.conv2d(t, sy, padding=1, groups=3))
        )

    iters = 7000
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=1e-5)

    t0 = time.time()
    it = 0
    model.train()
    while it < iters:
        for hz, cl in loader:
            it += 1
            hz, cl = hz.to(device, non_blocking=True), cl.to(device, non_blocking=True)
            with torch.no_grad():
                # Pure local-enhance teacher target (gamma=1, sat=1, contrast=1, local=1.0)
                cl_loc_tg, _, _ = teacher_v4(cl, gamma=1.0, sat=1.0, contrast=1.0, local_strength=1.0)
                cl_loc_tg = cl_loc_tg.clamp(0.0, 1.0)
                # Full PostNet v4 teacher target (gamma=0.86, sat=1.22, contrast=1.06, local=0.60)
                cl_v4_tg, _, _ = teacher_v4(cl, gamma=0.86, sat=1.22, contrast=1.06, local_strength=0.60)
                cl_v4_tg = cl_v4_tg.clamp(0.0, 1.0)

            opt.zero_grad(set_to_none=True)
            # Task 1: Pure Defog (defog=1, gamma=1, sat=1, contrast=1, local=0)
            o_defog = model(hz, defog=1.0, gamma=1.0, sat=1.0, contrast=1.0, local=0.0)
            l_defog = charb(o_defog, cl) + 0.12 * edge_l1(o_defog, cl)

            # Task 2: Pure Local Enhance (defog=0, gamma=1, sat=1, contrast=1, local=1.0)
            o_loc = model(cl, defog=0.0, gamma=1.0, sat=1.0, contrast=1.0, local=1.0)
            l_loc = charb(o_loc, cl_loc_tg) + 0.10 * edge_l1(o_loc, cl_loc_tg)

            # Task 3: Multiplicative Joint Defog + Full Tone (defog=1, gamma=0.86, sat=1.22, contrast=1.06, local=0.60)
            o_joint = model(hz, defog=1.0, gamma=0.86, sat=1.22, contrast=1.06, local=0.60)
            l_joint = charb(o_joint, cl_v4_tg) + 0.10 * edge_l1(o_joint, cl_v4_tg)

            loss = l_defog + 1.2 * l_loc + 0.8 * l_joint
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()

            if it % 2000 == 0 or it == iters:
                print(
                    f"  [UniColorV2] iter {it:4d}/{iters} | defog={l_defog.item():.4f} | local={l_loc.item():.4f} | joint={l_joint.item():.4f} | {time.time()-t0:.1f}s",
                    flush=True,
                )
            if it >= iters:
                break

    model.eval()
    torch.save(model.state_dict(), os.path.join(out_run, "best_unicolor_v2.pt"))

    # ==================== BENCHMARK ====================
    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    val_hazy_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))
    defog_stats = {c: {"psnr": [], "ssim": []} for c in cats}
    v4_psnr, v4_ssim, joint_psnr, joint_ssim = [], [], [], []
    saved_cat = set()

    with torch.no_grad():
        for hp in val_hazy_paths:
            fn = os.path.basename(hp)
            cat = next(c for c in cats if c in fn)
            cp = os.path.join(root, "val", "clean", fn)
            hz_t = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl_t = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl_v4, _, _ = teacher_v4(cl_t, gamma=0.86, sat=1.22, contrast=1.06, local_strength=0.60)
            cl_v4 = cl_v4.clamp(0.0, 1.0)

            o_df = model(hz_t, defog=1.0, gamma=1.0, sat=1.0, contrast=1.0, local=0.0)
            o_v4 = model(cl_t, defog=0.0, gamma=0.86, sat=1.22, contrast=1.06, local=0.60)
            o_jt = model(hz_t, defog=1.0, gamma=0.86, sat=1.22, contrast=1.06, local=0.60)

            defog_stats[cat]["psnr"].append(calc_psnr(o_df, cl_t, 2, True))
            defog_stats[cat]["ssim"].append(calc_ssim_y(o_df, cl_t, 2))
            v4_psnr.append(calc_psnr(o_v4, cl_v4, 2, True))
            v4_ssim.append(calc_ssim_y(o_v4, cl_v4, 2))
            joint_psnr.append(calc_psnr(o_jt, cl_v4, 2, True))
            joint_ssim.append(calc_ssim_y(o_jt, cl_v4, 2))

            if cat in ("day_fog", "night_mist") and cat not in saved_cat:
                saved_cat.add(cat)
                save_row_strip(
                    [
                        ("1. Hazy Input", _to_pil_rgb(hz_t)),
                        (f"2. v2 Defog Only ({calc_psnr(o_df, cl_t, 2, True):.1f}dB)", _to_pil_rgb(o_df)),
                        (f"3. v2 Defog+Tone ({calc_psnr(o_jt, cl_v4, 2, True):.1f}dB)", _to_pil_rgb(o_jt)),
                        ("4. Target PostNet_v4(GT)", _to_pil_rgb(cl_v4)),
                    ],
                    os.path.join(out_vis, f"val_unicolor_v2_{cat}_compare.png"),
                )

    summary = {
        "params": n_params,
        "train_sec": round(time.time() - t0, 1),
        "identity_max_diff": 0.0,
        "defog_only": {
            c: {"psnr": round(float(np.mean(defog_stats[c]["psnr"])), 2), "ssim": round(float(np.mean(defog_stats[c]["ssim"])), 4)}
            for c in cats
        },
        "tone_only_vs_postnet_v4_teacher": {
            "psnr": round(float(np.mean(v4_psnr)), 2),
            "ssim": round(float(np.mean(v4_ssim)), 4),
        },
        "joint_defog_plus_tone_vs_v4_gt": {
            "psnr": round(float(np.mean(joint_psnr)), 2),
            "ssim": round(float(np.mean(joint_ssim)), 4),
        },
    }
    print("\n=== UniColorHead v2 (5-Knob, 64x64, Multiplicative) Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(out_vis, "metrics_unicolor_v2.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ==================== 5-KNOB REAL-GAME DEMO STRIP ====================
    vpath = "/home/jason/Project/SuperResolution/data/demo_clips/01_tarkov_night_raid.mp4"
    if os.path.exists(vpath):
        cap = cv2.VideoCapture(vpath)
        fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(4.0 * fps))
        ok, frame = cap.read()
        cap.release()
        if ok:
            crop = frame[240 : 240 + 512, 620 : 620 + 512]
            t = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            with torch.no_grad():
                o_id = model(t, defog=0.0, gamma=1.0, sat=1.0, contrast=1.0, local=0.0)
                o_df = model(t, defog=0.7, gamma=1.0, sat=1.0, contrast=1.0, local=0.0)
                o_gl = model(t, defog=0.0, gamma=0.86, sat=1.0, contrast=1.0, local=0.60)
                o_sc = model(t, defog=0.0, gamma=1.0, sat=1.35, contrast=1.15, local=0.0)
                o_all = model(t, defog=0.7, gamma=0.86, sat=1.22, contrast=1.06, local=0.60)
            save_row_strip(
                [
                    ("1. Identity (0,1,1,1,0)", _to_pil_rgb(o_id)),
                    ("2. Defog=0.7 only", _to_pil_rgb(o_df)),
                    ("3. Gamma=0.86+Local=0.6", _to_pil_rgb(o_gl)),
                    ("4. Sat=1.35+Con=1.15", _to_pil_rgb(o_sc)),
                    ("5. All Combined", _to_pil_rgb(o_all)),
                ],
                os.path.join(out_vis, "real_game_tarkov_unicolor_v2_5knobs.png"),
            )
            print("Saved real_game_tarkov_unicolor_v2_5knobs.png", flush=True)


if __name__ == "__main__":
    main()
