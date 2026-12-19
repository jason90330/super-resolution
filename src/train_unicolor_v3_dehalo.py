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
from train_postnet_defog_ms import MultiScaleAffineDefogHead
from train_unicolor_v2 import UniColorHeadV2


class UniColorHeadV3(nn.Module):
    """
    UniColorHead v3 (~5.5K params, Zero-Branch Serial Subpixel + Pixel-Level 1x1 Edge-Aware De-Halo):
      - Same zero-branch serial encoder-decoder (128^2 -> 64^2 -> 32^2 -> 64^2) as v2
      - NEW: Learned Continuous Bilateral Slicing via pure standard Conv 1x1 at 128^2:
          Concat([ab_defog_128 (6ch), m_128 (3ch)]) -> Conv1x1 (9->12) + ReLU -> Conv1x1 (12->6, Zero-Init)
        Uses exact pixel RGB m_128 to snap blurred 64^2 defog boundaries to 1-pixel object silhouettes!
      - 100% standard NPU ops (Conv 3x3 + Conv 1x1 + ReLU + Bilinear), BFS Peak TCM ~336 KB << 768 KB
      - Preserves all 5 independent runtime knobs with BIT-EXACT IDENTITY at (0, 1, 1, 1, 0)!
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

        # Edge-Aware 1x1 De-Halo Refiner at 128x128 (only 198 params, pure standard Conv 1x1 + ReLU!)
        self.refine1 = nn.Conv2d(9, 12, kernel_size=1, stride=1, padding=0)
        self.refine2 = nn.Conv2d(12, 6, kernel_size=1, stride=1, padding=0)

        nn.init.zeros_(self.head_defog.weight)
        nn.init.zeros_(self.head_defog.bias)
        nn.init.zeros_(self.head_local.weight)
        nn.init.zeros_(self.head_local.bias)
        nn.init.zeros_(self.refine2.weight)
        nn.init.zeros_(self.refine2.bias)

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
        if defog == 0.0 and gamma == 1.0 and sat == 1.0 and contrast == 1.0 and local == 0.0:
            return y_sub

        # Pixel-level 128x128x3 mean RGB of the 4 subpixels (used for edge-aware 1x1 de-halo & gamma)
        m_128 = y_sub.view(b, 3, 4, h, w).mean(dim=2)  # (B, 3, H, W)

        # 1. Zero-branch serial encoder-decoder (128^2 -> 64^2 -> 32^2 -> 64^2)
        f = self.act(self.c1(y_sub))
        f = self.act(self.c2(f))
        f = self.act(self.c3(f))
        f = F.interpolate(f, size=(h // 2, w // 2), mode="bilinear", align_corners=False)
        f = self.act(self.c4(f))

        ab_d_64 = self.head_defog(f)   # (B, 6, H/2, W/2)
        d_loc_64 = self.head_local(f)  # (B, 1, H/2, W/2)

        # 2. Upsample coarse defog & local maps to 128x128
        ab_d_128 = F.interpolate(ab_d_64, size=(h, w), mode="bilinear", align_corners=False)
        d_loc_128 = F.interpolate(d_loc_64, size=(h, w), mode="bilinear", align_corners=False)

        # 3. Edge-Aware 1x1 Pixel Refine (snaps blurred 64^2 defog map to 1-pixel foreground silhouette!)
        if defog != 0.0:
            ab_delta = self.refine2(self.act(self.refine1(torch.cat([ab_d_128, m_128], dim=1))))
            ab_d_128 = ab_d_128 + ab_delta

        a1 = (1.0 + defog * ab_d_128[:, 0:3]).clamp(0.70, 2.80)
        b1 = (defog * ab_d_128[:, 3:6]).clamp(-0.80, 0.40)

        # 4. Gamma local linearization at 128x128 (exact 1.0 when gamma == 1.0)
        if gamma != 1.0:
            m1 = (a1 * m_128 + b1).clamp(0.0, 1.0)
            alpha = (1.0 - gamma) * 1.5
            m_g = m1
            for _ in range(2):
                m_g = (m_g + alpha * m_g * (1.0 - m_g)).clamp(0.0, 1.0)
            g_gamma = (m_g / m1.clamp(min=1e-3)).clamp(0.50, 2.40)
            g_gamma = torch.where(m1 < 2e-3, torch.ones_like(g_gamma), g_gamma)
        else:
            g_gamma = 1.0

        g_loc = (1.0 + local * d_loc_128).clamp(0.75, 2.20)

        # 5. Exact Multiplicative Composition in 128x128x12 subpixel space
        g_total = g_loc * g_gamma
        a_128 = (g_total * a1).clamp(0.50, 3.50)
        b_128 = (g_total * b1).clamp(-1.00, 0.60)
        y1 = (a_128.repeat_interleave(4, dim=1) * y_sub + b_128.repeat_interleave(4, dim=1)).clamp(0.0, 1.0)

        # 6. Pixel-exact (sat, contrast) in 128x128x12 subpixel space
        if sat != 1.0 or contrast != 1.0:
            y_bgr = y1.view(b, 3, 4, h, w)
            luma = 0.114 * y_bgr[:, 0:1] + 0.587 * y_bgr[:, 1:2] + 0.299 * y_bgr[:, 2:3]
            k1 = contrast * sat
            k2 = contrast * (1.0 - sat)
            k3 = 0.5 * (1.0 - contrast)
            return (k1 * y_bgr + k2 * luma + k3).clamp(0.0, 1.0).view(b, 12, h, w)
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
    out_run = "/home/jason/Project/SuperResolution/runs/unicolor_head_v3_dehalo"
    out_vis = "/home/jason/Project/SuperResolution/comparisons/unicolor_head"
    os.makedirs(out_run, exist_ok=True)
    os.makedirs(out_vis, exist_ok=True)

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

    model = UniColorHeadV3(ch=12).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[UNICOLOR V3 DE-HALO] params = {n_params}", flush=True)

    with torch.no_grad():
        x_test = torch.rand(1, 3, 256, 256, device=device)
        assert (model(x_test, 0.0, 1.0, 1.0, 1.0, 0.0) - x_test).abs().max().item() == 0.0
    print("[IDENTITY CHECK] (0, 1, 1, 1, 0) max_diff = 0.00000000 (BIT-EXACT!)", flush=True)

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
                cl_loc_tg, _, _ = teacher_v4(cl, gamma=1.0, sat=1.0, contrast=1.0, local_strength=1.0)
                cl_loc_tg = cl_loc_tg.clamp(0.0, 1.0)
                cl_v4_tg, _, _ = teacher_v4(cl, gamma=0.86, sat=1.22, contrast=1.06, local_strength=0.60)
                cl_v4_tg = cl_v4_tg.clamp(0.0, 1.0)

            opt.zero_grad(set_to_none=True)
            o_defog = model(hz, defog=1.0, gamma=1.0, sat=1.0, contrast=1.0, local=0.0)
            l_defog = charb(o_defog, cl) + 0.18 * edge_l1(o_defog, cl)  # stronger edge penalty kills halos!

            o_loc = model(cl, defog=0.0, gamma=1.0, sat=1.0, contrast=1.0, local=1.0)
            l_loc = charb(o_loc, cl_loc_tg) + 0.10 * edge_l1(o_loc, cl_loc_tg)

            o_joint = model(hz, defog=1.0, gamma=0.86, sat=1.22, contrast=1.06, local=0.60)
            l_joint = charb(o_joint, cl_v4_tg) + 0.12 * edge_l1(o_joint, cl_v4_tg)

            loss = l_defog + 1.2 * l_loc + 0.8 * l_joint
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()

            if it % 2000 == 0 or it == iters:
                print(
                    f"  [UniColorV3] iter {it:4d}/{iters} | defog={l_defog.item():.4f} | local={l_loc.item():.4f} | joint={l_joint.item():.4f} | {time.time()-t0:.1f}s",
                    flush=True,
                )
            if it >= iters:
                break

    model.eval()
    torch.save(model.state_dict(), os.path.join(out_run, "best_unicolor_v3.pt"))

    # ==================== BENCHMARK 100 VAL ====================
    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    val_hazy_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))
    defog_stats = {c: {"psnr": [], "ssim": []} for c in cats}
    joint_psnr, joint_ssim = [], []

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
            o_jt = model(hz_t, defog=1.0, gamma=0.86, sat=1.22, contrast=1.06, local=0.60)

            defog_stats[cat]["psnr"].append(calc_psnr(o_df, cl_t, 2, True))
            defog_stats[cat]["ssim"].append(calc_ssim_y(o_df, cl_t, 2))
            joint_psnr.append(calc_psnr(o_jt, cl_v4, 2, True))
            joint_ssim.append(calc_ssim_y(o_jt, cl_v4, 2))

    summary = {
        "params": n_params,
        "train_sec": round(time.time() - t0, 1),
        "defog_only": {
            c: {"psnr": round(float(np.mean(defog_stats[c]["psnr"])), 2), "ssim": round(float(np.mean(defog_stats[c]["ssim"])), 4)}
            for c in cats
        },
        "joint_defog_plus_tone_vs_v4_gt": {
            "psnr": round(float(np.mean(joint_psnr)), 2),
            "ssim": round(float(np.mean(joint_ssim)), 4),
        },
    }
    print("\n=== UniColorHead v3 (Edge-Aware 1x1 De-Halo) Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(out_vis, "metrics_unicolor_v3_dehalo.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ==================== DE-HALO BEFORE/AFTER STRIPS ====================
    old_v5ms = MultiScaleAffineDefogHead().to(device).eval()
    old_v5ms.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/postnet_v5_ms_defog/best_defog_ms_head.pt", map_location=device, weights_only=True))
    v2 = UniColorHeadV2(ch=12).to(device).eval()
    v2.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/unicolor_head_v2/best_unicolor_v2.pt", map_location=device, weights_only=True))

    halo_tests = ["0012_day_fog.png", "0000_day_fog.png", "0040_night_mist.png", "0054_night_mist.png"]
    with torch.no_grad():
        for fn in halo_tests:
            hp = os.path.join(root, "val", "hazy", fn)
            cp = os.path.join(root, "val", "clean", fn)
            hz = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            o_old, _, _ = old_v5ms(hz, strength=1.0)
            o_v2 = v2(hz, defog=1.0)
            o_v3 = model(hz, defog=1.0)
            stem = os.path.splitext(fn)[0]
            save_row_strip(
                [
                    (f"1. Old v5-MS ({calc_psnr(o_old, cl, 2, True):.1f}dB)", _to_pil_rgb(o_old)),
                    (f"2. UniColor v2 Halo ({calc_psnr(o_v2, cl, 2, True):.1f}dB)", _to_pil_rgb(o_v2)),
                    (f"3. UniColor v3 De-Halo ({calc_psnr(o_v3, cl, 2, True):.1f}dB)", _to_pil_rgb(o_v3)),
                    ("4. Clean GT", _to_pil_rgb(cl)),
                ],
                os.path.join(out_vis, f"dehalo_v2_vs_v3_{stem}.png"),
            )
            print(f"Saved dehalo_v2_vs_v3_{stem}.png", flush=True)


if __name__ == "__main__":
    main()
