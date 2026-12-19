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


class UniColorMS(nn.Module):
    """
    UniColor-MS (2,243 params, Serial Subpixel Stage-2 after SR, BFS Peak TCM = 448 KB << 768 KB):
      Combines Old v5-MS's razor-sharp 128^2 DarkChannel + 32^2 Multi-Scale Context
      with 5 independent runtime knobs (defog, gamma, sat, contrast, local) and ZERO 256^2 ops!

      - Input: y_sub (B, 12, 128, 128) [192 KB]
      - m_128 = mean of 4 subpixels -> 128x128x3 [48 KB]
      - dark  = min_c + MinPool 5x5 -> 128x128x1 [16 KB]
      - local_in: Conv 3x3 (4->8) + ReLU -> 128x128x8 [128 KB]
      - ctx: AvgPool 4x4 (32^2x8) -> Conv 3x3 (8->12)+ReLU -> Conv 3x3 (12->8)+ReLU -> Bilinear 4x (128^2x8 [128 KB])
        * BFS Peak = y_sub (192) + f_loc (128) + f_ctx_up (128) = 448 KB (identical to SR Backbone!)
      - fuse: Conv 1x1 (16->8) + ReLU -> head_defog (8->6) & head_local (8->1) + AvgPool 5x5 guardrail
      - Exact Multiplicative 5-Knob Composition in 128x128x12 Subpixel space -> PixelShuffle(2) -> 256x256x3
      - BIT-EXACT IDENTITY at (defog=0, gamma=1, sat=1, contrast=1, local=0)!
    """

    def __init__(self, ch_loc: int = 8, ch_ctx: int = 12):
        super().__init__()
        self.local_in = nn.Conv2d(4, ch_loc, kernel_size=3, stride=1, padding=1)
        self.ctx1 = nn.Conv2d(ch_loc, ch_ctx, kernel_size=3, stride=1, padding=1)
        self.ctx2 = nn.Conv2d(ch_ctx, ch_loc, kernel_size=3, stride=1, padding=1)
        self.fuse = nn.Conv2d(ch_loc * 2, ch_loc, kernel_size=1, stride=1, padding=0)
        self.head_defog = nn.Conv2d(ch_loc, 6, kernel_size=1, stride=1, padding=0)
        self.head_local = nn.Conv2d(ch_loc, 1, kernel_size=1, stride=1, padding=0)
        self.act = nn.ReLU(inplace=True)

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
        if defog == 0.0 and gamma == 1.0 and sat == 1.0 and contrast == 1.0 and local == 0.0:
            return y_sub

        # 1. Extract 128x128x3 mean RGB + zero-param physical Dark Channel
        m_128 = y_sub.view(b, 3, 4, h, w).mean(dim=2)
        min_c = m_128.min(dim=1, keepdim=True)[0]
        dark = -F.max_pool2d(-F.pad(min_c, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)

        # 2. 128^2 local branch + 32^2 context branch (C=8 -> BFS Peak = 448 KB!)
        f_loc = self.act(self.local_in(torch.cat([m_128, dark], dim=1)))
        f_ds = F.avg_pool2d(f_loc, kernel_size=4, stride=4)
        f_ctx = self.act(self.ctx2(self.act(self.ctx1(f_ds))))
        f_ctx_up = F.interpolate(f_ctx, size=(h, w), mode="bilinear", align_corners=False)

        f = self.act(self.fuse(torch.cat([f_loc, f_ctx_up], dim=1)))

        # 3. Predict defog (6ch) & local (1ch) at 128^2 with v3 AvgPool 5x5 guardrail
        ab_d = self.head_defog(f)
        d_loc = self.head_local(f)
        ab_d = F.avg_pool2d(F.pad(ab_d, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
        d_loc = F.avg_pool2d(F.pad(d_loc, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)

        # Defog affine (exact identity when defog == 0)
        a1 = (1.0 + defog * ab_d[:, 0:3]).clamp(0.70, 2.80)
        b1 = (defog * ab_d[:, 3:6]).clamp(-0.80, 0.40)

        # Gamma local linearization (exact 1.0 when gamma == 1.0)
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

        g_loc = (1.0 + local * d_loc).clamp(0.75, 2.20)

        # 4. Exact Multiplicative Composition in 128x128x12 Subpixel space
        g_total = g_loc * g_gamma
        a_128 = (g_total * a1).clamp(0.50, 3.50)
        b_128 = (g_total * b1).clamp(-1.00, 0.60)
        y1 = (a_128.repeat_interleave(4, dim=1) * y_sub + b_128.repeat_interleave(4, dim=1)).clamp(0.0, 1.0)

        # 5. Pixel-exact (sat, contrast) in 128x128x12 Subpixel space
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
    out_run = "/home/jason/Project/SuperResolution/runs/unicolor_ms"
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

    model = UniColorMS(ch_loc=8, ch_ctx=12).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[UNICOLOR-MS] Serial 128^2/32^2 DarkChannel + 5-Knob params = {n_params}", flush=True)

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
            l_defog = charb(o_defog, cl) + 0.15 * edge_l1(o_defog, cl)

            o_loc = model(cl, defog=0.0, gamma=1.0, sat=1.0, contrast=1.0, local=1.0)
            l_loc = charb(o_loc, cl_loc_tg) + 0.10 * edge_l1(o_loc, cl_loc_tg)

            o_joint = model(hz, defog=1.0, gamma=0.86, sat=1.22, contrast=1.06, local=0.60)
            l_joint = charb(o_joint, cl_v4_tg) + 0.10 * edge_l1(o_joint, cl_v4_tg)

            loss = l_defog + 1.0 * l_loc + 0.6 * l_joint
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()

            if it % 2000 == 0 or it == iters:
                print(
                    f"  [UniColor-MS] iter {it:4d}/{iters} | defog={l_defog.item():.4f} | local={l_loc.item():.4f} | joint={l_joint.item():.4f} | {time.time()-t0:.1f}s",
                    flush=True,
                )
            if it >= iters:
                break

    model.eval()
    torch.save(model.state_dict(), os.path.join(out_run, "best_unicolor_ms.pt"))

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
        "bfs_peak_tcm_kb": 448,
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
    print("\n=== UniColor-MS (2,243 params, BFS 448 KB, 5-Knob) Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(out_vis, "metrics_unicolor_ms.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ==================== HEAD-TO-HEAD VS OLD v5-MS ====================
    old_v5ms = MultiScaleAffineDefogHead().to(device).eval()
    old_v5ms.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/postnet_v5_ms_defog/best_defog_ms_head.pt", map_location=device, weights_only=True))

    for fn in ["0012_day_fog.png", "0000_day_fog.png", "0040_night_mist.png", "0054_night_mist.png"]:
        hp = os.path.join(root, "val", "hazy", fn)
        cp = os.path.join(root, "val", "clean", fn)
        hz = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        cl = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        with torch.no_grad():
            o_old, _, _ = old_v5ms(hz, strength=1.0)
            o_ms = model(hz, defog=1.0)
            o_ms_both = model(hz, defog=1.0, gamma=0.86, sat=1.22, contrast=1.06, local=0.60)
        stem = os.path.splitext(fn)[0]
        save_row_strip(
            [
                (f"1. Old v5-MS ({calc_psnr(o_old, cl, 2, True):.1f}dB)", _to_pil_rgb(o_old)),
                (f"2. UniColor-MS Defog ({calc_psnr(o_ms, cl, 2, True):.1f}dB)", _to_pil_rgb(o_ms)),
                ("3. UniColor-MS Defog+Tone", _to_pil_rgb(o_ms_both)),
                ("4. Clean GT", _to_pil_rgb(cl)),
            ],
            os.path.join(out_vis, f"unicolor_ms_vs_old_{stem}.png"),
        )
        print(f"Saved unicolor_ms_vs_old_{stem}.png", flush=True)


if __name__ == "__main__":
    main()
