import os
import glob
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from losses import CharbonnierLoss
from metrics import calc_psnr, calc_ssim_y
from train import set_seed
from train_postnet_defog import DefogDataset, _load_bgr
from train_unicolor_ms_v2 import chroma_l1_loss


class UniColorNoGlobal(nn.Module):
    """
    Production Tile-Independent Stage 2 Unified Color Enhancer (Option B):
      - ZERO GlobalAvgPool / g_ctx (100% tile-independent, NO cross-tile state or 1-Frame Pipelining!)
      - Serial after Stage 1 SR y_sub (128x128x12) -> BFS Peak TCM = 448 KB << 768 KB, ZERO 256^2 ops!
      - Local Enhance runs SERIALLY on post-defog m1 (128x128x3) via the proven 117-param PostNet v4
        LocalGainHead (Conv3x3 3->4 + ReLU + Conv1x1 4->1 + AvgPool5x5) -> ZERO dark-scene domain shift
        and ZERO medium-bright floor overexposure!
      - 5 independent runtime knobs (defog, gamma, sat, contrast, local) with BIT-EXACT IDENTITY at (0,1,1,1,0).
      - ch_ctx=12 -> 2,873 params (INT4 1.40 KB, smaller than Old v5-MS+PostNet's 3,532!)
      - ch_ctx=24 -> 7,745 params (INT4 3.78 KB)
    """

    def __init__(self, ch_loc: int = 8, ch_ctx: int = 12, defog_smooth_k: int = 5):
        super().__init__()
        self.ch_loc = ch_loc
        self.ch_ctx = ch_ctx
        self.defog_smooth_k = defog_smooth_k

        # Multi-scale local defog encoder (128x128x8 + 32x32xch_ctx -> 128x128x8)
        self.local_in = nn.Conv2d(4, ch_loc, kernel_size=3, stride=1, padding=1)
        self.ctx1 = nn.Conv2d(ch_loc, ch_ctx, kernel_size=3, stride=1, padding=1)
        self.ctx2 = nn.Conv2d(ch_ctx, ch_ctx, kernel_size=3, stride=1, padding=1)
        self.ctx_proj = nn.Conv2d(ch_ctx, ch_loc, kernel_size=1, stride=1, padding=0)
        self.fuse = nn.Conv2d(ch_loc * 2, ch_loc, kernel_size=1, stride=1, padding=0)
        self.head_defog = nn.Conv2d(ch_loc, 4, kernel_size=1, stride=1, padding=0)

        # Proven 117-param PostNet v4 LocalGainHead applied serially on post-defog m1 (128x128x3)
        # Peak live TCM during local_s: y_sub(192) + a1/b1(64) + m1(48) + h4(64) = 368 KB << 448 KB!
        self.local_s = nn.Conv2d(3, 4, kernel_size=3, stride=1, padding=1, bias=True)
        self.local_g = nn.Conv2d(4, 1, kernel_size=1, stride=1, padding=0, bias=True)

        self.act = nn.ReLU(inplace=True)
        nn.init.zeros_(self.head_defog.weight)
        nn.init.zeros_(self.head_defog.bias)
        nn.init.zeros_(self.local_g.weight)
        nn.init.zeros_(self.local_g.bias)

    def load_postnet_v4_local_head(self, ckpt_path: str):
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.local_s.weight.data.copy_(sd["local_s.weight"])
        self.local_s.bias.data.copy_(sd["local_s.bias"])
        self.local_g.weight.data.copy_(sd["local_g.weight"])
        self.local_g.bias.data.copy_(sd["local_g.bias"])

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

        m_128 = y_sub.view(b, 3, 4, h, w).mean(dim=2)

        # 1. Defog (pure local multi-scale, zero g_ctx, zero 256^2 ops)
        if defog != 0.0:
            min_c = m_128.min(dim=1, keepdim=True)[0]
            dark = -F.max_pool2d(-F.pad(min_c, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
            f_loc = self.act(self.local_in(torch.cat([m_128, dark], dim=1)))  # 128x128x8 (128 KB)
            f_ds = F.avg_pool2d(f_loc, kernel_size=4, stride=4)               # 32x32x8 (8 KB)
            c1 = self.act(self.ctx1(f_ds))                                    # 32x32xch_ctx
            c2 = self.act(self.ctx2(c1))                                      # 32x32xch_ctx
            c_out = self.act(self.ctx_proj(c2))                               # 32x32x8 (8 KB)
            f_ctx_up = F.interpolate(c_out, size=(h, w), mode="bilinear", align_corners=False)  # 128x128x8 (128 KB)
            f = self.act(self.fuse(torch.cat([f_loc, f_ctx_up], dim=1)))      # 128x128x8 (128 KB)
            ab_d = self.head_defog(f)
            pad = self.defog_smooth_k // 2
            ab_d = F.avg_pool2d(F.pad(ab_d, (pad, pad, pad, pad), mode="replicate"), kernel_size=self.defog_smooth_k, stride=1)
            a1 = (1.0 + defog * ab_d[:, 0:1]).clamp(0.70, 3.00)
            b1 = (defog * ab_d[:, 1:4]).clamp(-0.85, 0.40)
            m1 = (a1 * m_128 + b1).clamp(0.0, 1.0)
        else:
            a1 = torch.ones((b, 1, h, w), device=y_sub.device, dtype=y_sub.dtype)
            b1 = torch.zeros((b, 3, h, w), device=y_sub.device, dtype=y_sub.dtype)
            m1 = m_128

        # 2. Gamma local linearization on post-defog m1
        if gamma != 1.0:
            alpha = (1.0 - gamma) * 1.5
            m_g = m1
            for _ in range(2):
                m_g = (m_g + alpha * m_g * (1.0 - m_g)).clamp(0.0, 1.0)
            g_gamma = (m_g / m1.clamp(min=1e-3)).clamp(0.50, 2.40)
            g_gamma = torch.where(m1 < 2e-3, torch.ones_like(g_gamma), g_gamma)
        else:
            g_gamma = 1.0

        # 3. Serial 117-param PostNet v4 LocalGainHead on post-defog m1 (f already freed -> 368 KB peak!)
        if local != 0.0:
            h_loc = self.local_g(self.act(self.local_s(m1)))
            g_loc = (1.0 + local * h_loc).clamp(0.75, 2.20)
            g_loc = F.avg_pool2d(F.pad(g_loc, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
        else:
            g_loc = 1.0

        # 4. Exact Multiplicative Composition in 128x128x12 Subpixel space
        g_total = g_loc * g_gamma
        a_128 = (g_total * a1).expand(b, 3, h, w).clamp(0.50, 3.50)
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
    out_run = "/home/jason/Project/SuperResolution/runs/unicolor_noglobal_lite"
    out_vis = "/home/jason/Project/SuperResolution/comparisons/old_vs_noglobal"
    os.makedirs(out_run, exist_ok=True)
    os.makedirs(out_vis, exist_ok=True)

    # Lite 12ch (2,873 params, INT4 = 1.40 KB, AvgPool 5x5 like Old v5-MS for smooth tiling)
    model = UniColorNoGlobal(ch_loc=8, ch_ctx=12, defog_smooth_k=5).to(device)
    model.load_postnet_v4_local_head(
        "/home/jason/Project/SuperResolution/runs/postnet_v4_dark_hump_fast128_relu/best_postnet_head.pt"
    )
    # Freeze the proven PostNet v4 117-param local head (0 gradient conflict!)
    for name, p in model.named_parameters():
        if name.startswith("local_s") or name.startswith("local_g"):
            p.requires_grad = False

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[UNICOLOR NO-GLOBAL LITE] ch_loc=8, ch_ctx=12 + PostNet-v4 117p | total params = {n_params} (INT4 = {n_params/2/1024:.2f} KB)", flush=True)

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

    t0 = time.time()
    s1_iters = 6000
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s1_iters, eta_min=1e-5)

    it = 0
    model.train()
    while it < s1_iters:
        for hz, cl in loader:
            it += 1
            hz, cl = hz.to(device, non_blocking=True), cl.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            o_df = model(hz, defog=1.0, gamma=1.0, sat=1.0, contrast=1.0, local=0.0)
            loss = charb(o_df, cl) + 0.15 * edge_l1(o_df, cl) + 0.15 * chroma_l1_loss(o_df, cl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            if it % 2000 == 0 or it == s1_iters:
                print(f"  [NoGlobal-Lite] iter {it:4d}/{s1_iters} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
            if it >= s1_iters:
                break

    model.eval()
    torch.save(model.state_dict(), os.path.join(out_run, "best_unicolor_noglobal_lite.pt"))

    # Also save upgraded 24ch checkpoint combining already-trained 24ch defog + PostNet v4 117p local head!
    m24 = UniColorNoGlobal(ch_loc=8, ch_ctx=24, defog_smooth_k=3).to(device).eval()
    sd24 = torch.load("/home/jason/Project/SuperResolution/runs/unicolor_ms_v2_noglobal/best_unicolor_ms_v2_noglobal.pt", map_location=device, weights_only=True)
    m24_sd = m24.state_dict()
    for k, v in sd24.items():
        if k in m24_sd:
            m24_sd[k].copy_(v)
    m24.load_postnet_v4_local_head(
        "/home/jason/Project/SuperResolution/runs/postnet_v4_dark_hump_fast128_relu/best_postnet_head.pt"
    )
    torch.save(m24.state_dict(), os.path.join(out_run, "best_unicolor_noglobal_24ch.pt"))

    # Quick 100-val benchmark of Lite
    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    val_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))
    stats = {c: {"psnr": [], "ssim": []} for c in cats}
    black_pct = []
    with torch.no_grad():
        for hp in val_paths:
            fn = os.path.basename(hp)
            cat = next(c for c in cats if c in fn)
            cp = os.path.join(root, "val", "clean", fn)
            hz = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            o = model(hz, defog=1.0)
            stats[cat]["psnr"].append(calc_psnr(o, cl, 2, True))
            stats[cat]["ssim"].append(calc_ssim_y(o, cl, 2))
            black_pct.append((o < 0.01).float().mean().item() * 100.0)

    summary = {
        "params": n_params,
        "bfs_peak_tcm_kb": 448,
        "train_sec": round(time.time() - t0, 1),
        "black_pixels_pct": round(float(np.mean(black_pct)), 2),
        "defog_only": {
            c: {"psnr": round(float(np.mean(stats[c]["psnr"])), 2), "ssim": round(float(np.mean(stats[c]["ssim"])), 4)}
            for c in cats
        },
    }
    print("\n=== UniColor NoGlobal-Lite (2,873 params, 448 KB, Serial m1 PostNet-v4 117p) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(out_vis, "metrics_unicolor_noglobal_lite.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
