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


def fast_guided_filter(I_gray: torch.Tensor, p: torch.Tensor, k: int = 11, eps: float = 1e-3) -> torch.Tensor:
    """
    Zero-param Edge-Aware Fast Guided Filter at 128x128:
      - Smooths p inside flat sky/fog (var_I ~ 0) -> zero noise / zero grid artifacts
      - Snaps p sharply to 1-pixel object silhouettes (var_I >> eps) -> eliminates edge bleed!
      - Runs on 4ch ab_raw (64 KB) AFTER f_loc / f_ctx_up / f are freed -> Peak TCM stays 448 KB!
    """
    pad = k // 2

    def box(x):
        return F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="replicate"), kernel_size=k, stride=1)

    mean_I = box(I_gray)
    mean_p = box(p)
    corr_Ip = box(I_gray * p)
    var_I = (box(I_gray * I_gray) - mean_I * mean_I).clamp(min=0.0)
    cov_Ip = corr_Ip - mean_I * mean_p
    A = cov_Ip / (var_I + eps)
    B = mean_p - A * mean_I
    return box(A) * I_gray + box(B)


class UniColorNoGlobalV2(nn.Module):
    """
    Option B v2 (Anti-Halo + Neutral-Color, 2,882 params / INT4 1.41 KB, BFS Peak = 448 KB, ZERO g_ctx):
      Fixes BOTH failure modes diagnosed in Option B v1:
        1. Neutral-Color Guardrail: head_defog predicts 1ch a + 1ch b_gray + 3ch bounded color shift
           b_BGR = b_gray + clamp(db_color, -0.05, +0.05) -> eliminates purple/magenta sky cast on real dashcams!
        2. Anti-Halo / Anti-Ringing:
           - Pixel-exact min_c (0 dilation!) at 128x128 (removes MinPool 5x5 dark-object bleed into sky)
           - Fast Guided Filter (k=11, eps=1e-3, 0 params) replacing blind AvgPool 5x5 -> edge-aligned ab!
           - Trained with Multi-Scale Sobel (1x + 1/4x + 1/16x) + Edge-Stopped TV on (a, b) to crush 28px halo rings!
        3. Keeps Serial m1 -> PostNet-v4 117p LocalGainHead & BIT-EXACT (0,1,1,1,0) identity.
    """

    def __init__(self, ch_loc: int = 8, ch_ctx: int = 12, gf_k: int = 11, gf_eps: float = 1e-3, color_bound: float = 0.05):
        super().__init__()
        self.ch_loc = ch_loc
        self.ch_ctx = ch_ctx
        self.gf_k = gf_k
        self.gf_eps = gf_eps
        self.color_bound = color_bound

        self.local_in = nn.Conv2d(4, ch_loc, kernel_size=3, stride=1, padding=1)
        self.ctx1 = nn.Conv2d(ch_loc, ch_ctx, kernel_size=3, stride=1, padding=1)
        self.ctx2 = nn.Conv2d(ch_ctx, ch_ctx, kernel_size=3, stride=1, padding=1)
        self.ctx_proj = nn.Conv2d(ch_ctx, ch_loc, kernel_size=1, stride=1, padding=0)
        self.fuse = nn.Conv2d(ch_loc * 2, ch_loc, kernel_size=1, stride=1, padding=0)
        # 5ch: [da (1ch), b_gray (1ch), db_color_BGR (3ch bounded to +-color_bound)]
        self.head_defog = nn.Conv2d(ch_loc, 5, kernel_size=1, stride=1, padding=0)

        # Proven 117-param PostNet v4 LocalGainHead applied serially on post-defog m1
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
        return_ab: bool = False,
    ):
        b, _, h, w = y_sub.shape
        if defog == 0.0 and gamma == 1.0 and sat == 1.0 and contrast == 1.0 and local == 0.0:
            return (y_sub, None, None, None) if return_ab else y_sub

        m_128 = y_sub.view(b, 3, 4, h, w).mean(dim=2)
        ab_4 = None

        if defog != 0.0:
            # Fix 2a: Pixel-exact min_c (ZERO 5x5 dilation bleed at 128x128!)
            min_c = m_128.min(dim=1, keepdim=True)[0]
            f_loc = self.act(self.local_in(torch.cat([m_128, min_c], dim=1)))
            f_ds = F.avg_pool2d(f_loc, kernel_size=4, stride=4)
            c1 = self.act(self.ctx1(f_ds))
            c2 = self.act(self.ctx2(c1))
            c_out = self.act(self.ctx_proj(c2))
            f_ctx_up = F.interpolate(c_out, size=(h, w), mode="bilinear", align_corners=False)
            f = self.act(self.fuse(torch.cat([f_loc, f_ctx_up], dim=1)))

            raw5 = self.head_defog(f)
            da = raw5[:, 0:1]
            b_gray = raw5[:, 1:2]
            # Fix 1: Zero-mean bounded color correction so neutral fog NEVER turns purple/brown!
            db_col = raw5[:, 2:5]
            db_col = db_col - db_col.mean(dim=1, keepdim=True)
            db_col = self.color_bound * torch.tanh(db_col / max(self.color_bound, 1e-3))
            b_bgr_raw = b_gray + db_col
            ab_raw = torch.cat([da, b_bgr_raw], dim=1)

            # Fix 2b: Edge-Aware Fast Guided Filter replacing blind AvgPool 5x5!
            gray_128 = 0.114 * m_128[:, 0:1] + 0.587 * m_128[:, 1:2] + 0.299 * m_128[:, 2:3]
            ab_4 = fast_guided_filter(gray_128, ab_raw, k=self.gf_k, eps=self.gf_eps)

            a1 = (1.0 + defog * ab_4[:, 0:1]).clamp(0.70, 2.60)
            b1 = (defog * ab_4[:, 1:4]).clamp(-0.75, 0.35)
            m1 = (a1 * m_128 + b1).clamp(0.0, 1.0)
        else:
            a1 = torch.ones((b, 1, h, w), device=y_sub.device, dtype=y_sub.dtype)
            b1 = torch.zeros((b, 3, h, w), device=y_sub.device, dtype=y_sub.dtype)
            m1 = m_128

        if gamma != 1.0:
            alpha = (1.0 - gamma) * 1.5
            m_g = m1
            for _ in range(2):
                m_g = (m_g + alpha * m_g * (1.0 - m_g)).clamp(0.0, 1.0)
            g_gamma = (m_g / m1.clamp(min=1e-3)).clamp(0.50, 2.40)
            g_gamma = torch.where(m1 < 2e-3, torch.ones_like(g_gamma), g_gamma)
        else:
            g_gamma = 1.0

        if local != 0.0:
            h_loc = self.local_g(self.act(self.local_s(m1)))
            g_loc = (1.0 + local * h_loc).clamp(0.75, 2.20)
            g_loc = F.avg_pool2d(F.pad(g_loc, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
        else:
            g_loc = 1.0

        g_total = g_loc * g_gamma
        a_128 = (g_total * a1).expand(b, 3, h, w).clamp(0.50, 3.50)
        b_128 = (g_total * b1).clamp(-1.00, 0.60)
        y1 = (a_128.repeat_interleave(4, dim=1) * y_sub + b_128.repeat_interleave(4, dim=1)).clamp(0.0, 1.0)

        if sat != 1.0 or contrast != 1.0:
            y_bgr = y1.view(b, 3, 4, h, w)
            luma = 0.114 * y_bgr[:, 0:1] + 0.587 * y_bgr[:, 1:2] + 0.299 * y_bgr[:, 2:3]
            k1 = contrast * sat
            k2 = contrast * (1.0 - sat)
            k3 = 0.5 * (1.0 - contrast)
            y1 = (k1 * y_bgr + k2 * luma + k3).clamp(0.0, 1.0).view(b, 12, h, w)

        if return_ab:
            return y1, a1, b1, m_128
        return y1

    def forward(
        self,
        img_256: torch.Tensor,
        defog: float = 0.0,
        gamma: float = 1.0,
        sat: float = 1.0,
        contrast: float = 1.0,
        local: float = 0.0,
        return_ab: bool = False,
    ):
        y_sub = F.pixel_unshuffle(img_256, 2)
        if return_ab:
            y_enh_sub, a1, b1, m_128 = self.forward_subpixel(
                y_sub, defog=defog, gamma=gamma, sat=sat, contrast=contrast, local=local, return_ab=True
            )
            return F.pixel_shuffle(y_enh_sub, 2), a1, b1, m_128
        y_enh_sub = self.forward_subpixel(y_sub, defog=defog, gamma=gamma, sat=sat, contrast=contrast, local=local)
        return F.pixel_shuffle(y_enh_sub, 2)


def edge_stopped_tv_loss(a1: torch.Tensor, b1: torch.Tensor, m_128: torch.Tensor, sigma: float = 0.04) -> torch.Tensor:
    """Penalize spatial variation of (a, b) inside flat regions (grad_I ~ 0), while allowing sharp jumps at object edges!"""
    gray = 0.114 * m_128[:, 0:1] + 0.587 * m_128[:, 1:2] + 0.299 * m_128[:, 2:3]
    gx = (gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs()
    gy = (gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs()
    wx = torch.exp(-gx / sigma)
    wy = torch.exp(-gy / sigma)

    ab = torch.cat([a1, b1], dim=1)
    dx = (ab[:, :, :, 1:] - ab[:, :, :, :-1]).abs()
    dy = (ab[:, :, 1:, :] - ab[:, :, :-1, :]).abs()
    return 0.5 * ((wx * dx).mean() + (wy * dy).mean())


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    out_run = "/home/jason/Project/SuperResolution/runs/unicolor_noglobal_v2"
    os.makedirs(out_run, exist_ok=True)

    model = UniColorNoGlobalV2(ch_loc=8, ch_ctx=12, gf_k=11, gf_eps=1e-3, color_bound=0.05).to(device)
    model.load_postnet_v4_local_head(
        "/home/jason/Project/SuperResolution/runs/postnet_v4_dark_hump_fast128_relu/best_postnet_head.pt"
    )
    for name, p in model.named_parameters():
        if name.startswith("local_s") or name.startswith("local_g"):
            p.requires_grad = False

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[OPTION B v2: Anti-Halo + Neutral-Color] total params = {n_params} (INT4 = {n_params/2/1024:.2f} KB)", flush=True)

    with torch.no_grad():
        x_test = torch.rand(1, 3, 256, 256, device=device)
        assert (model(x_test, 0.0, 1.0, 1.0, 1.0, 0.0) - x_test).abs().max().item() == 0.0
    print("[IDENTITY CHECK] (0, 1, 1, 1, 0) max_diff = 0.00000000 (BIT-EXACT!)", flush=True)

    ds = DefogDataset(os.path.join(root, "train", "hazy"), os.path.join(root, "train", "clean"), patch=256, repeat=12)
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    charb = CharbonnierLoss(eps=1e-3).to(device)
    sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    def sobel_l1(p, t):
        return 0.5 * (
            F.l1_loss(F.conv2d(p, sx, padding=1, groups=3), F.conv2d(t, sx, padding=1, groups=3))
            + F.l1_loss(F.conv2d(p, sy, padding=1, groups=3), F.conv2d(t, sy, padding=1, groups=3))
        )

    def multiscale_anti_halo_grad_loss(p, t):
        # 1x catches fine edges; 1/4x and 1/16x directly see 20-32px wide ringing halos as sharp steps!
        l1 = sobel_l1(p, t)
        p4, t4 = F.avg_pool2d(p, 4, 4), F.avg_pool2d(t, 4, 4)
        l4 = sobel_l1(p4, t4)
        p16, t16 = F.avg_pool2d(p4, 4, 4), F.avg_pool2d(t4, 4, 4)
        l16 = sobel_l1(p16, t16)
        return 0.4 * l1 + 0.3 * l4 + 0.3 * l16

    t0 = time.time()
    iters = 6000
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=1e-5)

    it = 0
    model.train()
    while it < iters:
        for hz, cl in loader:
            it += 1
            hz, cl = hz.to(device, non_blocking=True), cl.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            o_df, a1, b1, m_128 = model(hz, defog=1.0, return_ab=True)
            loss = (
                charb(o_df, cl)
                + 0.25 * multiscale_anti_halo_grad_loss(o_df, cl)
                + 0.03 * chroma_l1_loss(o_df, cl)
                + 0.08 * edge_stopped_tv_loss(a1, b1, m_128, sigma=0.04)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            if it % 2000 == 0 or it == iters:
                print(f"  [Option B v2] iter {it:4d}/{iters} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
            if it >= iters:
                break

    model.eval()
    ckpt = os.path.join(out_run, "best_unicolor_noglobal_v2.pt")
    torch.save(model.state_dict(), ckpt)
    print(f"Saved {ckpt} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
