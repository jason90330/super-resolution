import os
import glob
import json
import time
import random
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from losses import CharbonnierLoss
from metrics import calc_psnr, calc_ssim_y
from post_net import guided_filter_gray
from train import set_seed


class AffineDefogHead(nn.Module):
    """
    PostNet v5 Ultra-Lightweight Physics-Inspired Defog / Dehaze Head (340 params, ~0.1 ms, INT8-safe):
      Implements AOD-Net / ASM affine reformulation at 128x128:
        J(x) = clamp(a(x) * I(x) + b_BGR(x), 0, 1)
      - Conv 3x3 (3 -> 8) + ReLU          : 224 params
      - DWConv 3x3 (8 -> 8) + ReLU        :  80 params
      - Conv 1x1 (8 -> 4, zero-init)      :  36 params (1ch contrast a + 3ch BGR airlight offset b)
      - v3 Guardrail: Pad(replicate,2) + AvgPool 5x5
      - Bilinear 2x upsample -> 256x256
    Zero-initialized so defog_strength=0.0 is bit-exact identity!
    """

    def __init__(self, a_min: float = 0.75, a_max: float = 2.60, b_min: float = -0.75, b_max: float = 0.35):
        super().__init__()
        self.a_min = a_min
        self.a_max = a_max
        self.b_min = b_min
        self.b_max = b_max

        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=True)
        self.dwconv = nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1, groups=8, bias=True)
        self.head = nn.Conv2d(8, 4, kernel_size=1, stride=1, padding=0, bias=True)
        self.act = nn.ReLU(inplace=True)

        # Zero-init final head so fresh init / strength=0 -> exact identity
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, img_256: torch.Tensor, strength: float = 1.0, lr_128: torch.Tensor | None = None):
        if lr_128 is None:
            lr_128 = F.avg_pool2d(img_256, kernel_size=2, stride=2)
        feat = self.act(self.conv1(lr_128))
        feat = self.act(self.dwconv(feat))
        ab = self.head(feat)  # (B, 4, H/2, W/2)
        # v3 low-pass guardrail for smooth spatial maps without halo/noise amplification
        ab = F.avg_pool2d(F.pad(ab, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)

        a_128 = (1.0 + strength * ab[:, 0:1]).clamp(self.a_min, self.a_max)
        b_128 = (strength * ab[:, 1:4]).clamp(self.b_min, self.b_max)

        a_256 = F.interpolate(a_128, size=img_256.shape[2:], mode="bilinear", align_corners=False)
        b_256 = F.interpolate(b_128, size=img_256.shape[2:], mode="bilinear", align_corners=False)
        out = (a_256 * img_256 + b_256).clamp(0.0, 1.0)
        return out, a_128, b_128


@torch.no_grad()
def dcp_dehaze_baseline(img_bgr_01: torch.Tensor, omega: float = 0.85, t_min: float = 0.15) -> torch.Tensor:
    """Classic Dark Channel Prior (CVPR 2009) + Guided Filter baseline for apples-to-apples comparison."""
    # img_bgr_01: (1, 3, H, W)
    min_c = img_bgr_01.min(dim=1, keepdim=True)[0]
    dark = -F.max_pool2d(-F.pad(min_c, (7, 7, 7, 7), mode="replicate"), kernel_size=15, stride=1)
    # Top 0.1% brightest pixels in dark channel -> atmospheric light A
    flat_dark = dark.view(-1)
    k = max(1, int(flat_dark.numel() * 0.001))
    _, top_idx = torch.topk(flat_dark, k)
    flat_img = img_bgr_01.view(3, -1)
    A = flat_img[:, top_idx].mean(dim=1).view(1, 3, 1, 1).clamp(0.15, 1.0)

    norm_img = img_bgr_01 / A
    norm_min = norm_img.min(dim=1, keepdim=True)[0]
    t_raw = 1.0 - omega * (-F.max_pool2d(-F.pad(norm_min, (7, 7, 7, 7), mode="replicate"), kernel_size=15, stride=1))
    gray = 0.114 * img_bgr_01[:, 0:1] + 0.587 * img_bgr_01[:, 1:2] + 0.299 * img_bgr_01[:, 2:3]
    t_ref = guided_filter_gray(gray, t_raw, r=16, eps=0.01).clamp(t_min, 1.0)
    J = ((img_bgr_01 - A) / t_ref + A).clamp(0.0, 1.0)
    return J


def _load_bgr(path: str) -> np.ndarray:
    return cv2.imread(path, cv2.IMREAD_COLOR)


class DefogDataset(Dataset):
    def __init__(self, hazy_dir: str, clean_dir: str, patch: int = 256, repeat: int = 12):
        self.patch = patch
        self.repeat = repeat
        h_paths = sorted(glob.glob(os.path.join(hazy_dir, "*.png")))
        c_paths = [os.path.join(clean_dir, os.path.basename(p)) for p in h_paths]
        with ThreadPoolExecutor(max_workers=12) as pool:
            h_imgs = list(pool.map(_load_bgr, h_paths))
            c_imgs = list(pool.map(_load_bgr, c_paths))
        self.pairs = list(zip(h_imgs, c_imgs))
        print(f"[DEFOG DATASET] Cached {len(self.pairs)} hazy/clean pairs in RAM", flush=True)

    def __len__(self):
        return len(self.pairs) * self.repeat

    def __getitem__(self, idx):
        hz, cl = self.pairs[idx % len(self.pairs)]
        h, w = hz.shape[:2]
        ps = self.patch
        y = random.randint(0, h - ps)
        x = random.randint(0, w - ps)
        hz_c = hz[y : y + ps, x : x + ps]
        cl_c = cl[y : y + ps, x : x + ps]
        if random.random() < 0.5:
            hz_c, cl_c = hz_c[:, ::-1, :], cl_c[:, ::-1, :]
        if random.random() < 0.5:
            hz_c, cl_c = hz_c[::-1, :, :], cl_c[::-1, :, :]
        hz_t = torch.from_numpy(np.ascontiguousarray(hz_c)).permute(2, 0, 1).float().div_(255.0)
        cl_t = torch.from_numpy(np.ascontiguousarray(cl_c)).permute(2, 0, 1).float().div_(255.0)
        return hz_t, cl_t


def _to_pil_rgb(t_bgr: torch.Tensor) -> Image.Image:
    arr = (t_bgr.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr)


def save_row_strip(panels: list[tuple[str, Image.Image]], out_path: str):
    w, h = panels[0][1].size
    hdr, gap = 34, 8
    canvas = Image.new("RGB", (w * len(panels) + gap * (len(panels) - 1), h + hdr), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    for k, (title, im) in enumerate(panels):
        x0 = k * (w + gap)
        draw.text((x0 + 10, 10), title, fill=(240, 245, 255))
        canvas.paste(im, (x0, hdr))
    canvas.save(out_path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)

    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    out_run = "/home/jason/Project/SuperResolution/runs/postnet_v5_defog_340p"
    out_vis = "/home/jason/Project/SuperResolution/comparisons/postnet_defog"
    os.makedirs(out_run, exist_ok=True)
    os.makedirs(out_vis, exist_ok=True)

    ds = DefogDataset(os.path.join(root, "train", "hazy"), os.path.join(root, "train", "clean"), patch=256, repeat=12)
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    model = AffineDefogHead().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[POSTNET V5 DEFOG] AffineDefogHead params = {n_params}", flush=True)

    charb = CharbonnierLoss(eps=1e-3).to(device)
    sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    iters = 6000
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=1e-5)

    t0 = time.time()
    it = 0
    model.train()
    while it < iters:
        for hz, cl in loader:
            it += 1
            hz, cl = hz.to(device, non_blocking=True), cl.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred, a128, b128 = model(hz, strength=1.0)
            loss_pix = charb(pred, cl)
            # Sobel edge contrast loss
            gx_p, gx_t = F.conv2d(pred, sx, padding=1, groups=3), F.conv2d(cl, sx, padding=1, groups=3)
            gy_p, gy_t = F.conv2d(pred, sy, padding=1, groups=3), F.conv2d(cl, sy, padding=1, groups=3)
            loss_edge = 0.5 * (F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t))
            # Mild TV smoothness on predicted a, b maps
            loss_tv = (a128[:, :, 1:] - a128[:, :, :-1]).abs().mean() + (a128[:, :, :, 1:] - a128[:, :, :, :-1]).abs().mean()
            loss = loss_pix + 0.15 * loss_edge + 0.01 * loss_tv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()

            if it % 1500 == 0 or it == iters:
                print(f"  [PostNet v5 Defog] iter {it:4d}/{iters} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
            if it >= iters:
                break

    model.eval()
    ckpt_path = os.path.join(out_run, "best_defog_head.pt")
    torch.save(model.state_dict(), ckpt_path)

    # Full validation benchmark by fog category
    val_hazy_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))
    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    stats = {c: {m: {"psnr": [], "ssim": []} for m in ["Hazy Input", "DCP Baseline", "PostNet v5 (340p)"]} for c in cats}
    saved_cat = set()

    with torch.no_grad():
        for hp in val_hazy_paths:
            fname = os.path.basename(hp)
            cat = next(c for c in cats if c in fname)
            cp = os.path.join(root, "val", "clean", fname)
            hz_t = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl_t = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

            dcp_out = dcp_dehaze_baseline(hz_t)
            v5_out, _, _ = model(hz_t, strength=1.0)

            for mname, out_t in [("Hazy Input", hz_t), ("DCP Baseline", dcp_out), ("PostNet v5 (340p)", v5_out)]:
                stats[cat][mname]["psnr"].append(calc_psnr(out_t, cl_t, shave=2, y_only=True))
                stats[cat][mname]["ssim"].append(calc_ssim_y(out_t, cl_t, shave=2))

            if cat not in saved_cat:
                saved_cat.add(cat)
                p_in = calc_psnr(hz_t, cl_t, 2, True)
                p_dcp = calc_psnr(dcp_out, cl_t, 2, True)
                p_v5 = calc_psnr(v5_out, cl_t, 2, True)
                save_row_strip(
                    [
                        (f"1. Input ({p_in:.1f}dB)", _to_pil_rgb(hz_t)),
                        (f"2. DCP Baseline ({p_dcp:.1f}dB)", _to_pil_rgb(dcp_out)),
                        (f"3. PostNet v5 340p ({p_v5:.1f}dB)", _to_pil_rgb(v5_out)),
                        ("4. Clean GT", _to_pil_rgb(cl_t)),
                    ],
                    os.path.join(out_vis, f"val_{cat}_compare.png"),
                )

    summary = {"params": n_params, "train_sec": round(time.time() - t0, 1), "categories": {}}
    print("\n=== PostNet v5 Defog Benchmark (100 Val Images) ===", flush=True)
    for c in cats:
        summary["categories"][c] = {}
        print(f"\n[{c.upper()}]", flush=True)
        for m in ["Hazy Input", "DCP Baseline", "PostNet v5 (340p)"]:
            mp = float(np.mean(stats[c][m]["psnr"]))
            ms = float(np.mean(stats[c][m]["ssim"]))
            summary["categories"][c][m] = {"psnr": round(mp, 2), "ssim": round(ms, 4)}
            print(f"  {m:20s} | Y-PSNR={mp:6.2f} dB | Y-SSIM={ms:.4f}", flush=True)

    # Real Gaming Test: Tarkov night mist preview & Sniper Elite 5 dark mist (defog=0% | 50% | 100%)
    real_imgs = [
        ("tarkov_night", "/home/jason/Project/SuperResolution/data/demo_clips/01_tarkov_night_raid_preview.png"),
        ("sniper_scope", "/home/jason/Project/SuperResolution/data/test/Screenshot from 2026-11-28 21-28-08.png"),
    ]
    with torch.no_grad():
        for tag, rp in real_imgs:
            if not os.path.exists(rp):
                continue
            im = _load_bgr(rp)
            # Center 512x512 crop for crisp 1:1 inspection
            H, W = im.shape[:2]
            crop = im[H // 2 - 256 : H // 2 + 256, W // 2 - 256 : W // 2 + 256]
            t = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            o50, _, _ = model(t, strength=0.5)
            o100, _, _ = model(t, strength=1.0)
            save_row_strip(
                [
                    ("Original (Defog 0%)", _to_pil_rgb(t)),
                    ("PostNet v5 (Defog 50%)", _to_pil_rgb(o50)),
                    ("PostNet v5 (Defog 100%)", _to_pil_rgb(o100)),
                ],
                os.path.join(out_vis, f"real_game_{tag}_defog_knob.png"),
            )

    with open(os.path.join(out_vis, "metrics_defog_v5.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[DONE] Saved metrics & visual strips to {out_vis}", flush=True)


if __name__ == "__main__":
    main()
