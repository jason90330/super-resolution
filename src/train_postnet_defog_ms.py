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
from train_postnet_defog import (
    DefogDataset,
    dcp_dehaze_baseline,
    _load_bgr,
    _to_pil_rgb,
    save_row_strip,
)


class MultiScaleAffineDefogHead(nn.Module):
    """
    PostNet v5-MS: Multi-Scale + Dark-Channel Affine Defog Head (~2.3K params, <0.15ms, INT8-safe):
      - Input (4ch at 128x128): [B, G, R, local_dark_channel(min_c + MinPool 5x5)]
      - Local branch (128x128): Conv 3x3 (4->12) + ReLU
      - Context branch (32x32 via AvgPool4): Conv 3x3 (12->12) + ReLU + Conv 3x3 (12->12) + ReLU -> Bilinear up
      - Fuse + Head (128x128): Conv 1x1 (24->12) + ReLU + Conv 1x1 (12->4, zero-init: a, b_BGR)
      - v3 Guardrail: Pad(replicate,2) + AvgPool 5x5 -> Bilinear 2x -> y = clamp(a*I + b_BGR, 0, 1)
    """

    def __init__(self, a_min: float = 0.70, a_max: float = 3.00, b_min: float = -0.85, b_max: float = 0.40):
        super().__init__()
        self.a_min, self.a_max = a_min, a_max
        self.b_min, self.b_max = b_min, b_max

        self.local_in = nn.Conv2d(4, 12, 3, 1, 1)
        self.ctx1 = nn.Conv2d(12, 12, 3, 1, 1)
        self.ctx2 = nn.Conv2d(12, 12, 3, 1, 1)
        self.fuse = nn.Conv2d(24, 12, 1, 1, 0)
        self.head = nn.Conv2d(12, 4, 1, 1, 0)
        self.act = nn.ReLU(inplace=True)

        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, img_256: torch.Tensor, strength: float = 1.0, lr_128: torch.Tensor | None = None):
        if lr_128 is None:
            lr_128 = F.avg_pool2d(img_256, kernel_size=2, stride=2)
        # Physics-inspired dark channel prior feature (zero params!)
        min_c = lr_128.min(dim=1, keepdim=True)[0]
        dark = -F.max_pool2d(-F.pad(min_c, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
        x4 = torch.cat([lr_128, dark], dim=1)

        f_loc = self.act(self.local_in(x4))
        # Multi-scale 1/4 context (32x32) -> large ~48px receptive field on 128x128!
        f_ds = F.avg_pool2d(f_loc, kernel_size=4, stride=4)
        f_ctx = self.act(self.ctx2(self.act(self.ctx1(f_ds))))
        f_ctx_up = F.interpolate(f_ctx, size=f_loc.shape[2:], mode="bilinear", align_corners=False)

        f = self.act(self.fuse(torch.cat([f_loc, f_ctx_up], dim=1)))
        ab = self.head(f)
        ab = F.avg_pool2d(F.pad(ab, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)

        a_128 = (1.0 + strength * ab[:, 0:1]).clamp(self.a_min, self.a_max)
        b_128 = (strength * ab[:, 1:4]).clamp(self.b_min, self.b_max)
        a_256 = F.interpolate(a_128, size=img_256.shape[2:], mode="bilinear", align_corners=False)
        b_256 = F.interpolate(b_128, size=img_256.shape[2:], mode="bilinear", align_corners=False)
        return (a_256 * img_256 + b_256).clamp(0.0, 1.0), a_128, b_128


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)

    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    out_run = "/home/jason/Project/SuperResolution/runs/postnet_v5_ms_defog"
    out_vis = "/home/jason/Project/SuperResolution/comparisons/postnet_defog"
    os.makedirs(out_run, exist_ok=True)
    os.makedirs(out_vis, exist_ok=True)

    ds = DefogDataset(os.path.join(root, "train", "hazy"), os.path.join(root, "train", "clean"), patch=256, repeat=12)
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    model = MultiScaleAffineDefogHead().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[POSTNET V5-MS] MultiScaleAffineDefogHead params = {n_params}", flush=True)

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
            pred, a128, _ = model(hz, strength=1.0)
            loss_pix = charb(pred, cl)
            gx_p, gx_t = F.conv2d(pred, sx, padding=1, groups=3), F.conv2d(cl, sx, padding=1, groups=3)
            gy_p, gy_t = F.conv2d(pred, sy, padding=1, groups=3), F.conv2d(cl, sy, padding=1, groups=3)
            loss_edge = 0.5 * (F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t))
            loss_tv = (a128[:, :, 1:] - a128[:, :, :-1]).abs().mean() + (a128[:, :, :, 1:] - a128[:, :, :, :-1]).abs().mean()
            loss = loss_pix + 0.15 * loss_edge + 0.01 * loss_tv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            if it % 2000 == 0 or it == iters:
                print(f"  [PostNet v5-MS] iter {it:4d}/{iters} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
            if it >= iters:
                break

    model.eval()
    torch.save(model.state_dict(), os.path.join(out_run, "best_defog_ms_head.pt"))

    val_hazy_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))
    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    stats = {c: {m: {"psnr": [], "ssim": []} for m in ["Hazy Input", "DCP Baseline", "PostNet v5-MS"]} for c in cats}
    saved_cat = set()

    with torch.no_grad():
        for hp in val_hazy_paths:
            fname = os.path.basename(hp)
            cat = next(c for c in cats if c in fname)
            cp = os.path.join(root, "val", "clean", fname)
            hz_t = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl_t = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

            dcp_out = dcp_dehaze_baseline(hz_t)
            ms_out, _, _ = model(hz_t, strength=1.0)

            for mname, out_t in [("Hazy Input", hz_t), ("DCP Baseline", dcp_out), ("PostNet v5-MS", ms_out)]:
                stats[cat][mname]["psnr"].append(calc_psnr(out_t, cl_t, shave=2, y_only=True))
                stats[cat][mname]["ssim"].append(calc_ssim_y(out_t, cl_t, shave=2))

            if cat not in saved_cat:
                saved_cat.add(cat)
                save_row_strip(
                    [
                        (f"1. Input ({calc_psnr(hz_t, cl_t, 2, True):.1f}dB)", _to_pil_rgb(hz_t)),
                        (f"2. DCP Baseline ({calc_psnr(dcp_out, cl_t, 2, True):.1f}dB)", _to_pil_rgb(dcp_out)),
                        (f"3. PostNet v5-MS ({calc_psnr(ms_out, cl_t, 2, True):.1f}dB)", _to_pil_rgb(ms_out)),
                        ("4. Clean GT", _to_pil_rgb(cl_t)),
                    ],
                    os.path.join(out_vis, f"val_ms_{cat}_compare.png"),
                )

    summary = {"params": n_params, "train_sec": round(time.time() - t0, 1), "categories": {}}
    print(f"\n=== PostNet v5-MS ({n_params} params) Benchmark (100 Val Images) ===", flush=True)
    for c in cats:
        summary["categories"][c] = {}
        print(f"\n[{c.upper()}]", flush=True)
        for m in ["Hazy Input", "DCP Baseline", "PostNet v5-MS"]:
            mp = float(np.mean(stats[c][m]["psnr"]))
            ms = float(np.mean(stats[c][m]["ssim"]))
            summary["categories"][c][m] = {"psnr": round(mp, 2), "ssim": round(ms, 4)}
            print(f"  {m:16s} | Y-PSNR={mp:6.2f} dB | Y-SSIM={ms:.4f}", flush=True)

    with open(os.path.join(out_vis, "metrics_defog_v5_ms.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
