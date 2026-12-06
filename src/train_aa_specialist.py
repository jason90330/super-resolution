import os
import glob
import json
import time
import random
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pyiqa

from models import build_model
from losses import VGGPerceptualLoss
from dataset import load_bgr_uint8
from metrics import calc_psnr, calc_ssim_y, infer_tiled
from quant import QuantWrapper, calibrate_ptq
from train import set_seed
from train_phase2 import ModelEMA
from train_loss_ablation import SharedDIV2KPool
from compare_teachers import to_pil_rgb, save_strip


class AntiAliasingLoss(nn.Module):
    """
    Loss specifically engineered for 1ms Edge Anti-Aliasing + 2x SR:
      1. Edge-Weighted Charbonnier (up to 3.5x weight along sharp edges/diagonals)
      2. Sobel 1st-derivative gradient L1 (crisp edge slopes)
      3. Laplacian 2nd-derivative L1 (eliminates staircasing / jaggies along shallow angles)
    """

    def __init__(self, eps: float = 1e-3, edge_boost: float = 2.5, grad_w: float = 0.12, lap_w: float = 0.08):
        super().__init__()
        self.eps2 = eps * eps
        self.edge_boost = edge_boost
        self.grad_w = grad_w
        self.lap_w = lap_w

        sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]).view(1, 1, 3, 3)
        sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]).view(1, 1, 3, 3)
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
        self.register_buffer("sx", sx.repeat(3, 1, 1, 1))
        self.register_buffer("sy", sy.repeat(3, 1, 1, 1))
        self.register_buffer("lap", lap.repeat(3, 1, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        tx = F.conv2d(target, self.sx, padding=1, groups=3)
        ty = F.conv2d(target, self.sy, padding=1, groups=3)
        with torch.no_grad():
            edge_mag = torch.sqrt(tx * tx + ty * ty + 1e-8).mean(dim=1, keepdim=True)
            w = 1.0 + self.edge_boost * (edge_mag * 2.5).clamp(0.0, 1.0)

        charb = (w * torch.sqrt((pred - target) ** 2 + self.eps2)).mean()

        px = F.conv2d(pred, self.sx, padding=1, groups=3)
        py = F.conv2d(pred, self.sy, padding=1, groups=3)
        grad_loss = 0.5 * (F.l1_loss(px, tx) + F.l1_loss(py, ty))

        pl = F.conv2d(pred, self.lap, padding=1, groups=3)
        tl = F.conv2d(target, self.lap, padding=1, groups=3)
        lap_loss = F.l1_loss(pl, tl)

        return charb + self.grad_w * grad_loss + self.lap_w * lap_loss


def _load_pair(args):
    return load_bgr_uint8(args[0]), load_bgr_uint8(args[1])


class AASpecialistDataset(Dataset):
    """
    3-Source Anti-Aliasing Training Mix:
      - 30% Procedural 8x-SSAA Synthetic Vector Pairs (1-spp aliased LR -> 4x-Area SSAA HR)
      - 55% Edge-Biased DIV2K Crops with Point-Sampled / No-AA Aliasing LR (no heavy noise/JPEG!)
      - 15% Clean Bicubic DIV2K Pairs (keeps clean sharpness)
    """

    def __init__(self, div2k_pool: SharedDIV2KPool, synth_root: str, lr_patch: int = 128, scale: int = 2, length: int = 20000):
        super().__init__()
        self.div2k = div2k_pool.triplets
        self.lr_patch = lr_patch
        self.scale = scale
        self.length = length

        lr_paths = sorted(glob.glob(os.path.join(synth_root, "LR", "*.png")))
        tasks = [(lp, os.path.join(synth_root, "HR", os.path.basename(lp))) for lp in lr_paths]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=12) as pool:
            self.synth = list(pool.map(_load_pair, tasks))
        print(f"[AA_DATASET] Loaded {len(self.synth)} synthetic 8x-SSAA pairs into RAM in {time.time() - t0:.1f}s", flush=True)

    def __len__(self) -> int:
        return self.length

    def _random_aug(self, *arrs):
        if random.random() < 0.5:
            arrs = tuple(a[:, ::-1, :] for a in arrs)
        if random.random() < 0.5:
            arrs = tuple(a[::-1, :, :] for a in arrs)
        if random.random() < 0.5:
            arrs = tuple(np.transpose(a, (1, 0, 2)) for a in arrs)
        return tuple(np.ascontiguousarray(a) for a in arrs)

    def __getitem__(self, idx: int):
        r = random.random()
        ps = self.lr_patch
        s = self.scale

        # 30% Procedural 8x-SSAA Synthetic AA pairs
        if r < 0.30:
            lr_c, hr_c = self.synth[random.randint(0, len(self.synth) - 1)]
            lr_c, hr_c = self._random_aug(lr_c, hr_c)
            # Tiny realistic sensor jitter 20% of the time (sigma <= 1.2)
            if random.random() < 0.20:
                noise = np.random.normal(0.0, random.uniform(0.3, 1.2), size=lr_c.shape).astype(np.float32)
                lr_c = np.clip(lr_c.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
            lr_t = torch.from_numpy(lr_c).permute(2, 0, 1).float().div_(255.0)
            hr_t = torch.from_numpy(hr_c).permute(2, 0, 1).float().div_(255.0)
            return lr_t, hr_t

        # 70% DIV2K (55% Edge-Biased Point-Sampled Aliasing + 15% Clean Bicubic)
        lr, hr, ref = self.div2k[random.randint(0, len(self.div2k) - 1)]
        lh, lw, _ = lr.shape

        # Edge-biased crop selection: pick best of 3 random crops by gradient energy
        best_y, best_x, best_e = 0, 0, -1.0
        for _ in range(3):
            cy = random.randint(0, lh - ps)
            cx = random.randint(0, lw - ps)
            patch = lr[cy : cy + ps : 4, cx : cx + ps : 4].astype(np.float32)
            e = float(np.abs(patch[:, 1:] - patch[:, :-1]).mean() + np.abs(patch[1:, :] - patch[:-1, :]).mean())
            if e > best_e:
                best_e, best_y, best_x = e, cy, cx

        lr_c = lr[best_y : best_y + ps, best_x : best_x + ps]
        hr_c = hr[best_y * s : (best_y + ps) * s, best_x * s : (best_x + ps) * s]
        ref_c = ref[best_y * s : (best_y + ps) * s, best_x * s : (best_x + ps) * s]
        lr_c, hr_c, ref_c = self._random_aug(lr_c, hr_c, ref_c)

        if r < 0.85:
            # Pure aliasing degradation (point-sampled / no-AA), NO heavy noise/JPEG
            mode = random.choices(["point", "bilinear_noaa", "bicubic_noaa"], weights=[0.50, 0.25, 0.25], k=1)[0]
            if mode == "point":
                off = random.choice([0, 1])
                lr_in = hr_c[off::2, off::2].copy()
            else:
                hr_f = torch.from_numpy(hr_c).permute(2, 0, 1).unsqueeze(0).float()
                m = "bilinear" if mode == "bilinear_noaa" else "bicubic"
                lr_f = F.interpolate(hr_f, size=(ps, ps), mode=m, align_corners=False, antialias=False)
                lr_in = lr_f.squeeze(0).clamp(0.0, 255.0).permute(1, 2, 0).numpy().astype(np.uint8)
            if random.random() < 0.20:
                noise = np.random.normal(0.0, random.uniform(0.3, 1.5), size=lr_in.shape).astype(np.float32)
                lr_in = np.clip(lr_in.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
            lr_t = torch.from_numpy(np.ascontiguousarray(lr_in)).permute(2, 0, 1).float().div_(255.0)
            hr_t = 0.75 * torch.from_numpy(hr_c).permute(2, 0, 1).float().div_(255.0) + 0.25 * torch.from_numpy(ref_c).permute(2, 0, 1).float().div_(255.0)
        else:
            # 15% Clean Bicubic保底
            lr_t = torch.from_numpy(lr_c).permute(2, 0, 1).float().div_(255.0)
            hr_t = torch.from_numpy(hr_c).permute(2, 0, 1).float().div_(255.0)

        return lr_t, hr_t


@torch.no_grad()
def eval_aa_val(model, synth_val_root: str, device: torch.device):
    model.eval()
    lr_paths = sorted(glob.glob(os.path.join(synth_val_root, "LR", "*.png")))
    psnrs, ssims, edge_psnrs = [], [], []
    sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    for lp in lr_paths:
        hp = os.path.join(synth_val_root, "HR", os.path.basename(lp))
        lr_t = torch.from_numpy(load_bgr_uint8(lp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        hr_t = torch.from_numpy(load_bgr_uint8(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        pred = infer_tiled(model, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
        psnrs.append(calc_psnr(pred, hr_t, shave=2, y_only=True))
        ssims.append(calc_ssim_y(pred, hr_t, shave=2))
        emag = torch.sqrt(F.conv2d(hr_t, sx, padding=1, groups=3) ** 2 + F.conv2d(hr_t, sy, padding=1, groups=3) ** 2 + 1e-8).mean(dim=1, keepdim=True)
        mask = (emag > 0.15).expand_as(hr_t)
        if mask.sum() > 64:
            mse = ((pred[mask] - hr_t[mask]) ** 2).mean().item()
            edge_psnrs.append(10.0 * np.log10(1.0 / max(mse, 1e-10)))
    return float(np.mean(psnrs)), float(np.mean(ssims)), float(np.mean(edge_psnrs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32_iters", type=int, default=10000)
    parser.add_argument("--qat_iters", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = "/home/jason/Project/SuperResolution/runs/L7_aa_specialist"
    os.makedirs(out_dir, exist_ok=True)
    set_seed(42)

    pool = SharedDIV2KPool("/home/jason/Project/SuperResolution/data/DIV2K", "/home/jason/Project/SuperResolution/data/DIV2K_HR_Refined", scale=2)
    ds = AASpecialistDataset(pool, "/home/jason/Project/SuperResolution/data/AA_Synth/train", lr_patch=128, scale=2, length=20000)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    model = build_model("exp0_baseline").to(device)
    model.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/exp0_baseline/best_deployed.pt", map_location=device, weights_only=True))
    ema = ModelEMA(model, decay=0.999)

    aa_crit = AntiAliasingLoss(eps=1e-3, edge_boost=2.5, grad_w=0.12, lap_w=0.08).to(device)
    vgg_loss = VGGPerceptualLoss().to(device)
    clipiqa_metric = pyiqa.create_metric("clipiqa+", device=device, as_loss=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.fp32_iters, eta_min=1e-5)

    val_root = "/home/jason/Project/SuperResolution/data/AA_Synth/val"
    p0, s0, e0 = eval_aa_val(model, val_root, device)
    print(f"[L0 baseline on AA_Synth Val] Y-PSNR={p0:.2f} dB | SSIM={s0:.4f} | Edge-PSNR={e0:.2f} dB", flush=True)

    t0 = time.time()
    it = 0
    best_edge = -1.0
    model.train()
    while it < args.fp32_iters:
        for lr, tg in loader:
            it += 1
            lr, tg = lr.to(device, non_blocking=True), tg.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(lr)
            pred_c = pred.clamp(0.0, 1.0)
            loss = aa_crit(pred, tg) + 0.05 * vgg_loss(pred_c, tg)
            if it % 2 == 0:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cscore = clipiqa_metric(pred_c[:, [2, 1, 0]]).mean()
                loss = loss + 0.02 * (1.0 - cscore.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            ema.update(model)

            if it % 2000 == 0 or it == args.fp32_iters:
                vp, vs, ve = eval_aa_val(ema.ema, val_root, device)
                print(
                    f"  [L7_aa_specialist] iter {it:5d}/{args.fp32_iters} | loss={loss.item():.4f} | "
                    f"AA_Val={vp:.2f} dB (SSIM {vs:.4f}, Edge {ve:.2f} dB) | {time.time()-t0:.1f}s",
                    flush=True,
                )
                if ve > best_edge:
                    best_edge = ve
                    torch.save(ema.ema.state_dict(), os.path.join(out_dir, "best_deployed.pt"))
                model.train()
            if it >= args.fp32_iters:
                break

    # Gentle FP32-distilled INT8 QAT
    best_fp32 = build_model("exp0_baseline").to(device)
    best_fp32.load_state_dict(torch.load(os.path.join(out_dir, "best_deployed.pt"), map_location=device, weights_only=True))
    best_fp32.eval()

    qmodel = QuantWrapper(best_fp32).to(device)
    val_lrs = sorted(glob.glob(os.path.join(val_root, "LR", "*.png")))[:16]
    calib_imgs = [torch.from_numpy(load_bgr_uint8(p)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0) for p in val_lrs]
    calibrate_ptq(qmodel, calib_imgs, device)
    qopt = torch.optim.AdamW(qmodel.parameters(), lr=3e-5, weight_decay=1e-5)
    qsch = torch.optim.lr_scheduler.CosineAnnealingLR(qopt, T_max=args.qat_iters, eta_min=1e-6)
    qit = 0
    qmodel.train()
    while qit < args.qat_iters:
        for lr, _ in loader:
            qit += 1
            lr = lr.to(device, non_blocking=True)
            qopt.zero_grad(set_to_none=True)
            pred = qmodel(lr)
            with torch.no_grad():
                fp32_out = best_fp32(lr).clamp(0.0, 1.0)
            loss = aa_crit(pred, fp32_out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qmodel.parameters(), 1.0)
            qopt.step()
            qsch.step()
            if qit >= args.qat_iters:
                break
    qmodel.eval()
    torch.save(qmodel.state_dict(), os.path.join(out_dir, "best_qat.pt"))

    qp, qs, qe = eval_aa_val(qmodel, val_root, device)
    fp, fs, fe = eval_aa_val(best_fp32, val_root, device)
    print(f"[DONE L7_aa_specialist] FP32 AA_Val={fp:.2f}dB (Edge {fe:.2f}dB) | INT8 QAT AA_Val={qp:.2f}dB (Edge {qe:.2f}dB) | total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
