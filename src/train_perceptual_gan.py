import os
import io
import glob
import json
import time
import random
import argparse
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import Dataset, DataLoader
import pyiqa

from models import build_model
from losses import DarkFreqEdgeLoss, VGGPerceptualLoss
from dataset import load_bgr_uint8
from metrics import calc_psnr, calc_ssim_y, infer_tiled
from quant import QuantWrapper, calibrate_ptq
from train import set_seed
from train_phase2 import ModelEMA
from train_loss_ablation import SharedDIV2KPool, build_fixed_degraded_val, eval_model_on_val
from compare_teachers import to_pil_rgb, save_strip


def apply_balanced_degradation(lr_clean_bgr: np.ndarray, hr_clean_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Balanced real-world degradation designed to avoid over-smoothing on tiny 25.8K-param models:
      - 40% Clean Bicubic (preserves razor-sharp high-frequency micro-texture)
      - 60% Mild-to-Moderate Real Degradation:
          * 35% non-antialiased jaggies (bilinear/bicubic noaa, mild nearest)
          * 45% realistic dark/game sensor noise (sigma 0.5..4.5)
          * 40% realistic streaming JPEG (q 72..95)
    """
    if rng.random() < 0.40:
        return lr_clean_bgr.copy()

    lh, lw, _ = lr_clean_bgr.shape
    lr = lr_clean_bgr.copy()

    if rng.random() < 0.35:
        mode = rng.choices(["bilinear_noaa", "bicubic_noaa", "nearest"], weights=[0.45, 0.45, 0.10], k=1)[0]
        hr_t = torch.from_numpy(hr_clean_bgr).permute(2, 0, 1).unsqueeze(0).float()
        if mode == "nearest":
            lr_t = F.interpolate(hr_t, size=(lh, lw), mode="nearest")
        elif mode == "bilinear_noaa":
            lr_t = F.interpolate(hr_t, size=(lh, lw), mode="bilinear", align_corners=False, antialias=False)
        else:
            lr_t = F.interpolate(hr_t, size=(lh, lw), mode="bicubic", align_corners=False, antialias=False)
        lr = lr_t.squeeze(0).clamp(0.0, 255.0).permute(1, 2, 0).numpy().astype(np.uint8)

    if rng.random() < 0.45:
        sigma = rng.uniform(0.5, 4.5)
        noise = np.random.normal(0.0, sigma, size=lr.shape).astype(np.float32)
        if rng.random() < 0.5:
            noise = np.repeat(noise[:, :, :1], 3, axis=2)
        lr = np.clip(lr.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    if rng.random() < 0.40:
        q = rng.randint(72, 95)
        buf = io.BytesIO()
        Image.fromarray(lr[:, :, ::-1]).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        lr = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()

    return lr


class BalancedPerceptualDataset(Dataset):
    def __init__(self, pool: SharedDIV2KPool, hr_weight: float = 0.75, lr_patch: int = 128, scale: int = 2, repeat: int = 25):
        super().__init__()
        self.triplets = pool.triplets
        self.hr_weight = hr_weight
        self.lr_patch = lr_patch
        self.scale = scale
        self.repeat = repeat

    def __len__(self) -> int:
        return len(self.triplets) * self.repeat

    def __getitem__(self, idx: int):
        lr, hr, ref = self.triplets[idx % len(self.triplets)]
        lh, lw, _ = lr.shape
        ps = self.lr_patch
        y = random.randint(0, lh - ps)
        x = random.randint(0, lw - ps)

        lr_c = lr[y : y + ps, x : x + ps]
        hr_c = hr[y * self.scale : (y + ps) * self.scale, x * self.scale : (x + ps) * self.scale]
        ref_c = ref[y * self.scale : (y + ps) * self.scale, x * self.scale : (x + ps) * self.scale]

        if random.random() < 0.5:
            lr_c, hr_c, ref_c = lr_c[:, ::-1, :], hr_c[:, ::-1, :], ref_c[:, ::-1, :]
        if random.random() < 0.5:
            lr_c, hr_c, ref_c = lr_c[::-1, :, :], hr_c[::-1, :, :], ref_c[::-1, :, :]
        if random.random() < 0.5:
            lr_c = np.transpose(lr_c, (1, 0, 2))
            hr_c = np.transpose(hr_c, (1, 0, 2))
            ref_c = np.transpose(ref_c, (1, 0, 2))

        lr_c = np.ascontiguousarray(lr_c)
        hr_c = np.ascontiguousarray(hr_c)
        ref_c = np.ascontiguousarray(ref_c)

        rng = random.Random(random.randint(0, 2**31 - 1))
        lr_deg = apply_balanced_degradation(lr_c, hr_c, rng=rng)

        lr_t = torch.from_numpy(np.ascontiguousarray(lr_deg)).permute(2, 0, 1).float().div_(255.0)
        hr_t = torch.from_numpy(hr_c).permute(2, 0, 1).float().div_(255.0)
        rf_t = torch.from_numpy(ref_c).permute(2, 0, 1).float().div_(255.0)
        tg_t = self.hr_weight * hr_t + (1.0 - self.hr_weight) * rf_t
        return lr_t, tg_t


class PatchGANDiscriminatorSN(nn.Module):
    """Lightweight Spectral-Normalized PatchGAN Discriminator for crisp high-freq SR."""

    def __init__(self, in_ch: int = 3, base: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_ch, base, 3, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base, base, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base, base * 2, 3, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 2, base * 2, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 2, base * 4, 3, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 4, base * 4, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 4, 1, 3, 1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def ldl_artifact_loss(pred: torch.Tensor, pred_ema: torch.Tensor, target: torch.Tensor, k: int = 7) -> torch.Tensor:
    """
    Local Discriminative Learning (CVPR 2022) artifact suppression loss:
    Penalizes pixels where local residual variance increases relative to EMA baseline (fake GAN noise),
    while letting real sharp edges pass freely!
    """
    with torch.no_grad():
        res = (pred.detach() - pred_ema.detach()).abs()
        pad = k // 2
        mean = F.avg_pool2d(res, k, stride=1, padding=pad)
        var = F.avg_pool2d((res - mean) ** 2, k, stride=1, padding=pad)
        # Pixel-wise artifact weight proportional to excess local std
        w_art = torch.sqrt(var + 1e-8).clamp(0.0, 0.25) * 4.0
    return (w_art * F.l1_loss(pred, target, reduction="none")).mean()


def train_gan_experiment(
    exp_name: str,
    pool: SharedDIV2KPool,
    val_items,
    vgg_loss: VGGPerceptualLoss,
    clipiqa_metric,
    device: torch.device,
    gan_weight: float = 0.015,
    vgg_weight: float = 0.15,
    ldl_weight: float = 1.0,
    clip_weight: float = 0.0,
    fp32_iters: int = 8000,
    qat_iters: int = 1500,
    batch_size: int = 16,
    base_ckpt: str = "/home/jason/Project/SuperResolution/runs/exp0_baseline/best_deployed.pt",
):
    out_dir = f"/home/jason/Project/SuperResolution/runs/{exp_name}"
    os.makedirs(out_dir, exist_ok=True)
    set_seed(42)

    G = build_model("exp0_baseline").to(device)
    G.load_state_dict(torch.load(base_ckpt, map_location=device, weights_only=True), strict=True)
    ema = ModelEMA(G, decay=0.999)

    D = PatchGANDiscriminatorSN(in_ch=3, base=64).to(device)

    ds = BalancedPerceptualDataset(pool, hr_weight=0.75, lr_patch=128, scale=2, repeat=25)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    pix_crit = DarkFreqEdgeLoss(eps=1e-3, dark_boost=1.0, fft_weight=0.05, edge_weight=0.08).to(device)
    opt_G = torch.optim.AdamW(G.parameters(), lr=2e-4, weight_decay=1e-4)
    opt_D = torch.optim.AdamW(D.parameters(), lr=1e-4, betas=(0.5, 0.99), weight_decay=1e-4)
    sch_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=fp32_iters, eta_min=1e-5)
    sch_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=fp32_iters, eta_min=1e-5)

    print(
        f"\n{'='*74}\n[START {exp_name}] vgg_w={vgg_weight} | gan_w={gan_weight} | ldl_w={ldl_weight} | clip_w={clip_weight} | iters={fp32_iters}+{qat_iters}\n{'='*74}",
        flush=True,
    )
    t0 = time.time()
    it = 0
    G.train()
    D.train()

    while it < fp32_iters:
        for lr, tg in loader:
            it += 1
            lr = lr.to(device, non_blocking=True)
            tg = tg.to(device, non_blocking=True)

            # 1. Update Discriminator D (Hinge loss)
            opt_D.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake_det = G(lr).clamp(0.0, 1.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d_real = D(tg)
                d_fake = D(fake_det)
                loss_D = 0.5 * (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())
            loss_D.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
            opt_D.step()
            sch_D.step()

            # 2. Update Generator G
            opt_G.zero_grad(set_to_none=True)
            pred = G(lr)
            pred_c = pred.clamp(0.0, 1.0)

            loss_pix = pix_crit(pred, tg)
            loss_vgg = vgg_loss(pred_c, tg)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_gan = -D(pred_c).mean()

            loss_G = loss_pix + vgg_weight * loss_vgg + gan_weight * loss_gan.float()

            if ldl_weight > 0.0:
                with torch.no_grad():
                    pred_ema = ema.ema(lr).clamp(0.0, 1.0)
                loss_G = loss_G + ldl_weight * ldl_artifact_loss(pred_c, pred_ema, tg)

            # Differentiable CLIPIQA+ reward (apply every 2nd iter for speed & stability)
            if clip_weight > 0.0 and (it % 2 == 0):
                # Convert BGR -> RGB in [0,1]
                pred_rgb = pred_c[:, [2, 1, 0], :, :]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    clip_score = clipiqa_metric(pred_rgb).mean()
                loss_G = loss_G + clip_weight * (1.0 - clip_score.float())

            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            opt_G.step()
            sch_G.step()
            ema.update(G)

            if it % 2000 == 0 or it == fp32_iters:
                res_deg = eval_model_on_val(ema.ema, val_items[:20], device, vgg_loss=None, use_degraded=True)
                res_cln = eval_model_on_val(ema.ema, val_items[:20], device, vgg_loss=None, use_degraded=False)
                dt = time.time() - t0
                print(
                    f"  [{exp_name}] iter {it:5d}/{fp32_iters} | G={loss_G.item():.4f} D={loss_D.item():.4f} | "
                    f"Deg20={res_deg['y_psnr']:.2f}dB Clean20={res_cln['y_psnr']:.2f}dB | {dt:.1f}s",
                    flush=True,
                )
                G.train()
            if it >= fp32_iters:
                break

    torch.save(ema.ema.state_dict(), os.path.join(out_dir, "best_deployed.pt"))

    # Gentle INT8 QAT (1,500 iters, pixel + VGG only for ultra-stable quantization!)
    best_fp32 = build_model("exp0_baseline").to(device)
    best_fp32.load_state_dict(torch.load(os.path.join(out_dir, "best_deployed.pt"), map_location=device, weights_only=True))
    best_fp32.eval()

    qmodel = QuantWrapper(best_fp32).to(device)
    calib_imgs = [torch.from_numpy(x[2]).permute(2, 0, 1).unsqueeze(0).float().div_(255.0) for x in val_items[:16]]
    calibrate_ptq(qmodel, calib_imgs, device)
    qopt = torch.optim.AdamW(qmodel.parameters(), lr=3e-5, weight_decay=1e-5)
    qsch = torch.optim.lr_scheduler.CosineAnnealingLR(qopt, T_max=qat_iters, eta_min=1e-6)
    qit = 0
    qmodel.train()
    while qit < qat_iters:
        for lr, tg in loader:
            qit += 1
            lr, tg = lr.to(device, non_blocking=True), tg.to(device, non_blocking=True)
            qopt.zero_grad(set_to_none=True)
            pred = qmodel(lr)
            # Distill from FP32 perceptual EMA teacher during QAT so INT8 keeps the exact perceptual sharpness!
            with torch.no_grad():
                fp32_out = best_fp32(lr).clamp(0.0, 1.0)
            loss = pix_crit(pred, fp32_out) + 0.05 * vgg_loss(pred.clamp(0.0, 1.0), fp32_out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qmodel.parameters(), 1.0)
            qopt.step()
            qsch.step()
            if qit >= qat_iters:
                break
    qmodel.eval()
    torch.save(qmodel.state_dict(), os.path.join(out_dir, "best_qat.pt"))

    deg_fp32 = eval_model_on_val(best_fp32, val_items, device, vgg_loss=vgg_loss, use_degraded=True)
    deg_qat = eval_model_on_val(qmodel, val_items, device, vgg_loss=None, use_degraded=True)
    cln_fp32 = eval_model_on_val(best_fp32, val_items, device, vgg_loss=None, use_degraded=False)
    cln_qat = eval_model_on_val(qmodel, val_items, device, vgg_loss=None, use_degraded=False)
    print(
        f"[DONE {exp_name}] DegDIV2K={deg_fp32['y_psnr']:.3f}dB (QAT {deg_qat['y_psnr']:.3f}, VGG {deg_fp32['vgg_l1']:.4f}) | "
        f"CleanDIV2K={cln_fp32['y_psnr']:.3f}dB (QAT {cln_qat['y_psnr']:.3f}) | total={time.time()-t0:.1f}s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32_iters", type=int, default=8000)
    parser.add_argument("--qat_iters", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    div2k_root = "/home/jason/Project/SuperResolution/data/DIV2K"
    refined_dir = "/home/jason/Project/SuperResolution/data/DIV2K_HR_Refined"

    vgg_loss = VGGPerceptualLoss().to(device)
    clipiqa_metric = pyiqa.create_metric("clipiqa+", device=device, as_loss=True)
    val_items = build_fixed_degraded_val(div2k_root, scale=2)
    pool = SharedDIV2KPool(div2k_root, refined_dir, scale=2)

    # L5: Balanced Degradation + PatchGAN (SN) + LDL + 0.15*VGG19
    train_gan_experiment(
        exp_name="L5_gan_ldl_milddeg",
        pool=pool,
        val_items=val_items,
        vgg_loss=vgg_loss,
        clipiqa_metric=clipiqa_metric,
        device=device,
        gan_weight=0.015,
        vgg_weight=0.15,
        ldl_weight=1.0,
        clip_weight=0.0,
        fp32_iters=args.fp32_iters,
        qat_iters=args.qat_iters,
        batch_size=args.batch_size,
    )

    # L6: L5 + Differentiable CLIPIQA+ Perceptual Reward (0.04)
    train_gan_experiment(
        exp_name="L6_gan_clipiqa_guided",
        pool=pool,
        val_items=val_items,
        vgg_loss=vgg_loss,
        clipiqa_metric=clipiqa_metric,
        device=device,
        gan_weight=0.015,
        vgg_weight=0.15,
        ldl_weight=1.0,
        clip_weight=0.04,
        fp32_iters=args.fp32_iters,
        qat_iters=args.qat_iters,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
