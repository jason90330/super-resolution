import os
import io
import glob
import time
import random
import argparse
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pyiqa

from models import build_model
from losses import DarkFreqEdgeLoss, VGGPerceptualLoss
from dataset import load_bgr_uint8
from metrics import calc_psnr, infer_tiled
from quant import QuantWrapper, calibrate_ptq
from train import set_seed
from train_phase2 import ModelEMA
from train_loss_ablation import SharedDIV2KPool, build_fixed_degraded_val, eval_model_on_val
from train_perceptual_gan import PatchGANDiscriminatorSN, ldl_artifact_loss
from train_aa_specialist import _load_pair
from concurrent.futures import ThreadPoolExecutor


def usm_sharpen_bgr(img_bgr_u8: np.ndarray, weight: float = 0.65, sigma: float = 1.0, threshold: int = 4) -> np.ndarray:
    """
    Official Real-ESRGAN USMSharp trick (on HR-Refined target):
    Makes edges crisper than raw HR without amplifying flat-area noise (since HR-Refined is already denoised!).
    """
    img_f = img_bgr_u8.astype(np.float32)
    blur = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma)
    residual = img_f - blur
    mask = (np.abs(residual) > threshold).astype(np.float32)
    sharp = img_f + weight * residual * mask
    return np.clip(sharp, 0.0, 255.0).astype(np.uint8)


def apply_deblur_denoise_degradation(lr_clean_bgr: np.ndarray, hr_clean_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Real-world YouTube / Gaming streaming degradation (Real-ESRGAN 1st-order style):
      - 15% Clean Bicubic (preserves clean input sharpness)
      - 85% Strong Real Degradation:
          * 75% Gaussian Blur (sigma 0.4..1.6) -> teaches strong DEBLUR!
          * 30% Non-antialiased resize -> keeps anti-aliasing!
          * 70% Sensor / dark noise (sigma 1.0..8.0) -> teaches strong DENOISE!
          * 65% JPEG compression (q 45..88) -> teaches YouTube/H.264 deblocking!
    """
    if rng.random() < 0.15:
        return lr_clean_bgr.copy()

    lh, lw, _ = lr_clean_bgr.shape
    hr_work = hr_clean_bgr.copy()

    # 1. Gaussian Blur on HR before downsampling (75%) -> teaches true Deblur!
    if rng.random() < 0.75:
        sigma_b = rng.uniform(0.4, 1.6)
        ksize = rng.choice([3, 5])
        hr_work = cv2.GaussianBlur(hr_work, (ksize, ksize), sigmaX=sigma_b)

    # 2. Downsample 2x (mix of bicubic, bilinear no-AA, and area)
    dmode = rng.choices(["bicubic", "bilinear_noaa", "area", "point"], weights=[0.40, 0.25, 0.20, 0.15], k=1)[0]
    if dmode == "point":
        lr = hr_work[::2, ::2].copy()
    elif dmode == "area":
        lr = cv2.resize(hr_work, (lw, lh), interpolation=cv2.INTER_AREA)
    elif dmode == "bilinear_noaa":
        lr = cv2.resize(hr_work, (lw, lh), interpolation=cv2.INTER_LINEAR)
    else:
        lr = cv2.resize(hr_work, (lw, lh), interpolation=cv2.INTER_CUBIC)

    # 3. Additive Gaussian / dark noise (70%)
    if rng.random() < 0.70:
        sigma_n = rng.uniform(1.0, 8.0)
        noise = np.random.normal(0.0, sigma_n, size=lr.shape).astype(np.float32)
        if rng.random() < 0.5:
            noise = np.repeat(noise[:, :, :1], 3, axis=2)
        lr = np.clip(lr.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    # 4. Streaming JPEG compression artifacts (65%)
    if rng.random() < 0.65:
        q = rng.randint(45, 88)
        buf = io.BytesIO()
        Image.fromarray(lr[:, :, ::-1]).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        lr = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()

    return lr


class L8DeblurDenoiseDataset(Dataset):
    """
    85% DIV2K (Strong Blur+Noise+JPEG -> USM-Sharpened HR-Refined Target)
    + 15% AA_Synth (keeps UI/text/diagonal anti-aliasing crisp!)
    """

    def __init__(self, pool: SharedDIV2KPool, synth_root: str, lr_patch: int = 128, scale: int = 2, length: int = 20000):
        super().__init__()
        self.triplets = pool.triplets
        self.lr_patch = lr_patch
        self.scale = scale
        self.length = length

        lr_paths = sorted(glob.glob(os.path.join(synth_root, "LR", "*.png")))
        tasks = [(lp, os.path.join(synth_root, "HR", os.path.basename(lp))) for lp in lr_paths]
        with ThreadPoolExecutor(max_workers=12) as ex:
            self.synth = list(ex.map(_load_pair, tasks))
        print(f"[L8 DATASET] DIV2K={len(self.triplets)} + AA_Synth={len(self.synth)} ready in RAM", flush=True)

    def __len__(self) -> int:
        return self.length

    def _aug(self, *arrs):
        if random.random() < 0.5:
            arrs = tuple(a[:, ::-1, :] for a in arrs)
        if random.random() < 0.5:
            arrs = tuple(a[::-1, :, :] for a in arrs)
        if random.random() < 0.5:
            arrs = tuple(np.transpose(a, (1, 0, 2)) for a in arrs)
        return tuple(np.ascontiguousarray(a) for a in arrs)

    def __getitem__(self, idx: int):
        rng = random.Random(random.randint(0, 2**31 - 1))
        if rng.random() < 0.15:
            lr_c, hr_c = self.synth[rng.randint(0, len(self.synth) - 1)]
            lr_c, hr_c = self._aug(lr_c, hr_c)
            if rng.random() < 0.5:
                lr_c = cv2.GaussianBlur(lr_c, (3, 3), sigmaX=rng.uniform(0.3, 0.9))
            lr_t = torch.from_numpy(lr_c).permute(2, 0, 1).float().div_(255.0)
            tg_t = torch.from_numpy(hr_c).permute(2, 0, 1).float().div_(255.0)
            return lr_t, tg_t

        lr, hr, ref = self.triplets[rng.randint(0, len(self.triplets) - 1)]
        lh, lw, _ = lr.shape
        ps, s = self.lr_patch, self.scale
        y = rng.randint(0, lh - ps)
        x = rng.randint(0, lw - ps)
        lr_c = lr[y : y + ps, x : x + ps]
        hr_c = hr[y * s : (y + ps) * s, x * s : (x + ps) * s]
        ref_c = ref[y * s : (y + ps) * s, x * s : (x + ps) * s]
        lr_c, hr_c, ref_c = self._aug(lr_c, hr_c, ref_c)

        lr_deg = apply_deblur_denoise_degradation(lr_c, hr_c, rng=rng)
        # Crisp USM-sharpened HR-Refined target (Real-ESRGAN style!)
        tg_sharp = usm_sharpen_bgr(ref_c, weight=0.65, sigma=1.0, threshold=4)

        lr_t = torch.from_numpy(np.ascontiguousarray(lr_deg)).permute(2, 0, 1).float().div_(255.0)
        tg_t = torch.from_numpy(np.ascontiguousarray(tg_sharp)).permute(2, 0, 1).float().div_(255.0)
        return lr_t, tg_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32_iters", type=int, default=8000)
    parser.add_argument("--qat_iters", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = "/home/jason/Project/SuperResolution/runs/L8_deblur_denoise_sharp"
    os.makedirs(out_dir, exist_ok=True)
    set_seed(42)

    pool = SharedDIV2KPool("/home/jason/Project/SuperResolution/data/DIV2K", "/home/jason/Project/SuperResolution/data/DIV2K_HR_Refined", scale=2)
    ds = L8DeblurDenoiseDataset(pool, "/home/jason/Project/SuperResolution/data/AA_Synth/train", lr_patch=128, scale=2, length=20000)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_items = build_fixed_degraded_val("/home/jason/Project/SuperResolution/data/DIV2K", scale=2)

    # Warm-start from L6_gan_clipiqa_guided (already has crisp GAN+CLIP filters!)
    G = build_model("exp0_baseline").to(device)
    G.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/L6_gan_clipiqa_guided/best_deployed.pt", map_location=device, weights_only=True))
    ema = ModelEMA(G, decay=0.999)
    D = PatchGANDiscriminatorSN(in_ch=3, base=64).to(device)

    pix_crit = DarkFreqEdgeLoss(eps=1e-3, dark_boost=1.0, fft_weight=0.08, edge_weight=0.10).to(device)
    vgg_loss = VGGPerceptualLoss().to(device)
    clipiqa_metric = pyiqa.create_metric("clipiqa+", device=device, as_loss=True)

    opt_G = torch.optim.AdamW(G.parameters(), lr=2.5e-4, weight_decay=1e-4)
    opt_D = torch.optim.AdamW(D.parameters(), lr=1e-4, betas=(0.5, 0.99), weight_decay=1e-4)
    sch_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=args.fp32_iters, eta_min=1e-5)
    sch_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=args.fp32_iters, eta_min=1e-5)

    print(f"\n{'='*72}\n[START L8_deblur_denoise_sharp] USM-Refined + Blur/Noise/JPEG + GAN + CLIP\n{'='*72}", flush=True)
    t0 = time.time()
    it = 0
    G.train()
    D.train()

    while it < args.fp32_iters:
        for lr, tg in loader:
            it += 1
            lr, tg = lr.to(device, non_blocking=True), tg.to(device, non_blocking=True)

            # 1. Discriminator step
            opt_D.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake_det = G(lr).clamp(0.0, 1.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_D = 0.5 * (F.relu(1.0 - D(tg)).mean() + F.relu(1.0 + D(fake_det)).mean())
            loss_D.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
            opt_D.step()
            sch_D.step()

            # 2. Generator step
            opt_G.zero_grad(set_to_none=True)
            pred = G(lr)
            pred_c = pred.clamp(0.0, 1.0)
            loss_pix = pix_crit(pred, tg)
            loss_vgg = vgg_loss(pred_c, tg)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_gan = -D(pred_c).mean()
            with torch.no_grad():
                pred_ema = ema.ema(lr).clamp(0.0, 1.0)
            loss_ldl = ldl_artifact_loss(pred_c, pred_ema, tg)

            loss_G = loss_pix + 0.18 * loss_vgg + 0.025 * loss_gan.float() + 0.8 * loss_ldl
            if it % 2 == 0:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cscore = clipiqa_metric(pred_c[:, [2, 1, 0]]).mean()
                loss_G = loss_G + 0.05 * (1.0 - cscore.float())

            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            opt_G.step()
            sch_G.step()
            ema.update(G)

            if it % 2000 == 0 or it == args.fp32_iters:
                r_deg = eval_model_on_val(ema.ema, val_items[:20], device, use_degraded=True)
                r_cln = eval_model_on_val(ema.ema, val_items[:20], device, use_degraded=False)
                print(
                    f"  [L8] iter {it:5d}/{args.fp32_iters} | G={loss_G.item():.4f} D={loss_D.item():.4f} | "
                    f"Deg20={r_deg['y_psnr']:.2f}dB Clean20={r_cln['y_psnr']:.2f}dB | {time.time()-t0:.1f}s",
                    flush=True,
                )
                G.train()
            if it >= args.fp32_iters:
                break

    fp32_ckpt = os.path.join(out_dir, "best_deployed.pt")
    torch.save(ema.ema.state_dict(), fp32_ckpt)

    # Gentle FP32-distilled INT8 QAT
    best_fp32 = build_model("exp0_baseline").to(device)
    best_fp32.load_state_dict(torch.load(fp32_ckpt, map_location=device, weights_only=True))
    best_fp32.eval()

    qmodel = QuantWrapper(best_fp32).to(device)
    calib_imgs = [torch.from_numpy(x[2]).permute(2, 0, 1).unsqueeze(0).float().div_(255.0) for x in val_items[:16]]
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
            loss = pix_crit(pred, fp32_out) + 0.05 * vgg_loss(pred.clamp(0.0, 1.0), fp32_out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qmodel.parameters(), 1.0)
            qopt.step()
            qsch.step()
            if qit >= args.qat_iters:
                break
    qmodel.eval()
    torch.save(qmodel.state_dict(), os.path.join(out_dir, "best_qat.pt"))

    deg_fp32 = eval_model_on_val(best_fp32, val_items, device, vgg_loss=vgg_loss, use_degraded=True)
    deg_qat = eval_model_on_val(qmodel, val_items, device, use_degraded=True)
    print(
        f"[DONE L8_deblur_denoise_sharp] DegDIV2K={deg_fp32['y_psnr']:.3f}dB (QAT {deg_qat['y_psnr']:.3f}, VGG {deg_fp32['vgg_l1']:.4f}) | total={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
