import os
import io
import glob
import json
import time
import random
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models import build_model
from losses import DarkFreqEdgeLoss
from dataset import load_bgr_uint8
from metrics import calc_psnr, calc_ssim_y, infer_tiled, profile_model_edge
from quant import QuantWrapper, calibrate_ptq
from train import set_seed, verify_folding
from train_phase2 import ModelEMA
from rrdbnet import load_realesrgan_x2plus
from gen_realesrgan_targets import infer_tiled_rgb


def apply_real_degradation_numpy(
    lr_clean_bgr: np.ndarray,
    hr_clean_bgr: np.ndarray,
    rng: random.Random,
    enable_aa: bool = True,
    enable_noise: bool = True,
    enable_jpeg: bool = True,
) -> np.ndarray:
    """
    Simulates real-world gaming / streaming degradations on LR input:
      1. Aliasing / Jaggies (40%): non-antialiased nearest / bilinear / bicubic 2x downsample from HR
      2. Sensor / dark noise (60%): additive Gaussian + signal-dependent noise (sigma 1..8 / 255)
      3. Compression artifacts (50%): JPEG quality 55..95
    Returns degraded BGR uint8 LR patch.
    """
    lh, lw, _ = lr_clean_bgr.shape
    lr = lr_clean_bgr.copy()

    # 1. Anti-aliasing / jaggies simulation (40% of patches)
    if enable_aa and rng.random() < 0.40:
        mode = rng.choice(["nearest", "bilinear_noaa", "bicubic_noaa"])
        hr_t = torch.from_numpy(hr_clean_bgr).permute(2, 0, 1).unsqueeze(0).float()
        if mode == "nearest":
            lr_t = F.interpolate(hr_t, size=(lh, lw), mode="nearest")
        elif mode == "bilinear_noaa":
            lr_t = F.interpolate(hr_t, size=(lh, lw), mode="bilinear", align_corners=False, antialias=False)
        else:
            lr_t = F.interpolate(hr_t, size=(lh, lw), mode="bicubic", align_corners=False, antialias=False)
        lr = lr_t.squeeze(0).clamp(0.0, 255.0).permute(1, 2, 0).numpy().astype(np.uint8)

    # 2. Additive Gaussian / color noise (60% of patches)
    if enable_noise and rng.random() < 0.60:
        sigma = rng.uniform(1.0, 8.0)
        noise = np.random.normal(0.0, sigma, size=lr.shape).astype(np.float32)
        # 50% chroma-correlated gray noise, 50% RGB independent noise
        if rng.random() < 0.5:
            noise = np.repeat(noise[:, :, :1], 3, axis=2)
        lr = np.clip(lr.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    # 3. JPEG / streaming block artifacts (50% of patches)
    if enable_jpeg and rng.random() < 0.50:
        q = rng.randint(55, 95)
        buf = io.BytesIO()
        Image.fromarray(lr[:, :, ::-1]).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        lr = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()

    return lr


class RealESRGANDistillDataset(Dataset):
    """
    Pairs (on-the-fly degraded DIV2K LR) -> (precomputed RealESRGAN_x2plus crisp target).
    Preloads all 800 DIV2K triplets (LR, HR, RealESRGAN target) into RAM for zero-IO GPU speed.
    """

    def __init__(
        self,
        div2k_root: str,
        realesrgan_dir: str,
        lr_patch: int = 128,
        scale: int = 2,
        repeat: int = 25,
    ):
        super().__init__()
        self.lr_patch = lr_patch
        self.scale = scale
        self.repeat = repeat

        lr_dir = os.path.join(div2k_root, "DIV2K_train_LR_bicubic", f"X{scale}")
        hr_dir = os.path.join(div2k_root, "DIV2K_train_HR")
        tg_paths = sorted(glob.glob(os.path.join(realesrgan_dir, "*.png")))
        if not tg_paths:
            raise FileNotFoundError(f"No RealESRGAN targets found in {realesrgan_dir}")

        self.cache = []
        for tp in tg_paths:
            stem = os.path.splitext(os.path.basename(tp))[0]
            lp = os.path.join(lr_dir, f"{stem}x{scale}.png")
            hp = os.path.join(hr_dir, f"{stem}.png")
            if os.path.exists(lp) and os.path.exists(hp):
                self.cache.append((load_bgr_uint8(lp), load_bgr_uint8(hp), load_bgr_uint8(tp)))
        print(f"[REALESRGAN DATASET] Cached {len(self.cache)} (LR, HR, RealESRGAN) triplets in RAM", flush=True)

    def __len__(self) -> int:
        return len(self.cache) * self.repeat

    def __getitem__(self, idx: int):
        lr, hr, tg = self.cache[idx % len(self.cache)]
        lh, lw, _ = lr.shape
        ps = self.lr_patch
        y = random.randint(0, lh - ps)
        x = random.randint(0, lw - ps)

        lr_c = lr[y : y + ps, x : x + ps]
        hr_c = hr[y * self.scale : (y + ps) * self.scale, x * self.scale : (x + ps) * self.scale]
        tg_c = tg[y * self.scale : (y + ps) * self.scale, x * self.scale : (x + ps) * self.scale]

        # Dihedral augmentations
        if random.random() < 0.5:
            lr_c, hr_c, tg_c = lr_c[:, ::-1], hr_c[:, ::-1], tg_c[:, ::-1]
        if random.random() < 0.5:
            lr_c, hr_c, tg_c = lr_c[::-1, :], hr_c[::-1, :], tg_c[::-1, :]
        if random.random() < 0.5:
            lr_c = np.transpose(lr_c, (1, 0, 2))
            hr_c = np.transpose(hr_c, (1, 0, 2))
            tg_c = np.transpose(tg_c, (1, 0, 2))

        # Apply real-world aliasing + noise + JPEG degradation to LR input!
        lr_deg = apply_real_degradation_numpy(lr_c, hr_c, random)

        lr_t = torch.from_numpy(np.ascontiguousarray(lr_deg)).permute(2, 0, 1).float().div_(255.0)
        tg_t = torch.from_numpy(np.ascontiguousarray(tg_c)).permute(2, 0, 1).float().div_(255.0)
        return lr_t, tg_t


@torch.no_grad()
def eval_degraded_valid(model, valid_triplets, device):
    """
    Evaluates model on BOTH:
      1. Degraded LR (aliased + noisy + JPEG) vs RealESRGAN target & vs clean HR
      2. Clean Bicubic LR vs RealESRGAN target
    """
    model.eval()
    p_deg_tg, s_deg_tg, p_deg_hr, p_clean_tg = [], [], [], []
    for lr_clean, lr_deg, hr, tg in valid_triplets:
        sr_deg = model(lr_deg.to(device)).clamp(0.0, 1.0)
        sr_clean = model(lr_clean.to(device)).clamp(0.0, 1.0)
        tg_d = tg.to(device)
        hr_d = hr.to(device)
        p_deg_tg.append(calc_psnr(sr_deg, tg_d, shave=2, y_only=True))
        s_deg_tg.append(calc_ssim_y(sr_deg, tg_d, shave=2))
        p_deg_hr.append(calc_psnr(sr_deg, hr_d, shave=2, y_only=True))
        p_clean_tg.append(calc_psnr(sr_clean, tg_d, shave=2, y_only=True))
    return {
        "deg_vs_realesrgan_psnr": float(np.mean(p_deg_tg)),
        "deg_vs_realesrgan_ssim": float(np.mean(s_deg_tg)),
        "deg_vs_hr_psnr": float(np.mean(p_deg_hr)),
        "clean_vs_realesrgan_psnr": float(np.mean(p_clean_tg)),
    }


def build_fixed_degraded_valid(div2k_root: str, realesrgan_valid_dir: str, max_imgs: int = 50):
    rng = random.Random(12345)
    np.random.seed(12345)
    lr_dir = os.path.join(div2k_root, "DIV2K_valid_LR_bicubic", "X2")
    hr_dir = os.path.join(div2k_root, "DIV2K_valid_HR")
    tg_paths = sorted(glob.glob(os.path.join(realesrgan_valid_dir, "*.png")))[:max_imgs]
    out = []
    for tp in tg_paths:
        stem = os.path.splitext(os.path.basename(tp))[0]
        lr = load_bgr_uint8(os.path.join(lr_dir, f"{stem}x2.png"))
        hr = load_bgr_uint8(os.path.join(hr_dir, f"{stem}.png"))
        tg = load_bgr_uint8(tp)
        lh, lw, _ = lr.shape
        hr = hr[: lh * 2, : lw * 2]
        tg = tg[: lh * 2, : lw * 2]
        # Deterministic realistic degradation (aliasing + sigma=5 noise + JPEG q=75)
        hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).float()
        lr_aa = F.interpolate(hr_t, size=(lh, lw), mode="bilinear", align_corners=False, antialias=False)
        lr_aa = lr_aa.squeeze(0).clamp(0.0, 255.0).permute(1, 2, 0).numpy().astype(np.uint8)
        noise = np.random.normal(0.0, 5.0, size=lr_aa.shape).astype(np.float32)
        lr_deg = np.clip(lr_aa.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(lr_deg[:, :, ::-1]).save(buf, format="JPEG", quality=75)
        buf.seek(0)
        lr_deg = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()

        def to_t(a):
            return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)

        out.append((to_t(lr), to_t(lr_deg), to_t(hr), to_t(tg)))
    return out


def train_student(
    arch_name: str,
    save_name: str,
    train_ds: RealESRGANDistillDataset,
    valid_triplets: list,
    out_dir: str,
    iters: int = 16000,
    batch_size: int = 32,
    lr: float = 2e-3,
    qat_iters: int = 2500,
    seed: int = 42,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = os.path.join(out_dir, save_name)
    metrics_path = os.path.join(exp_dir, "metrics.json")
    if os.path.exists(metrics_path):
        print(f"[SKIP] {save_name} already exists", flush=True)
        with open(metrics_path) as f:
            return json.load(f)
    os.makedirs(exp_dir, exist_ok=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
    model = build_model(arch_name).to(device)
    ema = ModelEMA(model, decay=0.999)
    criterion = DarkFreqEdgeLoss(dark_boost=1.0, fft_weight=0.05, edge_weight=0.05).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters, eta_min=1e-5)

    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    best_psnr = -1.0
    best_state = None
    step = 0
    t0 = time.time()

    print(f"\n{'='*76}")
    print(f"[PHASE 3 REAL-ESRGAN DISTILL] {save_name} ({arch_name}) | iters={iters} | bs={batch_size} | NO CutBlur")
    print(f"{'='*76}", flush=True)

    model.train()
    while step < iters:
        for lr_img, tg_img in train_loader:
            if step >= iters:
                break
            lr_img = lr_img.to(device, non_blocking=True)
            tg_img = tg_img.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                sr = model(lr_img)
                loss = criterion(sr, tg_img)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            step += 1

            if step % 2000 == 0 or step == iters:
                print(f"  [{save_name}] step {step:5d}/{iters} | loss={loss.item():.5f} | lr={scheduler.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s", flush=True)

            if step % 4000 == 0 or step == iters:
                val = eval_degraded_valid(ema.ema, valid_triplets, device)
                print(
                    f"  --> VAL @ {step:5d}: Deg_vs_RealESRGAN={val['deg_vs_realesrgan_psnr']:.3f} dB (SSIM {val['deg_vs_realesrgan_ssim']:.4f}) | "
                    f"Deg_vs_HR={val['deg_vs_hr_psnr']:.3f} | Clean_vs_RealESRGAN={val['clean_vs_realesrgan_psnr']:.3f}",
                    flush=True,
                )
                if val["deg_vs_realesrgan_psnr"] > best_psnr:
                    best_psnr = val["deg_vs_realesrgan_psnr"]
                    best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
                model.train()

    train_time = time.time() - t0
    model.load_state_dict(best_state)
    deployed = model.get_deployed_model().to(device)
    fold_err = verify_folding(model, deployed, device)
    hw = profile_model_edge(deployed, tile=128)
    fp32_eval = eval_degraded_valid(deployed, valid_triplets, device)

    # INT8 PTQ + gentle QAT (lr=3e-5)
    qmodel = QuantWrapper(deployed, bits=8).to(device)
    calibrate_ptq(qmodel, train_loader, device, max_batches=30)
    ptq_eval = eval_degraded_valid(qmodel, valid_triplets, device)

    qmodel.train()
    qmodel.set_mode(observing=True, quant_enabled=True)
    q_opt = torch.optim.AdamW(qmodel.parameters(), lr=3e-5, weight_decay=1e-5)
    q_sched = torch.optim.lr_scheduler.CosineAnnealingLR(q_opt, T_max=qat_iters, eta_min=5e-6)
    q_step = 0
    while q_step < qat_iters:
        for lr_img, tg_img in train_loader:
            if q_step >= qat_iters:
                break
            lr_img = lr_img.to(device, non_blocking=True)
            tg_img = tg_img.to(device, non_blocking=True)
            if q_step == int(qat_iters * 0.8):
                qmodel.set_mode(observing=False, quant_enabled=True)
            q_opt.zero_grad(set_to_none=True)
            sr = qmodel(lr_img)
            loss = criterion(sr, tg_img)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qmodel.parameters(), 1.0)
            q_opt.step()
            q_sched.step()
            q_step += 1
    qmodel.eval()
    qmodel.set_mode(observing=False, quant_enabled=True)
    qat_eval = eval_degraded_valid(qmodel, valid_triplets, device)

    torch.save(deployed.state_dict(), os.path.join(exp_dir, "best_deployed.pt"))
    torch.save(qmodel.state_dict(), os.path.join(exp_dir, "best_qat.pt"))

    res = {
        "save_name": save_name,
        "arch": arch_name,
        "train_time_s": round(train_time, 1),
        "fold_max_err": fold_err,
        "hw": hw,
        "fp32": fp32_eval,
        "ptq_int8": ptq_eval,
        "qat_int8": qat_eval,
    }
    with open(metrics_path, "w") as f:
        json.dump(res, f, indent=2)
    print(
        f"[DONE] {save_name} | Deg_vs_RealESRGAN={fp32_eval['deg_vs_realesrgan_psnr']:.3f} dB (QAT {qat_eval['deg_vs_realesrgan_psnr']:.3f}) | "
        f"Deg_vs_HR={fp32_eval['deg_vs_hr_psnr']:.3f} | SRAM={hw['peak_sram_best_kb']}/{hw['peak_sram_worst_kb']}KB",
        flush=True,
    )
    return res


def tensor_bgr_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr[:, :, ::-1])


def save_visual_compare(panels: list, crop_box, save_path: str, panel_size: int = 320):
    header_h = 34
    pad = 8
    n = len(panels)
    gt_w, gt_h = panels[0][1].size
    cy, cx, cs = crop_box
    thumb_h = min(max(int(panel_size * gt_h / gt_w), 140), 220)
    canvas = Image.new("RGB", (n * panel_size + (n + 1) * pad, header_h + panel_size + pad + thumb_h + pad * 2), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
    for i, (label, img) in enumerate(panels):
        x0 = pad + i * (panel_size + pad)
        draw.text((x0 + 4, 8), label, fill=(245, 245, 245), font=font)
        crop = img.crop((cx, cy, cx + cs, cy + cs)).resize((panel_size, panel_size), Image.NEAREST)
        canvas.paste(crop, (x0, header_h))
        thumb = img.resize((panel_size, thumb_h), Image.BICUBIC)
        tdraw = ImageDraw.Draw(thumb)
        tdraw.rectangle([int(cx * panel_size / gt_w), int(cy * thumb_h / gt_h), int((cx + cs) * panel_size / gt_w), int((cy + cs) * thumb_h / gt_h)], outline=(255, 60, 60), width=2)
        canvas.paste(thumb, (x0, header_h + panel_size + pad))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)


@torch.no_grad()
def run_final_visual_comparison(valid_triplets, runs_dir, out_dir, realesrgan_ckpt, device):
    os.makedirs(out_dir, exist_ok=True)

    # Load Phase 1/2 bicubic-trained models vs Phase 3 Real-ESRGAN distilled models
    def load_dep(arch, folder):
        m = build_model(arch).get_deployed_model().to(device)
        m.load_state_dict(torch.load(os.path.join(runs_dir, folder, "best_deployed.pt"), map_location=device, weights_only=True))
        return m.eval()

    m_p1_c10 = load_dep("exp4_wide_c10_b6", "exp4_wide_c10_b6")
    m_p2_q16 = load_dep("p2_quickrepsr_c16_12L", "p2_quickrepsr_c16_12L")
    m_p3_c10 = load_dep("exp4_wide_c10_b6", "p3_realesrgan_c10_b6")
    m_p3_q16 = load_dep("p2_quickrepsr_c16_12L", "p3_realesrgan_quickrepsr_c16")

    # 1. Quantitative comparison on Degraded Valid (aliasing + noise + JPEG)
    print("\n=== Degraded Valid (Aliased + Noise sigma=5 + JPEG q=75) Comparison ===", flush=True)
    eval_summary = {}
    for label, mod in [
        ("Phase1_exp4_c10 (Bicubic-trained)", m_p1_c10),
        ("Phase2_QuickRepSR_c16 (DF2K-Bicubic)", m_p2_q16),
        ("Phase3_RealESRGAN_c10 (Denoise+AA)", m_p3_c10),
        ("Phase3_RealESRGAN_c16 (Denoise+AA)", m_p3_q16),
    ]:
        ev = eval_degraded_valid(mod, valid_triplets, device)
        eval_summary[label] = ev
        print(
            f"  {label:38s} | Deg_vs_RealESRGAN={ev['deg_vs_realesrgan_psnr']:.3f} dB (SSIM {ev['deg_vs_realesrgan_ssim']:.4f}) | "
            f"Deg_vs_HR={ev['deg_vs_hr_psnr']:.3f} dB",
            flush=True,
        )

    # Save 2 degraded DIV2K visual comparisons
    for idx in [0, 3]:
        _, lr_deg, hr, tg = valid_triplets[idx]
        lr_d = lr_deg.to(device)
        _, _, lh, lw = lr_d.shape
        bic = F.interpolate(lr_d, size=(lh * 2, lw * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        panels = [
            ("Real-ESRGAN Teacher", tensor_bgr_to_pil(tg)),
            ("Bicubic 2x (Degraded)", tensor_bgr_to_pil(bic)),
            ("P1 C10 (Bicubic-trained)", tensor_bgr_to_pil(m_p1_c10(lr_d))),
            ("P3 C10 (RealESRGAN+AA)", tensor_bgr_to_pil(m_p3_c10(lr_d))),
            ("P3 C16 (RealESRGAN+AA)", tensor_bgr_to_pil(m_p3_q16(lr_d))),
        ]
        cy, cx = lh - 120, lw - 120
        save_visual_compare(panels, (max(0, cy), max(0, cx), 240), os.path.join(out_dir, f"degraded_div2k_{idx:02d}_compare.png"))

    # 2. Visual comparison on user's 2 Sniper Elite screenshots (data/test/) including Real-ESRGAN Teacher!
    teacher = load_realesrgan_x2plus(realesrgan_ckpt, device)
    for idx, p in enumerate(sorted(glob.glob("/home/jason/Project/SuperResolution/data/test/*.png")), 1):
        arr_bgr = load_bgr_uint8(p)
        lr_bgr = torch.from_numpy(arr_bgr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        lr_rgb = lr_bgr[:, [2, 1, 0], :, :]
        _, _, h, w = lr_bgr.shape

        sr_t_rgb = infer_tiled_rgb(teacher, lr_rgb, tile=384, pad=16, scale=2)
        sr_t_bgr = sr_t_rgb[:, [2, 1, 0], :, :]
        sr_p1_c10 = infer_tiled(m_p1_c10, lr_bgr, tile=128, overlap=8, scale=2).clamp(0.0, 1.0)
        sr_p3_c10 = infer_tiled(m_p3_c10, lr_bgr, tile=128, overlap=8, scale=2).clamp(0.0, 1.0)
        sr_p3_q16 = infer_tiled(m_p3_q16, lr_bgr, tile=128, overlap=8, scale=2).clamp(0.0, 1.0)
        bic = F.interpolate(lr_bgr, size=(h * 2, w * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)

        # Center crop (sandbags / dark windows)
        cy, cx, cs = int(h * 0.9), int(w * 0.75), 320
        panels = [
            ("Bicubic 2x", tensor_bgr_to_pil(bic)),
            ("P1 C10 (Bicubic-trained)", tensor_bgr_to_pil(sr_p1_c10)),
            ("P3 C10 (RealESRGAN+AA)", tensor_bgr_to_pil(sr_p3_c10)),
            ("P3 C16 (RealESRGAN+AA)", tensor_bgr_to_pil(sr_p3_q16)),
            ("Real-ESRGAN x2plus Teacher", tensor_bgr_to_pil(sr_t_bgr)),
        ]
        save_visual_compare(panels, (cy, cx, cs), os.path.join(out_dir, f"user_test{idx}_realesrgan_compare.png"))

    with open(os.path.join(runs_dir, "phase3_realesrgan_summary.json"), "w") as f:
        json.dump(eval_summary, f, indent=2)
    print(f"[PHASE 3 VISUAL COMPARISON SAVED] {out_dir}/", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--div2k-dir", type=str, default="/home/jason/Project/SuperResolution/data/DIV2K")
    parser.add_argument("--realesrgan-dir", type=str, default="/home/jason/Project/SuperResolution/data/DIV2K_RealESRGAN_X2")
    parser.add_argument("--realesrgan-ckpt", type=str, default="/home/jason/Project/SuperResolution/data/weights/RealESRGAN_x2plus.pth")
    parser.add_argument("--out-dir", type=str, default="/home/jason/Project/SuperResolution/runs")
    parser.add_argument("--comp-dir", type=str, default="/home/jason/Project/SuperResolution/comparisons/realesrgan_distill")
    parser.add_argument("--iters", type=int, default=16000)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    train_ds = RealESRGANDistillDataset(
        args.div2k_dir, os.path.join(args.realesrgan_dir, "DIV2K_train_RealESRGAN"), lr_patch=128, scale=2, repeat=25
    )
    valid_triplets = build_fixed_degraded_valid(
        args.div2k_dir, os.path.join(args.realesrgan_dir, "DIV2K_valid_RealESRGAN"), max_imgs=50
    )

    # Train BOTH near-first hardware-legal (<768KB Worst Peak SRAM!) champions:
    # 1. exp4_wide_c10_b6 (Peak SRAM 529/673 KB < 768 KB, 20 convs)
    train_student("exp4_wide_c10_b6", "p3_realesrgan_c10_b6", train_ds, valid_triplets, args.out_dir, iters=args.iters)
    # 2. p2_quickrepsr_c16_12L (Peak SRAM 562/706 KB < 768 KB, 14 convs)
    train_student("p2_quickrepsr_c16_12L", "p3_realesrgan_quickrepsr_c16", train_ds, valid_triplets, args.out_dir, iters=args.iters)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_final_visual_comparison(valid_triplets, args.out_dir, args.comp_dir, args.realesrgan_ckpt, device)


if __name__ == "__main__":
    main()
