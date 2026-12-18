import os
import sys
import copy
import glob
import json
import time
import random
import argparse
import importlib
import pkgutil
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# PyTorch 2.11 compatibility shim for AMD Quark 0.11.x (pt2e moved to torchao)
try:
    import torchao.quantization.pt2e as _pt2e

    sys.modules.setdefault("torch.ao.quantization.pt2e", _pt2e)
    for _info in pkgutil.walk_packages(_pt2e.__path__, prefix="torchao.quantization.pt2e."):
        try:
            _mod = importlib.import_module(_info.name)
            sys.modules.setdefault(_info.name.replace("torchao.quantization.pt2e", "torch.ao.quantization.pt2e"), _mod)
            if _info.name.startswith("torchao.quantization.pt2e.quantizer"):
                sys.modules.setdefault(_info.name.replace("torchao.quantization.pt2e.", "torch.ao.quantization."), _mod)
        except Exception:
            pass
except ImportError:
    pass

import quark
from quark.torch import ModelQuantizer, export_onnx
from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver, PerChannelMinMaxObserver

from models import build_model
from losses import CharbonnierLoss
from metrics import calc_psnr, calc_ssim_y, infer_tiled
from train import set_seed
from train_loss_ablation import build_fixed_degraded_val
from train_l8_deblur_denoise import apply_deblur_denoise_degradation
from dataset import load_bgr_uint8
from train_postnet_defog import DefogDataset, _load_bgr, _to_pil_rgb, save_row_strip
from train_postnet_defog_ms import MultiScaleAffineDefogHead


def build_quark_w4a8_config() -> QConfig:
    """
    AMD Quark 8a4w per-channel quantization configuration:
      - Activations (input & output): INT8 static per-tensor asymmetric (MinMax calibration)
      - Weights: INT4 symmetric per-output-channel (ch_axis=0, MinMax)
    """
    act_spec = QTensorConfig(
        dtype=Dtype.int8,
        qscheme=QSchemeType.per_tensor,
        observer_cls=PerTensorMinMaxObserver,
        symmetric=False,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    weight_spec = QTensorConfig(
        dtype=Dtype.int4,
        qscheme=QSchemeType.per_channel,
        observer_cls=PerChannelMinMaxObserver,
        ch_axis=0,
        symmetric=True,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    layer_cfg = QLayerConfig(
        input_tensors=act_spec,
        output_tensors=act_spec,
        weight=weight_spec,
    )
    return QConfig(global_quant_config=layer_cfg)


def set_quark_qat_mode(qmodel: nn.Module, freeze_observers: bool = True):
    """Enable STE fake-quantization for QAT fine-tuning, optionally freezing activation observers."""
    for m in qmodel.modules():
        if hasattr(m, "enable_fake_quant"):
            m.enable_fake_quant()
        if hasattr(m, "disable_observer") and freeze_observers:
            m.disable_observer()


def sobel_edge_loss(pred: torch.Tensor, target: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
    gx_p, gx_t = F.conv2d(pred, sx, padding=1, groups=3), F.conv2d(target, sx, padding=1, groups=3)
    gy_p, gy_t = F.conv2d(pred, sy, padding=1, groups=3), F.conv2d(target, sy, padding=1, groups=3)
    return 0.5 * (F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t))


def try_export_quark_onnx(qmodel: nn.Module, out_dir: str, dummy_input: torch.Tensor, tag: str):
    """Freeze Quark fake-quantizers and export ONNX QDQ graph (with INT4 weight support)."""
    os.makedirs(out_dir, exist_ok=True)
    frozen = ModelQuantizer.freeze(copy.deepcopy(qmodel).eval())
    try:
        export_onnx(
            model=frozen,
            output_dir=out_dir,
            input_args=(dummy_input,),
            opset_version=21,
            input_names=["input"],
            output_names=["output"],
            uint4_int4_flag=True,
            dynamo=False,
        )
        onnx_files = sorted(glob.glob(os.path.join(out_dir, "*.onnx")))
        print(f"  [ONNX EXPORT OK] ({tag}) -> {onnx_files}", flush=True)
        return onnx_files
    except Exception as e:
        print(f"  [ONNX EXPORT WARN] ({tag}) uint4_int4_flag=True failed ({e}); retrying standard QDQ...", flush=True)
        try:
            export_onnx(
                model=frozen,
                output_dir=out_dir,
                input_args=(dummy_input,),
                opset_version=19,
                input_names=["input"],
                output_names=["output"],
                uint4_int4_flag=False,
                dynamo=False,
            )
            onnx_files = sorted(glob.glob(os.path.join(out_dir, "*.onnx")))
            print(f"  [ONNX EXPORT OK - QDQ] ({tag}) -> {onnx_files}", flush=True)
            return onnx_files
        except Exception as e2:
            print(f"  [ONNX EXPORT FAIL] ({tag}): {e2}", flush=True)
            return []


def eval_sr_on_val(model: nn.Module, val_items, device: torch.device, max_images: int = 20):
    model.eval()
    psnr_c, ssim_c, psnr_d, ssim_d = [], [], [], []
    with torch.no_grad():
        for _, lr_c, lr_d, hr in val_items[:max_images]:
            lr_ct = torch.from_numpy(lr_c).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            lr_dt = torch.from_numpy(lr_d).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

            out_c = infer_tiled(model, lr_ct, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
            out_d = infer_tiled(model, lr_dt, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)

            psnr_c.append(calc_psnr(out_c, hr_t, shave=4, y_only=True))
            ssim_c.append(calc_ssim_y(out_c, hr_t, shave=4))
            psnr_d.append(calc_psnr(out_d, hr_t, shave=4, y_only=True))
            ssim_d.append(calc_ssim_y(out_d, hr_t, shave=4))
    return {
        "clean_psnr": round(float(np.mean(psnr_c)), 2),
        "clean_ssim": round(float(np.mean(ssim_c)), 4),
        "deg_psnr": round(float(np.mean(psnr_d)), 2),
        "deg_ssim": round(float(np.mean(ssim_d)), 4),
    }


def quantize_l8_sr(device: torch.device, qat_iters: int = 1500):
    print(f"\n{'='*72}\n[QUARK W4A8 PER-CHANNEL] Target 1: L8_deblur_denoise_sharp (2x SR)\n{'='*72}", flush=True)
    out_run = "/home/jason/Project/SuperResolution/runs/quark_w4a8_l8_sr"
    out_vis = "/home/jason/Project/SuperResolution/comparisons/quark_w4a8"
    os.makedirs(out_run, exist_ok=True)
    os.makedirs(out_vis, exist_ok=True)

    # 1. Load FP32 deployed L8 model
    fp32_model = build_model("exp0_baseline").to(device)
    ckpt = "/home/jason/Project/SuperResolution/runs/L8_deblur_denoise_sharp/best_deployed.pt"
    fp32_model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    fp32_model.eval()
    n_params = sum(p.numel() for p in fp32_model.parameters())
    print(f"Loaded L8 SR ({n_params} params) from {ckpt}", flush=True)

    # 2. Build calibration & QAT training patches from DIV2K train
    div2k_lr_paths = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_LR_bicubic/X2/*.png"))
    div2k_hr_paths = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_HR/*.png"))
    rng = random.Random(42)

    calib_tensors = []
    for idx in range(0, min(len(div2k_lr_paths), 320), 5):  # 64 diverse tiles
        lr_img = load_bgr_uint8(div2k_lr_paths[idx])
        hr_img = load_bgr_uint8(div2k_hr_paths[idx])
        lh, lw = lr_img.shape[:2]
        y = rng.randint(0, max(0, lh - 128))
        x = rng.randint(0, max(0, lw - 128))
        lr_c = lr_img[y : y + 128, x : x + 128]
        hr_c = hr_img[y * 2 : (y + 128) * 2, x * 2 : (x + 128) * 2]
        if idx % 2 == 1:
            lr_c = apply_deblur_denoise_degradation(lr_c, hr_c, rng=rng)
        calib_tensors.append(torch.from_numpy(np.ascontiguousarray(lr_c)).permute(2, 0, 1).float().div_(255.0))

    calib_batch = torch.stack(calib_tensors, dim=0)
    calib_loader = DataLoader([t.to(device) for t in calib_tensors], batch_size=8, shuffle=False)

    # 3. Evaluate FP32 baseline
    val_items = build_fixed_degraded_val("/home/jason/Project/SuperResolution/data/DIV2K", scale=2)
    m_fp32 = eval_sr_on_val(fp32_model, val_items, device, max_images=20)
    print(f"[FP32 L8 SR]         Clean={m_fp32['clean_psnr']:.2f}dB/{m_fp32['clean_ssim']:.4f} | Deg={m_fp32['deg_psnr']:.2f}dB/{m_fp32['deg_ssim']:.4f}", flush=True)

    # 4. Quark W4A8 Per-Channel PTQ
    qcfg = build_quark_w4a8_config()
    quantizer = ModelQuantizer(qcfg)
    qmodel = quantizer.quantize_model(copy.deepcopy(fp32_model), calib_loader)
    qmodel.eval()
    m_ptq = eval_sr_on_val(qmodel, val_items, device, max_images=20)
    print(f"[Quark W4A8 PTQ]     Clean={m_ptq['clean_psnr']:.2f}dB/{m_ptq['clean_ssim']:.4f} | Deg={m_ptq['deg_psnr']:.2f}dB/{m_ptq['deg_ssim']:.4f}", flush=True)
    torch.save(qmodel.state_dict(), os.path.join(out_run, "quark_w4a8_ptq.pt"))
    qmodel_ptq_snap = copy.deepcopy(qmodel).eval()

    # 5. Quark W4A8 Per-Channel QAT (Teacher-Output Distillation to FP32 L8)
    print(f"\n[Quark W4A8 QAT] Fine-tuning {qat_iters} iters via FP32-Teacher Distillation...", flush=True)
    # Preload 256 random patches (mix clean + degraded) for ultra-fast GPU QAT
    qat_patches = list(calib_tensors)
    for _ in range(192):
        idx = rng.randint(0, len(div2k_lr_paths) - 1)
        lr_img = load_bgr_uint8(div2k_lr_paths[idx])
        hr_img = load_bgr_uint8(div2k_hr_paths[idx])
        lh, lw = lr_img.shape[:2]
        y = rng.randint(0, max(0, lh - 128))
        x = rng.randint(0, max(0, lw - 128))
        lr_c = lr_img[y : y + 128, x : x + 128]
        hr_c = hr_img[y * 2 : (y + 128) * 2, x * 2 : (x + 128) * 2]
        if rng.random() < 0.7:
            lr_c = apply_deblur_denoise_degradation(lr_c, hr_c, rng=rng)
        qat_patches.append(torch.from_numpy(np.ascontiguousarray(lr_c)).permute(2, 0, 1).float().div_(255.0))
    qat_ds = TensorDataset(torch.stack(qat_patches, dim=0))
    qat_loader = DataLoader(qat_ds, batch_size=16, shuffle=True, drop_last=True)

    qmodel.train()
    set_quark_qat_mode(qmodel, freeze_observers=True)
    charb = CharbonnierLoss(eps=1e-3).to(device)
    sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    opt = torch.optim.AdamW(qmodel.parameters(), lr=3e-4, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=qat_iters, eta_min=1e-5)

    t0 = time.time()
    it = 0
    while it < qat_iters:
        for (lr_b,) in qat_loader:
            it += 1
            lr_b = lr_b.to(device, non_blocking=True)
            # Random H/V flip augmentation
            if random.random() < 0.5:
                lr_b = torch.flip(lr_b, dims=[3])
            if random.random() < 0.5:
                lr_b = torch.flip(lr_b, dims=[2])

            with torch.no_grad():
                teacher_out = fp32_model(lr_b).clamp(0.0, 1.0)
            opt.zero_grad(set_to_none=True)
            q_out = qmodel(lr_b)
            loss = charb(q_out, teacher_out) + 0.15 * sobel_edge_loss(q_out, teacher_out, sx, sy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qmodel.parameters(), 1.0)
            opt.step()
            sch.step()
            if it % 500 == 0 or it == qat_iters:
                print(f"  [L8 SR W4A8 QAT] iter {it:4d}/{qat_iters} | distill_loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
            if it >= qat_iters:
                break

    qmodel.eval()
    m_qat = eval_sr_on_val(qmodel, val_items, device, max_images=20)
    print(f"[Quark W4A8 QAT]     Clean={m_qat['clean_psnr']:.2f}dB/{m_qat['clean_ssim']:.4f} | Deg={m_qat['deg_psnr']:.2f}dB/{m_qat['deg_ssim']:.4f}", flush=True)
    torch.save(qmodel.state_dict(), os.path.join(out_run, "quark_w4a8_qat.pt"))

    # 6. Export ONNX QDQ (8a4w per-channel)
    dummy_in = torch.rand(1, 3, 128, 128, device=device)
    onnx_paths = try_export_quark_onnx(qmodel, os.path.join(out_run, "onnx"), dummy_in, "L8_SR_W4A8_QAT")

    # 7. Save visual comparison strip (512x512 crop from DIV2K Val #0 Degraded)
    _, lr_c, lr_d, hr = val_items[0]
    lr_dt = torch.from_numpy(lr_d).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
    hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
    with torch.no_grad():
        o_fp32 = infer_tiled(fp32_model, lr_dt, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
        o_ptq = infer_tiled(qmodel_ptq_snap, lr_dt, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
        o_qat = infer_tiled(qmodel, lr_dt, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
    h, w = hr_t.shape[2], hr_t.shape[3]
    y0, x0 = max(0, h // 2 - 256), max(0, w // 2 - 256)
    sl = (slice(None), slice(None), slice(y0, y0 + 512), slice(x0, x0 + 512))
    save_row_strip(
        [
            (f"1. FP32 L8 ({calc_psnr(o_fp32, hr_t, 4, True):.2f}dB)", _to_pil_rgb(o_fp32[sl])),
            (f"2. Quark W4A8 PTQ ({calc_psnr(o_ptq, hr_t, 4, True):.2f}dB)", _to_pil_rgb(o_ptq[sl])),
            (f"3. Quark W4A8 QAT ({calc_psnr(o_qat, hr_t, 4, True):.2f}dB)", _to_pil_rgb(o_qat[sl])),
            ("4. Clean GT", _to_pil_rgb(hr_t[sl])),
        ],
        os.path.join(out_vis, "l8_sr_quark_w4a8_compare.png"),
    )

    return {
        "model": "L8_deblur_denoise_sharp (EdgeSRNet exp0_baseline)",
        "params": n_params,
        "quant_config": "AMD Quark 0.11.2 | W4A8 (INT4 per-channel sym ch_axis=0, INT8 per-tensor asym static)",
        "fp32": m_fp32,
        "quark_w4a8_ptq": m_ptq,
        "quark_w4a8_qat": m_qat,
        "onnx_files": onnx_paths,
    }


def eval_defog_on_val(model: nn.Module, device: torch.device):
    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    val_hazy_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))
    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    stats = {c: {"psnr": [], "ssim": []} for c in cats}
    model.eval()
    with torch.no_grad():
        for hp in val_hazy_paths:
            fname = os.path.basename(hp)
            cat = next(c for c in cats if c in fname)
            cp = os.path.join(root, "val", "clean", fname)
            hz_t = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl_t = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            out_t, _, _ = model(hz_t, strength=1.0)
            stats[cat]["psnr"].append(calc_psnr(out_t, cl_t, shave=2, y_only=True))
            stats[cat]["ssim"].append(calc_ssim_y(out_t, cl_t, shave=2))
    return {
        c: {"psnr": round(float(np.mean(stats[c]["psnr"])), 2), "ssim": round(float(np.mean(stats[c]["ssim"])), 4)}
        for c in cats
    }


class PostNetV5MSExportWrapper(nn.Module):
    """Single-tensor output wrapper for ONNX export."""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.core(x, strength=1.0)
        return out


def quantize_postnet_v5_ms(device: torch.device, qat_iters: int = 1500):
    print(f"\n{'='*72}\n[QUARK W4A8 PER-CHANNEL] Target 2: PostNet v5-MS (Defog Head)\n{'='*72}", flush=True)
    out_run = "/home/jason/Project/SuperResolution/runs/quark_w4a8_postnet_v5_ms"
    out_vis = "/home/jason/Project/SuperResolution/comparisons/quark_w4a8"
    os.makedirs(out_run, exist_ok=True)
    os.makedirs(out_vis, exist_ok=True)

    fp32_model = MultiScaleAffineDefogHead().to(device)
    ckpt = "/home/jason/Project/SuperResolution/runs/postnet_v5_ms_defog/best_defog_ms_head.pt"
    fp32_model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    fp32_model.eval()
    n_params = sum(p.numel() for p in fp32_model.parameters())
    print(f"Loaded PostNet v5-MS ({n_params} params) from {ckpt}", flush=True)

    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    ds = DefogDataset(os.path.join(root, "train", "hazy"), os.path.join(root, "train", "clean"), patch=256, repeat=4)
    calib_tensors = [ds[i][0].to(device) for i in range(64)]
    calib_loader = DataLoader(calib_tensors, batch_size=8, shuffle=False)

    m_fp32 = eval_defog_on_val(fp32_model, device)
    print(f"[FP32 PostNet v5-MS] {m_fp32}", flush=True)

    # Quark W4A8 Per-Channel PTQ
    qcfg = build_quark_w4a8_config()
    quantizer = ModelQuantizer(qcfg)
    qmodel = quantizer.quantize_model(copy.deepcopy(fp32_model), calib_loader)
    qmodel.eval()
    m_ptq = eval_defog_on_val(qmodel, device)
    print(f"[Quark W4A8 PTQ]     {m_ptq}", flush=True)
    torch.save(qmodel.state_dict(), os.path.join(out_run, "quark_w4a8_ptq.pt"))
    qmodel_ptq_snap = copy.deepcopy(qmodel).eval()

    # Quark W4A8 Per-Channel QAT
    print(f"\n[Quark W4A8 QAT] Fine-tuning {qat_iters} iters on Defog_Synth...", flush=True)
    qat_loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    qmodel.train()
    set_quark_qat_mode(qmodel, freeze_observers=True)
    charb = CharbonnierLoss(eps=1e-3).to(device)
    opt = torch.optim.AdamW(qmodel.parameters(), lr=5e-4, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=qat_iters, eta_min=1e-5)

    t0 = time.time()
    it = 0
    while it < qat_iters:
        for hz, cl in qat_loader:
            it += 1
            hz, cl = hz.to(device, non_blocking=True), cl.to(device, non_blocking=True)
            with torch.no_grad():
                fp_out, _, _ = fp32_model(hz, strength=1.0)
            opt.zero_grad(set_to_none=True)
            q_out, _, _ = qmodel(hz, strength=1.0)
            loss = charb(q_out, cl) + 0.5 * charb(q_out, fp_out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qmodel.parameters(), 1.0)
            opt.step()
            sch.step()
            if it % 500 == 0 or it == qat_iters:
                print(f"  [PostNet v5-MS W4A8 QAT] iter {it:4d}/{qat_iters} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
            if it >= qat_iters:
                break

    qmodel.eval()
    m_qat = eval_defog_on_val(qmodel, device)
    print(f"[Quark W4A8 QAT]     {m_qat}", flush=True)
    torch.save(qmodel.state_dict(), os.path.join(out_run, "quark_w4a8_qat.pt"))

    # Export ONNX QDQ
    dummy_in = torch.rand(1, 3, 256, 256, device=device)
    onnx_paths = try_export_quark_onnx(PostNetV5MSExportWrapper(qmodel), os.path.join(out_run, "onnx"), dummy_in, "PostNet_v5_MS_W4A8_QAT")

    # Visual comparison on night_mist val sample
    hp = sorted(glob.glob(os.path.join(root, "val", "hazy", "*_night_mist.png")))[0]
    cp = os.path.join(root, "val", "clean", os.path.basename(hp))
    hz_t = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
    cl_t = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
    with torch.no_grad():
        o_fp32, _, _ = fp32_model(hz_t, strength=1.0)
        o_ptq, _, _ = qmodel_ptq_snap(hz_t, strength=1.0)
        o_qat, _, _ = qmodel(hz_t, strength=1.0)
    save_row_strip(
        [
            (f"1. FP32 v5-MS ({calc_psnr(o_fp32, cl_t, 2, True):.2f}dB)", _to_pil_rgb(o_fp32)),
            (f"2. Quark W4A8 PTQ ({calc_psnr(o_ptq, cl_t, 2, True):.2f}dB)", _to_pil_rgb(o_ptq)),
            (f"3. Quark W4A8 QAT ({calc_psnr(o_qat, cl_t, 2, True):.2f}dB)", _to_pil_rgb(o_qat)),
            ("4. Clean GT", _to_pil_rgb(cl_t)),
        ],
        os.path.join(out_vis, "postnet_v5_ms_quark_w4a8_compare.png"),
    )

    return {
        "model": "PostNet v5-MS (MultiScaleAffineDefogHead)",
        "params": n_params,
        "quant_config": "AMD Quark 0.11.2 | W4A8 (INT4 per-channel sym ch_axis=0, INT8 per-tensor asym static)",
        "fp32": m_fp32,
        "quark_w4a8_ptq": m_ptq,
        "quark_w4a8_qat": m_qat,
        "onnx_files": onnx_paths,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, default="all", choices=["l8_sr", "postnet_v5_ms", "all"])
    parser.add_argument("--qat_iters", type=int, default=1500)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"AMD Quark version: {quark.__version__} | Device: {device}", flush=True)

    results = {}
    if args.target in ("l8_sr", "all"):
        results["l8_sr"] = quantize_l8_sr(device, qat_iters=args.qat_iters)
    if args.target in ("postnet_v5_ms", "all"):
        results["postnet_v5_ms"] = quantize_postnet_v5_ms(device, qat_iters=args.qat_iters)

    out_json = "/home/jason/Project/SuperResolution/comparisons/quark_w4a8/metrics_quark_w4a8.json"
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved full Quark W4A8 metrics to {out_json}", flush=True)


if __name__ == "__main__":
    main()
