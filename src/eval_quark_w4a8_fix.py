import os
import sys
import copy
import glob
import json
import time
import random
import importlib
import pkgutil
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# PyTorch 2.11 compatibility shim for AMD Quark 0.11.x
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

from quark.torch import ModelQuantizer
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
from quant_quark_w4a8 import sobel_edge_loss, try_export_quark_onnx, PostNetV5MSExportWrapper


def build_quark_config(w8_io_layers: list[str] | None = None) -> QConfig:
    """
    AMD Quark 8a4w per-channel config:
      - Global: INT8 static per-tensor activation + INT4 symmetric per-channel (ch_axis=0) weight
      - Optional w8_io_layers: keep specified tiny I/O convs at INT8 per-channel weight (W8A8)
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
    w4_spec = QTensorConfig(
        dtype=Dtype.int4,
        qscheme=QSchemeType.per_channel,
        observer_cls=PerChannelMinMaxObserver,
        ch_axis=0,
        symmetric=True,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    w8_spec = QTensorConfig(
        dtype=Dtype.int8,
        qscheme=QSchemeType.per_channel,
        observer_cls=PerChannelMinMaxObserver,
        ch_axis=0,
        symmetric=True,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    layer_qcfg = {}
    if w8_io_layers:
        w8_layer = QLayerConfig(input_tensors=act_spec, output_tensors=act_spec, weight=w8_spec)
        for lname in w8_io_layers:
            layer_qcfg[lname] = w8_layer
    return QConfig(
        global_quant_config=QLayerConfig(input_tensors=act_spec, output_tensors=act_spec, weight=w4_spec),
        layer_quant_config=layer_qcfg,
    )


def set_observer_state(qmodel: nn.Module, enable_obs: bool):
    for m in qmodel.modules():
        if hasattr(m, "enable_fake_quant"):
            m.enable_fake_quant()
        if enable_obs and hasattr(m, "enable_observer"):
            m.enable_observer()
        elif (not enable_obs) and hasattr(m, "disable_observer"):
            m.disable_observer()


def train_sr_qat(fp32_model, qmodel, qat_loader, device, iters: int = 3000, tag: str = ""):
    qmodel.train()
    charb = CharbonnierLoss(eps=1e-3).to(device)
    sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    opt = torch.optim.AdamW(qmodel.parameters(), lr=3e-4, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=5e-6)

    # Unfreeze observers for first 50% so activation scales adapt to 4-bit weight updates, then freeze!
    set_observer_state(qmodel, enable_obs=True)
    t0 = time.time()
    it = 0
    while it < iters:
        for (lr_b,) in qat_loader:
            it += 1
            if it == iters // 2:
                set_observer_state(qmodel, enable_obs=False)
            lr_b = lr_b.to(device, non_blocking=True)
            if random.random() < 0.5:
                lr_b = torch.flip(lr_b, dims=[3])
            if random.random() < 0.5:
                lr_b = torch.flip(lr_b, dims=[2])
            with torch.no_grad():
                teacher = fp32_model(lr_b).clamp(0.0, 1.0)
            opt.zero_grad(set_to_none=True)
            out = qmodel(lr_b)
            loss = charb(out, teacher) + 0.15 * sobel_edge_loss(out, teacher, sx, sy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qmodel.parameters(), 1.0)
            opt.step()
            sch.step()
            if it % 1000 == 0 or it == iters:
                print(f"  [{tag}] iter {it:4d}/{iters} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
            if it >= iters:
                break
    qmodel.eval()
    return qmodel


def eval_sr_val(model, val_items, device, overlap: int = 8, max_images: int = 20):
    model.eval()
    pc, sc, pd, sd = [], [], [], []
    with torch.no_grad():
        for _, lr_c, lr_d, hr in val_items[:max_images]:
            lr_ct = torch.from_numpy(lr_c).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            lr_dt = torch.from_numpy(lr_d).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            oc = infer_tiled(model, lr_ct, tile=128, overlap=overlap, scale=2).clamp(0.0, 1.0)
            od = infer_tiled(model, lr_dt, tile=128, overlap=overlap, scale=2).clamp(0.0, 1.0)
            pc.append(calc_psnr(oc, hr_t, 4, True))
            sc.append(calc_ssim_y(oc, hr_t, 4))
            pd.append(calc_psnr(od, hr_t, 4, True))
            sd.append(calc_ssim_y(od, hr_t, 4))
    return {
        "clean_psnr": round(float(np.mean(pc)), 2),
        "clean_ssim": round(float(np.mean(sc)), 4),
        "deg_psnr": round(float(np.mean(pd)), 2),
        "deg_ssim": round(float(np.mean(sd)), 4),
    }


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_vis = "/home/jason/Project/SuperResolution/comparisons/quark_w4a8"
    os.makedirs(out_vis, exist_ok=True)

    # ==================== PART 1: L8 2x SR ====================
    print("\n=== PART 1: L8 SR Seamless Overlap=8 + Active-Observer 3K QAT + W8-I/O Comparison ===", flush=True)
    fp32_sr = build_model("exp0_baseline").to(device)
    fp32_sr.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/L8_deblur_denoise_sharp/best_deployed.pt", map_location=device, weights_only=True))
    fp32_sr.eval()

    div2k_lr_paths = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_LR_bicubic/X2/*.png"))
    div2k_hr_paths = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_HR/*.png"))
    rng = random.Random(42)

    patches = []
    for idx in range(0, min(len(div2k_lr_paths), 640), 2):  # 320 diverse patches
        lr_img = load_bgr_uint8(div2k_lr_paths[idx])
        hr_img = load_bgr_uint8(div2k_hr_paths[idx])
        lh, lw = lr_img.shape[:2]
        y = rng.randint(0, max(0, lh - 128))
        x = rng.randint(0, max(0, lw - 128))
        lr_c = lr_img[y : y + 128, x : x + 128]
        hr_c = hr_img[y * 2 : (y + 128) * 2, x * 2 : (x + 128) * 2]
        if idx % 3 != 0:
            lr_c = apply_deblur_denoise_degradation(lr_c, hr_c, rng=rng)
        patches.append(torch.from_numpy(np.ascontiguousarray(lr_c)).permute(2, 0, 1).float().div_(255.0))

    calib_loader = DataLoader([p.to(device) for p in patches[:64]], batch_size=8, shuffle=False)
    qat_loader = DataLoader(TensorDataset(torch.stack(patches, dim=0)), batch_size=16, shuffle=True, drop_last=True)
    val_items = build_fixed_degraded_val("/home/jason/Project/SuperResolution/data/DIV2K", scale=2)

    # 1A. Strict All-Layer W4A8 QAT v2
    q_all = ModelQuantizer(build_quark_config(w8_io_layers=None)).quantize_model(copy.deepcopy(fp32_sr), calib_loader)
    q_all = train_sr_qat(fp32_sr, q_all, qat_loader, device, iters=3000, tag="L8 All-W4A8 v2")

    # 1B. W4A8-Body + W8A8-I/O (keep conv_near + fusion at W8A8, all 24 block convs at W4A8)
    w8_sr_layers = ["conv_near", "fusion.0", "fusion.1"]
    q_mix = ModelQuantizer(build_quark_config(w8_io_layers=w8_sr_layers)).quantize_model(copy.deepcopy(fp32_sr), calib_loader)
    q_mix = train_sr_qat(fp32_sr, q_mix, qat_loader, device, iters=3000, tag="L8 W4A8+W8IO")

    # Save checkpoints & ONNX
    os.makedirs("/home/jason/Project/SuperResolution/runs/quark_w4a8_l8_sr_v2", exist_ok=True)
    torch.save(q_all.state_dict(), "/home/jason/Project/SuperResolution/runs/quark_w4a8_l8_sr_v2/all_w4a8_qat_v2.pt")
    torch.save(q_mix.state_dict(), "/home/jason/Project/SuperResolution/runs/quark_w4a8_l8_sr_v2/w4a8_w8io_qat.pt")
    dummy_sr = torch.rand(1, 3, 128, 128, device=device)
    try_export_quark_onnx(q_all, "/home/jason/Project/SuperResolution/runs/quark_w4a8_l8_sr_v2/onnx_all_w4a8", dummy_sr, "L8_All_W4A8_v2")
    try_export_quark_onnx(q_mix, "/home/jason/Project/SuperResolution/runs/quark_w4a8_l8_sr_v2/onnx_w4a8_w8io", dummy_sr, "L8_W4A8_W8IO")

    # Benchmark 20 val images (compare overlap=0 vs overlap=8!)
    sr_metrics = {
        "fp32_ov8": eval_sr_val(fp32_sr, val_items, device, overlap=8, max_images=20),
        "all_w4a8_v2_ov0": eval_sr_val(q_all, val_items, device, overlap=0, max_images=20),
        "all_w4a8_v2_ov8": eval_sr_val(q_all, val_items, device, overlap=8, max_images=20),
        "w4a8_w8io_ov8": eval_sr_val(q_mix, val_items, device, overlap=8, max_images=20),
    }
    print("\n[L8 SR 20-Val Summary]", json.dumps(sr_metrics, indent=2), flush=True)

    # Save 6 diverse DIV2K Val images (indices 0, 3, 7, 11, 15, 19)
    sample_indices = [0, 3, 7, 11, 15, 19]
    for si in sample_indices:
        stem, lr_c, lr_d, hr = val_items[si]
        lr_dt = torch.from_numpy(lr_d).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        with torch.no_grad():
            o_fp = infer_tiled(fp32_sr, lr_dt, tile=128, overlap=8, scale=2).clamp(0.0, 1.0)
            o_ov0 = infer_tiled(q_all, lr_dt, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
            o_ov8 = infer_tiled(q_all, lr_dt, tile=128, overlap=8, scale=2).clamp(0.0, 1.0)
            o_mix = infer_tiled(q_mix, lr_dt, tile=128, overlap=8, scale=2).clamp(0.0, 1.0)
        h, w = hr_t.shape[2], hr_t.shape[3]
        # Deliberately crop across a 256px tile boundary so seams (if any!) are right in the center!
        y0 = max(0, (h // 512) * 256 - 256)
        x0 = max(0, (w // 512) * 256 - 256)
        y0 = min(y0, h - 512)
        x0 = min(x0, w - 512)
        sl = (slice(None), slice(None), slice(y0, y0 + 512), slice(x0, x0 + 512))
        save_row_strip(
            [
                (f"1. FP32 ov=8 ({calc_psnr(o_fp, hr_t, 4, True):.2f}dB)", _to_pil_rgb(o_fp[sl])),
                (f"2. All-W4A8 ov=0 ({calc_psnr(o_ov0, hr_t, 4, True):.2f}dB)", _to_pil_rgb(o_ov0[sl])),
                (f"3. All-W4A8 ov=8 ({calc_psnr(o_ov8, hr_t, 4, True):.2f}dB)", _to_pil_rgb(o_ov8[sl])),
                (f"4. W4A8+W8IO ov=8 ({calc_psnr(o_mix, hr_t, 4, True):.2f}dB)", _to_pil_rgb(o_mix[sl])),
            ],
            os.path.join(out_vis, f"multi_sr_{stem}_compare.png"),
        )

    # ==================== PART 2: PostNet v5-MS ====================
    print("\n=== PART 2: PostNet v5-MS Active-Observer 3K QAT + W8-Head Comparison ===", flush=True)
    fp32_defog = MultiScaleAffineDefogHead().to(device)
    fp32_defog.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/postnet_v5_ms_defog/best_defog_ms_head.pt", map_location=device, weights_only=True))
    fp32_defog.eval()

    root_defog = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    ds_defog = DefogDataset(os.path.join(root_defog, "train", "hazy"), os.path.join(root_defog, "train", "clean"), patch=256, repeat=6)
    calib_defog = DataLoader([ds_defog[i][0].to(device) for i in range(64)], batch_size=8, shuffle=False)
    qat_defog_loader = DataLoader(ds_defog, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    def train_defog_qat(qm, iters=3000, tag=""):
        qm.train()
        charb = CharbonnierLoss(eps=1e-3).to(device)
        opt = torch.optim.AdamW(qm.parameters(), lr=4e-4, weight_decay=1e-5)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=5e-6)
        set_observer_state(qm, enable_obs=True)
        t0 = time.time()
        it = 0
        while it < iters:
            for hz, cl in qat_defog_loader:
                it += 1
                if it == iters // 2:
                    set_observer_state(qm, enable_obs=False)
                hz, cl = hz.to(device, non_blocking=True), cl.to(device, non_blocking=True)
                with torch.no_grad():
                    fp_o, _, _ = fp32_defog(hz, strength=1.0)
                opt.zero_grad(set_to_none=True)
                q_o, _, _ = qm(hz, strength=1.0)
                loss = charb(q_o, cl) + 0.5 * charb(q_o, fp_o)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(qm.parameters(), 1.0)
                opt.step()
                sch.step()
                if it % 1000 == 0 or it == iters:
                    print(f"  [{tag}] iter {it:4d}/{iters} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
                if it >= iters:
                    break
        qm.eval()
        return qm

    qd_all = ModelQuantizer(build_quark_config(w8_io_layers=None)).quantize_model(copy.deepcopy(fp32_defog), calib_defog)
    qd_all = train_defog_qat(qd_all, iters=3000, tag="Defog All-W4A8 v2")

    # Keep only the tiny 48-param affine output head (12->4) at W8A8 so color balance b_BGR has zero quantization step!
    qd_mix = ModelQuantizer(build_quark_config(w8_io_layers=["head"])).quantize_model(copy.deepcopy(fp32_defog), calib_defog)
    qd_mix = train_defog_qat(qd_mix, iters=3000, tag="Defog W4A8+W8Head")

    os.makedirs("/home/jason/Project/SuperResolution/runs/quark_w4a8_postnet_v5_ms_v2", exist_ok=True)
    torch.save(qd_all.state_dict(), "/home/jason/Project/SuperResolution/runs/quark_w4a8_postnet_v5_ms_v2/all_w4a8_qat_v2.pt")
    torch.save(qd_mix.state_dict(), "/home/jason/Project/SuperResolution/runs/quark_w4a8_postnet_v5_ms_v2/w4a8_w8head_qat.pt")
    dummy_df = torch.rand(1, 3, 256, 256, device=device)
    try_export_quark_onnx(PostNetV5MSExportWrapper(qd_mix), "/home/jason/Project/SuperResolution/runs/quark_w4a8_postnet_v5_ms_v2/onnx_w4a8_w8head", dummy_df, "Defog_W4A8_W8Head")

    # Eval on all 100 Defog_Synth/val + save 1 visual strip per category (4 images)
    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    val_hazy_paths = sorted(glob.glob(os.path.join(root_defog, "val", "hazy", "*.png")))
    defog_models = [("fp32", fp32_defog), ("all_w4a8_v2", qd_all), ("w4a8_w8head", qd_mix)]
    defog_stats = {m: {c: {"psnr": [], "ssim": []} for c in cats} for m, _ in defog_models}
    saved_c = set()
    with torch.no_grad():
        for hp in val_hazy_paths:
            fn = os.path.basename(hp)
            cat = next(c for c in cats if c in fn)
            cp = os.path.join(root_defog, "val", "clean", fn)
            hz_t = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl_t = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            outs = {}
            for mname, mod in defog_models:
                o, _, _ = mod(hz_t, strength=1.0)
                outs[mname] = o
                defog_stats[mname][cat]["psnr"].append(calc_psnr(o, cl_t, 2, True))
                defog_stats[mname][cat]["ssim"].append(calc_ssim_y(o, cl_t, 2))
            if cat not in saved_c:
                saved_c.add(cat)
                save_row_strip(
                    [
                        (f"1. FP32 ({calc_psnr(outs['fp32'], cl_t, 2, True):.2f}dB)", _to_pil_rgb(outs["fp32"])),
                        (f"2. All-W4A8 v2 ({calc_psnr(outs['all_w4a8_v2'], cl_t, 2, True):.2f}dB)", _to_pil_rgb(outs["all_w4a8_v2"])),
                        (f"3. W4A8+W8Head ({calc_psnr(outs['w4a8_w8head'], cl_t, 2, True):.2f}dB)", _to_pil_rgb(outs["w4a8_w8head"])),
                        ("4. Clean GT", _to_pil_rgb(cl_t)),
                    ],
                    os.path.join(out_vis, f"multi_defog_{cat}_compare.png"),
                )

    defog_summary = {
        m: {c: {"psnr": round(float(np.mean(defog_stats[m][c]["psnr"])), 2), "ssim": round(float(np.mean(defog_stats[m][c]["ssim"])), 4)} for c in cats}
        for m, _ in defog_models
    }
    print("\n[PostNet v5-MS 100-Val Summary]", json.dumps(defog_summary, indent=2), flush=True)

    with open(os.path.join(out_vis, "metrics_quark_w4a8_v2_fix.json"), "w") as f:
        json.dump({"l8_sr": sr_metrics, "postnet_v5_ms": defog_summary}, f, indent=2)
    print("\n[ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
