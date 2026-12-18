import os
import glob
import json
import time
import random
import numpy as np
import onnx
from onnx import version_converter
import onnxruntime as ort
import torch

from quark.onnx import (
    ModelQuantizer,
    Config,
    QuantizationConfig,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    CalibrationDataReader,
    get_library_path,
)

from models import build_model
from dataset import load_bgr_uint8
from metrics import calc_psnr, calc_ssim_y
from train import set_seed
from train_loss_ablation import build_fixed_degraded_val
from train_l8_deblur_denoise import apply_deblur_denoise_degradation
from train_postnet_defog import _to_pil_rgb, save_row_strip


class ArrayCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: list[np.ndarray]):
        self.input_name = input_name
        self.samples = samples
        self._iter = iter(self.samples)

    def get_next(self):
        nxt = next(self._iter, None)
        if nxt is None:
            return None
        return {self.input_name: nxt}

    def rewind(self):
        self._iter = iter(self.samples)


def infer_tiled_onnx(sess: ort.InferenceSession, img_bgr_u8: np.ndarray, tile: int = 128, overlap: int = 8, scale: int = 2) -> np.ndarray:
    in_name = sess.get_inputs()[0].name
    h, w, _ = img_bgr_u8.shape
    x = img_bgr_u8.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None, ...]

    out_h, out_w = h * scale, w * scale
    out = np.zeros((1, 3, out_h, out_w), dtype=np.float32)
    step = tile - 2 * overlap

    x_pad = np.pad(x, ((0, 0), (0, 0), (overlap, overlap), (overlap, overlap)), mode="edge")
    hp, wp = x_pad.shape[2], x_pad.shape[3]

    for y in range(0, h, step):
        for x0 in range(0, w, step):
            y_end = min(y + tile, hp)
            x_end = min(x0 + tile, wp)
            patch = x_pad[:, :, y:y_end, x0:x_end]
            ph, pw = patch.shape[2], patch.shape[3]
            if ph < tile or pw < tile:
                patch = np.pad(patch, ((0, 0), (0, 0), (0, tile - ph), (0, tile - pw)), mode="edge")
            pred = sess.run(None, {in_name: patch})[0]
            valid_h = min(step, h - y)
            valid_w = min(step, w - x0)
            out[:, :, y * scale : (y + valid_h) * scale, x0 * scale : (x0 + valid_w) * scale] = pred[
                :, :, overlap * scale : (overlap + valid_h) * scale, overlap * scale : (overlap + valid_w) * scale
            ]
    return np.clip(out, 0.0, 1.0)


def eval_onnx_on_val(onnx_path: str, val_items, max_images: int = 20):
    so = ort.SessionOptions()
    so.register_custom_ops_library(get_library_path("CPU"))
    so.log_severity_level = 3
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])

    pc, sc, pd, sd = [], [], [], []
    for _, lr_c, lr_d, hr in val_items[:max_images]:
        oc = torch.from_numpy(infer_tiled_onnx(sess, lr_c, tile=128, overlap=8, scale=2))
        od = torch.from_numpy(infer_tiled_onnx(sess, lr_d, tile=128, overlap=8, scale=2))
        hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        pc.append(calc_psnr(oc, hr_t, 4, True))
        sc.append(calc_ssim_y(oc, hr_t, 4))
        pd.append(calc_psnr(od, hr_t, 4, True))
        sd.append(calc_ssim_y(od, hr_t, 4))
    return {
        "clean_psnr": round(float(np.mean(pc)), 2),
        "clean_ssim": round(float(np.mean(sc)), 4),
        "deg_psnr": round(float(np.mean(pd)), 2),
        "deg_ssim": round(float(np.mean(sd)), 4),
    }, sess


def main():
    set_seed(42)
    out_dir = "/home/jason/Project/SuperResolution/runs/quark_onnx_w4a8_l8_sr"
    out_vis = "/home/jason/Project/SuperResolution/comparisons/quark_w4a8"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(out_vis, exist_ok=True)

    # 1. Export FP32 L8 SR to ONNX opset 21 (required for native ORT QInt4 QDQ!)
    fp32_onnx_17 = os.path.join(out_dir, "l8_sr_fp32_op17.onnx")
    fp32_onnx = os.path.join(out_dir, "l8_sr_fp32.onnx")
    model = build_model("exp0_baseline").eval()
    model.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/L8_deblur_denoise_sharp/best_deployed.pt", map_location="cpu", weights_only=True))
    dummy = torch.rand(1, 3, 128, 128)
    torch.onnx.export(
        model,
        dummy,
        fp32_onnx_17,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        do_constant_folding=True,
        dynamo=False,
    )
    m_onnx = version_converter.convert_version(onnx.load(fp32_onnx_17), 21)
    onnx.save(m_onnx, fp32_onnx)

    io_weight_tensors = [
        init.name for init in m_onnx.graph.initializer
        if ("conv_near.weight" in init.name or "fusion.0.weight" in init.name or "fusion.1.weight" in init.name)
    ]
    print(f"[ONNX] Exported opset-21 {fp32_onnx} | I/O weight tensors for W8IO: {io_weight_tensors}", flush=True)

    # 2. Build 32 real DIV2K calibration tiles (128x128, mix clean + degraded)
    div2k_lr = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_LR_bicubic/X2/*.png"))
    div2k_hr = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_HR/*.png"))
    rng = random.Random(42)
    calib_samples = []
    for idx in range(0, min(len(div2k_lr), 320), 10):
        lr_img = load_bgr_uint8(div2k_lr[idx])
        hr_img = load_bgr_uint8(div2k_hr[idx])
        lh, lw = lr_img.shape[:2]
        y, x = rng.randint(0, max(0, lh - 128)), rng.randint(0, max(0, lw - 128))
        lr_c = lr_img[y : y + 128, x : x + 128]
        hr_c = hr_img[y * 2 : (y + 128) * 2, x * 2 : (x + 128) * 2]
        if idx % 20 == 10:
            lr_c = apply_deblur_denoise_degradation(lr_c, hr_c, rng=rng)
        arr = np.transpose(lr_c.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        calib_samples.append(np.ascontiguousarray(arr))

    val_items = build_fixed_degraded_val("/home/jason/Project/SuperResolution/data/DIV2K", scale=2)

    w8_overrides = {
        tname: [{"quant_type": QuantType.QInt8, "symmetric": True}] for tname in io_weight_tensors
    }

    def make_cfg(include_fast_ft=False, fast_ft_params=None, extra_overrides=None):
        extra = {"ActivationSymmetric": False, "WeightSymmetric": True}
        if fast_ft_params:
            extra["FastFinetune"] = fast_ft_params
        if extra_overrides:
            extra["TensorQuantOverrides"] = extra_overrides
        q = QuantizationConfig(
            calibrate_method=CalibrationMethod.MinMax,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt4,
            per_channel=True,
            include_fast_ft=include_fast_ft,
            extra_options=extra,
        )
        return Config(global_quant_config=q)

    experiments = [
        ("quark_onnx_all_w4a8_ptq", make_cfg(False)),
        (
            "quark_onnx_all_w4a8_adaround",
            make_cfg(
                True,
                {
                    "OptimAlgorithm": "adaround",
                    "OptimDevice": "cuda:0",
                    "InferDevice": "cpu",
                    "NumIterations": 1000,
                    "BatchSize": 4,
                    "LearningRate": 0.1,
                    "EarlyStop": True,
                },
            ),
        ),
        (
            "quark_onnx_all_w4a8_adaquant",
            make_cfg(
                True,
                {
                    "OptimAlgorithm": "adaquant",
                    "OptimDevice": "cuda:0",
                    "InferDevice": "cpu",
                    "NumIterations": 1000,
                    "BatchSize": 4,
                    "LearningRate": 1e-4,
                    "EarlyStop": True,
                },
            ),
        ),
        (
            "quark_onnx_w4a8_w8io_adaquant",
            make_cfg(
                True,
                {
                    "OptimAlgorithm": "adaquant",
                    "OptimDevice": "cuda:0",
                    "InferDevice": "cpu",
                    "NumIterations": 1000,
                    "BatchSize": 4,
                    "LearningRate": 1e-4,
                    "EarlyStop": True,
                },
                extra_overrides=w8_overrides,
            ),
        ),
    ]

    results = {}
    sessions = {}
    for name, qcfg in experiments:
        print(f"\n{'='*70}\n[QUARK.ONNX] Running {name} ...\n{'='*70}", flush=True)
        q_onnx = os.path.join(out_dir, f"{name}.onnx")
        t0 = time.time()
        try:
            reader = ArrayCalibReader("input", calib_samples)
            quantizer = ModelQuantizer(qcfg)
            quantizer.quantize_model(fp32_onnx, q_onnx, reader)
            dt = round(time.time() - t0, 1)
            metrics, sess = eval_onnx_on_val(q_onnx, val_items, max_images=20)
            metrics["quant_sec"] = dt
            metrics["onnx_path"] = q_onnx
            results[name] = metrics
            sessions[name] = sess
            print(f"[{name}] ({dt}s) Clean={metrics['clean_psnr']:.2f}dB/{metrics['clean_ssim']:.4f} | Deg={metrics['deg_psnr']:.2f}dB/{metrics['deg_ssim']:.4f}", flush=True)
        except Exception as e:
            print(f"[{name}] FAILED: {e}", flush=True)
            results[name] = {"error": str(e)}

    if sessions:
        stem, lr_c, lr_d, hr = val_items[0]
        hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        h, w = hr_t.shape[2], hr_t.shape[3]
        y0 = min(max(0, (h // 512) * 256 - 256), h - 512)
        x0 = min(max(0, (w // 512) * 256 - 256), w - 512)
        sl = (slice(None), slice(None), slice(y0, y0 + 512), slice(x0, x0 + 512))
        panels = []
        for idx, (mname, sess) in enumerate(sessions.items(), 1):
            od = torch.from_numpy(infer_tiled_onnx(sess, lr_d, tile=128, overlap=8, scale=2))
            short = mname.replace("quark_onnx_", "")
            panels.append((f"{idx}. {short} ({calc_psnr(od, hr_t, 4, True):.2f}dB)", _to_pil_rgb(od[sl])))
        save_row_strip(panels, os.path.join(out_vis, f"quark_onnx_adaround_adaquant_{stem}.png"))

    out_json = os.path.join(out_vis, "metrics_quark_onnx_adaround.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[QUARK.ONNX ALL DONE] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
