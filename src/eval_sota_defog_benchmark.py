import os
import glob
import json
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from metrics import calc_psnr, calc_ssim_y
from train_postnet_defog import dcp_dehaze_baseline, _load_bgr, _to_pil_rgb
from train_unicolor_ms_v2 import UniColorMSV2
from train_unicolor_noglobal_lite import UniColorNoGlobal
from eval_gctx_ablation import compute_global_gctx, forward_v2_with_override_gctx, measure_cross_seam
from sota_defog.aodnet import AODNet
from sota_defog.gunet import gunet_t
from sota_defog.dehazeformer import dehazeformer_t
from sota_defog.MixDehazeNet import MixDehazeNet_t


@torch.no_grad()
def run_tiled_generic(fn_tile, img_hr: torch.Tensor, tile_hr: int = 256, overlap_hr: int = 16, align: int = 32) -> torch.Tensor:
    """Exact 2x2 (128x128 LR = 256x256 HR) tile inference with overlap=8 LR (=16px HR)."""
    _, _, H, W = img_hr.shape
    out = torch.zeros_like(img_hr)
    for y0 in range(0, H, tile_hr):
        for x0 in range(0, W, tile_hr):
            y1 = min(y0 + tile_hr, H)
            x1 = min(x0 + tile_hr, W)

            py0 = max(y0 - overlap_hr, 0)
            px0 = max(x0 - overlap_hr, 0)
            py1 = min(y1 + overlap_hr, H)
            px1 = min(x1 + overlap_hr, W)

            patch = img_hr[:, :, py0:py1, px0:px1]
            ph, pw = patch.shape[2], patch.shape[3]
            th = max(64, ((ph + align - 1) // align) * align)
            tw = max(64, ((pw + align - 1) // align) * align)
            pad_b = th - ph
            pad_r = tw - pw
            patch_in = (F.pad(patch, (0, pad_r, 0, pad_b), mode="replicate") if (pad_b or pad_r) else patch).contiguous()

            res = fn_tile(patch_in)[:, :, :ph, :pw]
            oy0 = y0 - py0
            ox0 = x0 - px0
            out[:, :, y0:y1, x0:x1] = res[:, :, oy0:oy0 + (y1 - y0), ox0:ox0 + (x1 - x0)]
    return out


def count_conv_linear_macs_and_act_kb(model: nn.Module, inp: torch.Tensor):
    """Profile Conv2d + Linear MACs and peak single-layer (in+out) INT8 activation KB via hooks."""
    total_macs = 0
    max_io_bytes = 0
    sum_skip_bytes = 0
    hooks = []

    def hook_fn(mod, inputs, output):
        nonlocal total_macs, max_io_bytes
        x = inputs[0]
        if isinstance(output, torch.Tensor):
            out_t = output
        elif isinstance(output, (tuple, list)):
            out_t = output[0]
        else:
            return
        if isinstance(mod, nn.Conv2d):
            oh, ow = out_t.shape[2], out_t.shape[3]
            kh, kw = mod.kernel_size
            macs = oh * ow * mod.out_channels * (mod.in_channels // mod.groups) * kh * kw
            total_macs += macs
        elif isinstance(mod, nn.Linear):
            total_macs += int(x.numel() // x.shape[-1]) * mod.in_features * mod.out_features
        # INT8 1 byte per element for input + output
        io_bytes = x.numel() + out_t.numel()
        if io_bytes > max_io_bytes:
            max_io_bytes = io_bytes

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook_fn))

    with torch.no_grad():
        _ = model(inp)
    for h in hooks:
        h.remove()
    return total_macs, max_io_bytes / 1024.0


def save_2row_comparison(top_panels, bot_panels, out_path, tile_size=360):
    """Save a crisp 2-row grid: Top = Whole-Image (512x512), Bottom = Tile-Based (2x2)."""
    ncols = len(top_panels)
    hdr_h = 34
    pad = 4
    W = ncols * tile_size + (ncols - 1) * pad
    H = 2 * (tile_size + hdr_h) + pad
    canvas = Image.new("RGB", (W, H), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)

    for r_idx, row in enumerate([top_panels, bot_panels]):
        y_off = r_idx * (tile_size + hdr_h + pad)
        for c_idx, (title, pil_img) in enumerate(row):
            x_off = c_idx * (tile_size + pad)
            im = pil_img.resize((tile_size, tile_size), Image.BICUBIC)
            canvas.paste(im, (x_off, y_off + hdr_h))
            draw.rectangle([x_off, y_off, x_off + tile_size, y_off + hdr_h], fill=(28, 30, 36))
            draw.text((x_off + 6, y_off + 10), title, fill=(240, 240, 245))
    canvas.save(out_path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/sota_defog_benchmark"
    os.makedirs(out_dir, exist_ok=True)

    # Load all models
    m_aod = AODNet().to(device).eval()
    m_aod.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/sota_defog/aodnet/best_aodnet.pt", map_location=device, weights_only=True))

    m_gunet = gunet_t().to(device).eval()
    m_gunet.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/sota_defog/gunet_t/best_gunet_t.pt", map_location=device, weights_only=True))

    m_df = dehazeformer_t().to(device).eval()
    m_df.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/sota_defog/dehazeformer_t/best_dehazeformer_t.pt", map_location=device, weights_only=True))

    m_mix = MixDehazeNet_t().to(device).eval()
    m_mix.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/sota_defog/mixdehazenet_t/best_mixdehazenet_t.pt", map_location=device, weights_only=True))

    m_optb = UniColorNoGlobal(ch_loc=8, ch_ctx=12, defog_smooth_k=5).to(device).eval()
    m_optb.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/unicolor_noglobal_lite/best_unicolor_noglobal_lite.pt", map_location=device, weights_only=True))

    m_opta = UniColorMSV2(ch_loc=8, ch_ctx=24).to(device).eval()
    m_opta.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/unicolor_ms_v2/best_unicolor_ms_v2.pt", map_location=device, weights_only=True))

    def wrap_neg1(model, align=32):
        def _f(x):
            _, _, H, W = x.shape
            pb = (align - H % align) % align
            pr = (align - W % align) % align
            xp = F.pad(x, (0, pr, 0, pb), mode="replicate") if (pb or pr) else x
            y = model(xp * 2.0 - 1.0)[:, :, :H, :W]
            return (y * 0.5 + 0.5).clamp(0.0, 1.0)
        return _f

    method_order = [
        "DCP",
        "AOD-Net",
        "gUNet-T",
        "DehazeFormer-T",
        "MixDehazeNet-T",
        "Ours_OptB_NoGlobal",
        "Ours_OptA_SharedGctx",
    ]

    def run_method(name, img, tiled: bool):
        if name == "DCP":
            fn = lambda p: dcp_dehaze_baseline(p)
            return run_tiled_generic(fn, img, align=16) if tiled else fn(img)
        elif name == "AOD-Net":
            fn = lambda p: m_aod(p)
            return run_tiled_generic(fn, img, align=16) if tiled else fn(img)
        elif name == "gUNet-T":
            fn = wrap_neg1(m_gunet)
            return run_tiled_generic(fn, img, align=32) if tiled else fn(img)
        elif name == "DehazeFormer-T":
            fn = wrap_neg1(m_df)
            return run_tiled_generic(fn, img, align=32) if tiled else fn(img)
        elif name == "MixDehazeNet-T":
            fn = wrap_neg1(m_mix)
            return run_tiled_generic(fn, img, align=32) if tiled else fn(img)
        elif name == "Ours_OptB_NoGlobal":
            def _optb(p):
                _, _, H, W = p.shape
                pb, pr = (8 - H % 8) % 8, (8 - W % 8) % 8
                pp = F.pad(p, (0, pr, 0, pb), mode="replicate") if (pb or pr) else p
                return m_optb(pp, defog=1.0)[:, :, :H, :W]
            return run_tiled_generic(_optb, img, align=8) if tiled else _optb(img)
        elif name == "Ours_OptA_SharedGctx":
            if tiled:
                g_sh = compute_global_gctx(m_opta, img)
                fn = lambda p: forward_v2_with_override_gctx(m_opta, p, g_sh, defog=1.0)
                return run_tiled_generic(fn, img, align=8)
            else:
                _, _, H, W = img.shape
                pb, pr = (8 - H % 8) % 8, (8 - W % 8) % 8
                pp = F.pad(img, (0, pr, 0, pb), mode="replicate") if (pb or pr) else img
                return m_opta(pp, defog=1.0)[:, :, :H, :W]
        raise ValueError(name)

    # ==================== 1. 100-VAL WHOLE vs TILE-BASED BENCHMARK ====================
    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    val_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))
    metrics = {
        name: {
            mode: {c: {"psnr": [], "ssim": [], "seam": []} for c in cats}
            for mode in ["whole", "tiled"]
        }
        for name in method_order
    }

    vis_targets = {
        "0000_day_fog.png",
        "0012_day_fog.png",
        "0040_night_mist.png",
        "0062_night_mist.png",
        "0080_battle_smoke.png",
        "0085_clear.png",
    }

    with torch.no_grad():
        for hp in val_paths:
            fn = os.path.basename(hp)
            cat = next(c for c in cats if c in fn)
            cp = os.path.join(root, "val", "clean", fn)
            hz = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

            row_whole = [(f"Input ({calc_psnr(hz, cl, 2, True):.1f}dB)", _to_pil_rgb(hz))] if fn in vis_targets else None
            row_tiled = [("Clean GT", _to_pil_rgb(cl))] if fn in vis_targets else None

            for name in method_order:
                o_w = run_method(name, hz, tiled=False)
                o_t = run_method(name, hz, tiled=True)

                pw, sw = calc_psnr(o_w, cl, 2, True), calc_ssim_y(o_w, cl, 2)
                pt, st = calc_psnr(o_t, cl, 2, True), calc_ssim_y(o_t, cl, 2)
                sm_w = measure_cross_seam(o_w, cl, 256)
                sm_t = measure_cross_seam(o_t, cl, 256)

                metrics[name]["whole"][cat]["psnr"].append(pw)
                metrics[name]["whole"][cat]["ssim"].append(sw)
                metrics[name]["whole"][cat]["seam"].append(sm_w)
                metrics[name]["tiled"][cat]["psnr"].append(pt)
                metrics[name]["tiled"][cat]["ssim"].append(st)
                metrics[name]["tiled"][cat]["seam"].append(sm_t)

                if fn in vis_targets:
                    short = {
                        "DCP": "DCP",
                        "AOD-Net": "AOD-Net",
                        "gUNet-T": "gUNet-T",
                        "DehazeFormer-T": "DehazeFormer-T",
                        "MixDehazeNet-T": "MixDehazeNet-T",
                        "Ours_OptB_NoGlobal": "Ours OptB (2.8K)",
                        "Ours_OptA_SharedGctx": "Ours OptA (8.3K)",
                    }[name]
                    row_whole.append((f"[Whole] {short} {pw:.1f}dB", _to_pil_rgb(o_w)))
                    row_tiled.append((f"[Tile] {short} {pt:.1f}dB (s={sm_t:.1f})", _to_pil_rgb(o_t)))

            if fn in vis_targets:
                stem = os.path.splitext(fn)[0]
                save_2row_comparison(row_whole, row_tiled, os.path.join(out_dir, f"sota_2row_{stem}.png"), tile_size=320)
                print(f"Saved sota_2row_{stem}.png", flush=True)

    # Real Game 512x512 ROI (Sniper Elite 5 & Tarkov) Whole vs Tile-Based
    for gname, gpath in [
        ("sniper_roi", "/home/jason/Project/SuperResolution/data/demo_clips/02_sniper_elite5_night_preview.png"),
        ("tarkov_roi", "/home/jason/Project/SuperResolution/data/demo_clips/01_tarkov_night_raid_preview.png"),
    ]:
        if not os.path.exists(gpath):
            continue
        bgr = _load_bgr(gpath)
        H, W = bgr.shape[:2]
        cy, cx = H // 2, W // 2
        roi = bgr[max(0, cy - 256):max(0, cy - 256) + 512, max(0, cx - 256):max(0, cx - 256) + 512]
        t_roi = torch.from_numpy(roi).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        row_w = [("Input 512x512 ROI", _to_pil_rgb(t_roi))]
        row_t = [("Input 4-Tile (2x2)", _to_pil_rgb(t_roi))]
        with torch.no_grad():
            for name in method_order:
                o_w = run_method(name, t_roi, tiled=False)
                o_t = run_method(name, t_roi, tiled=True)
                short = {
                    "DCP": "DCP",
                    "AOD-Net": "AOD-Net",
                    "gUNet-T": "gUNet-T",
                    "DehazeFormer-T": "DehazeFormer-T",
                    "MixDehazeNet-T": "MixDehazeNet-T",
                    "Ours_OptB_NoGlobal": "Ours OptB (2.8K)",
                    "Ours_OptA_SharedGctx": "Ours OptA (8.3K)",
                }[name]
                row_w.append((f"[Whole] {short}", _to_pil_rgb(o_w)))
                row_t.append((f"[Tile] {short}", _to_pil_rgb(o_t)))
        save_2row_comparison(row_w, row_t, os.path.join(out_dir, f"sota_2row_{gname}.png"), tile_size=320)
        print(f"Saved sota_2row_{gname}.png", flush=True)

    # ==================== 2. HARDWARE EFFICIENCY: PARAMS, MACs, ACT SRAM, CPU-1T & GPU LATENCY ====================
    x256_gpu = torch.rand(1, 3, 256, 256, device=device)
    ysub_gpu = F.pixel_unshuffle(x256_gpu, 2)

    # Measure MACs and single-layer min activation KB at 256x256 HR (=1 tile of 128x128 LR)
    hw_stats = {}

    class _WrapDefog(nn.Module):
        def __init__(self, m, sub=False):
            super().__init__()
            self.m = m
            self.sub = sub
        def forward(self, x):
            return self.m.forward_subpixel(x, defog=1.0) if self.sub else self.m(x)

    models_for_prof = [
        ("DCP", None, False),
        ("AOD-Net", m_aod, False),
        ("gUNet-T", m_gunet, False),
        ("DehazeFormer-T", m_df, False),
        ("MixDehazeNet-T", m_mix, False),
        ("Ours_OptB_NoGlobal", m_optb, True),
        ("Ours_OptA_SharedGctx", m_opta, True),
    ]

    # GPU latency
    for name, mod, is_sub in models_for_prof:
        if mod is None:
            torch.cuda.synchronize()
            for _ in range(10):
                _ = dcp_dehaze_baseline(x256_gpu)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                _ = dcp_dehaze_baseline(x256_gpu)
            torch.cuda.synchronize()
            gpu_ms = (time.perf_counter() - t0) / 50 * 1000.0
            hw_stats[name] = {
                "params": 0,
                "macs_m": 0.0,
                "min_layer_io_kb_int8": 192.0 * 4,
                "gpu_ms_256": round(gpu_ms, 3),
            }
            continue

        wrapper = _WrapDefog(mod, sub=is_sub).to(device).eval()
        inp = ysub_gpu if is_sub else x256_gpu
        macs, max_io_kb = count_conv_linear_macs_and_act_kb(wrapper, inp)
        params = sum(p.numel() for p in mod.parameters())

        torch.cuda.synchronize()
        with torch.no_grad():
            for _ in range(15):
                _ = wrapper(inp)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(80):
                _ = wrapper(inp)
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) / 80 * 1000.0
        hw_stats[name] = {
            "params": int(params),
            "macs_m": round(macs / 1e6, 2),
            "min_layer_io_kb_int8": round(max_io_kb, 1),
            "gpu_ms_256": round(gpu_ms, 3),
        }

    # CPU-1T latency at 256x256 (1 tile)
    torch.set_num_threads(1)
    x256_cpu = torch.rand(1, 3, 256, 256)
    ysub_cpu = F.pixel_unshuffle(x256_cpu, 2)
    for name, mod, is_sub in models_for_prof:
        if mod is None:
            for _ in range(3):
                _ = dcp_dehaze_baseline(x256_cpu)
            t0 = time.perf_counter()
            for _ in range(10):
                _ = dcp_dehaze_baseline(x256_cpu)
            cpu_ms = (time.perf_counter() - t0) / 10 * 1000.0
        else:
            mod_c = mod.cpu().eval()
            wrapper_c = _WrapDefog(mod_c, sub=is_sub).eval()
            inp_c = ysub_cpu if is_sub else x256_cpu
            n_iter = 10 if name in ("gUNet-T", "DehazeFormer-T", "MixDehazeNet-T") else 40
            with torch.no_grad():
                for _ in range(3):
                    _ = wrapper_c(inp_c)
                t0 = time.perf_counter()
                for _ in range(n_iter):
                    _ = wrapper_c(inp_c)
            cpu_ms = (time.perf_counter() - t0) / n_iter * 1000.0
        hw_stats[name]["cpu_1t_ms_256"] = round(cpu_ms, 2)

    # Aggregate summary
    summary = {}
    for name in method_order:
        summary[name] = {"hardware": hw_stats[name]}
        for mode in ["whole", "tiled"]:
            all_p = [v for c in cats for v in metrics[name][mode][c]["psnr"]]
            all_s = [v for c in cats for v in metrics[name][mode][c]["ssim"]]
            all_sm = [v for c in cats for v in metrics[name][mode][c]["seam"]]
            summary[name][mode] = {
                "overall_psnr": round(float(np.mean(all_p)), 2),
                "overall_ssim": round(float(np.mean(all_s)), 4),
                "overall_seam_mae_255": round(float(np.mean(all_sm)), 3),
                "by_cat": {
                    c: {
                        "psnr": round(float(np.mean(metrics[name][mode][c]["psnr"])), 2),
                        "ssim": round(float(np.mean(metrics[name][mode][c]["ssim"])), 4),
                        "seam_mae_255": round(float(np.mean(metrics[name][mode][c]["seam"])), 3),
                    }
                    for c in cats
                },
            }
        summary[name]["tile_vs_whole_psnr_delta"] = round(
            summary[name]["tiled"]["overall_psnr"] - summary[name]["whole"]["overall_psnr"], 2
        )

    print("\n================ SOTA EDGE DEFOG BENCHMARK (WHOLE vs TILE-BASED) ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(out_dir, "metrics_sota_defog_benchmark.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
