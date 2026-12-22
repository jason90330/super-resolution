import os
import glob
import json
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import pyiqa

from metrics import calc_psnr, calc_ssim_y
from train_postnet_defog import _load_bgr, _to_pil_rgb, save_row_strip
from train_unicolor_ms_v2 import UniColorMSV2
from train_unicolor_noglobal_lite import UniColorNoGlobal
from train_unicolor_noglobal_v2 import UniColorNoGlobalV2
from eval_gctx_ablation import compute_global_gctx, forward_v2_with_override_gctx, measure_cross_seam
from eval_sota_defog_benchmark import run_tiled_generic
from eval_real_dashcam_fog import dark_channel_mean, measure_self_seam


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/optb_v2_antihalo"
    os.makedirs(out_dir, exist_ok=True)

    m_b1 = UniColorNoGlobal(8, 12, 5).to(device).eval()
    m_b1.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/unicolor_noglobal_lite/best_unicolor_noglobal_lite.pt", map_location=device, weights_only=True))

    m_b2 = UniColorNoGlobalV2(8, 12, gf_k=11, gf_eps=1e-3, color_bound=0.05).to(device).eval()
    m_b2.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/unicolor_noglobal_v2/best_unicolor_noglobal_v2.pt", map_location=device, weights_only=True))

    m_a = UniColorMSV2(8, 24).to(device).eval()
    m_a.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/unicolor_ms_v2/best_unicolor_ms_v2.pt", map_location=device, weights_only=True))

    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    val_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))
    modes = ["optb_v1", "optb_v2", "opta_shared"]
    stats = {m: {c: {"psnr": [], "ssim": [], "seam": []} for c in cats} for m in modes}

    with torch.no_grad():
        for hp in val_paths:
            fn = os.path.basename(hp)
            cat = next(c for c in cats if c in fn)
            cp = os.path.join(root, "val", "clean", fn)
            hz = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

            g_sh = compute_global_gctx(m_a, hz)
            outs = {
                "optb_v1": run_tiled_generic(lambda p: m_b1(p, defog=1.0), hz, align=8),
                "optb_v2": run_tiled_generic(lambda p: m_b2(p, defog=1.0), hz, align=8),
                "opta_shared": run_tiled_generic(lambda p: forward_v2_with_override_gctx(m_a, p, g_sh, defog=1.0), hz, align=8),
            }
            for m, o in outs.items():
                stats[m][cat]["psnr"].append(calc_psnr(o, cl, 2, True))
                stats[m][cat]["ssim"].append(calc_ssim_y(o, cl, 2))
                stats[m][cat]["seam"].append(measure_cross_seam(o, cl, 256))

            if fn in ["0000_day_fog.png", "0005_day_fog.png", "0012_day_fog.png", "0040_night_mist.png", "0062_night_mist.png", "0085_clear.png"]:
                stem = os.path.splitext(fn)[0]
                save_row_strip(
                    [
                        (f"1. Input ({calc_psnr(hz, cl, 2, True):.1f}dB)", _to_pil_rgb(hz)),
                        (f"2. OptB v1 ({calc_psnr(outs['optb_v1'], cl, 2, True):.1f}dB)", _to_pil_rgb(outs["optb_v1"])),
                        (f"3. OptB v2 AntiHalo ({calc_psnr(outs['optb_v2'], cl, 2, True):.1f}dB)", _to_pil_rgb(outs["optb_v2"])),
                        (f"4. OptA Shared ({calc_psnr(outs['opta_shared'], cl, 2, True):.1f}dB)", _to_pil_rgb(outs["opta_shared"])),
                        ("5. Clean GT", _to_pil_rgb(cl)),
                    ],
                    os.path.join(out_dir, f"cmp_antihalo_{stem}.png"),
                )
                print(f"Saved cmp_antihalo_{stem}.png", flush=True)

    # Real-world dashcam & Foggy Driving color-cast + halo check
    cap = cv2.VideoCapture("/home/jason/Project/SuperResolution/data/demo_clips/07_dashcam_morning_fog.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int((cap.get(cv2.CAP_PROP_FPS) or 30) * 10))
    _, fr = cap.read()
    cap.release()

    real_cases = [
        ("dashcam_f00", cv2.resize(fr, (1024, 512), interpolation=cv2.INTER_AREA)),
        ("foggy_driving_08", cv2.resize(_load_bgr("/home/jason/Project/SuperResolution/data/Foggy_Driving/Foggy_Driving/leftImg8bit/test/public/public_20161213_081958_leftImg8bit.png"), (768, 512), interpolation=cv2.INTER_AREA)),
        ("foggy_driving_30", cv2.resize(_load_bgr("/home/jason/Project/SuperResolution/data/Foggy_Driving/Foggy_Driving/leftImg8bit/test_extra/web/web_2269771660_d43b11e65e_leftImg8bit.png"), (768, 512), interpolation=cv2.INTER_AREA)),
    ]
    real_sky_cast = {}
    with torch.no_grad():
        for name, bgr in real_cases:
            t = torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            g_sh = compute_global_gctx(m_a, t)
            o_b1 = run_tiled_generic(lambda p: m_b1(p, defog=1.0), t, align=8)
            o_b2 = run_tiled_generic(lambda p: m_b2(p, defog=1.0), t, align=8)
            o_b2_65 = run_tiled_generic(lambda p: m_b2(p, defog=0.65), t, align=8)
            o_a = run_tiled_generic(lambda p: forward_v2_with_override_gctx(m_a, p, g_sh, defog=1.0), t, align=8)

            H4 = int(t.shape[2] * 0.4)
            def sky_stats(x):
                m = x[:, :, :H4].mean(dim=(0, 2, 3)).tolist()
                return {"BGR": [round(v, 3) for v in m], "B-G": round(m[0] - m[1], 3), "R-G": round(m[2] - m[1], 3)}

            real_sky_cast[name] = {
                "input": sky_stats(t),
                "optb_v1": sky_stats(o_b1),
                "optb_v2": sky_stats(o_b2),
                "opta": sky_stats(o_a),
            }
            save_row_strip(
                [
                    ("1. Real Fog Input", _to_pil_rgb(t)),
                    ("2. OptB v1 (100%)", _to_pil_rgb(o_b1)),
                    ("3. OptB v2 AntiHalo (100%)", _to_pil_rgb(o_b2)),
                    ("4. OptB v2 (65% Knob)", _to_pil_rgb(o_b2_65)),
                    ("5. OptA Shared (100%)", _to_pil_rgb(o_a)),
                ],
                os.path.join(out_dir, f"cmp_real_{name}.png"),
            )
            print(f"Saved cmp_real_{name}.png", flush=True)

    # Foggy Driving 50-img CLIPIQA + dark_mean + seam_excess
    clipiqa = pyiqa.create_metric("clipiqa", device=device)
    fd_paths = sorted(glob.glob("/home/jason/Project/SuperResolution/data/Foggy_Driving/Foggy_Driving/leftImg8bit/**/*.png", recursive=True))[::2][:50]
    fd_b2 = {"clipiqa": [], "dark_mean": [], "seam_excess": []}
    with torch.no_grad():
        for p in fd_paths:
            bgr = cv2.resize(_load_bgr(p), (768, 512), interpolation=cv2.INTER_AREA)
            t = torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            o_b2 = run_tiled_generic(lambda x: m_b2(x, defog=1.0), t, align=8)
            fd_b2["clipiqa"].append(float(clipiqa(o_b2[:, [2, 1, 0]]).item()))
            fd_b2["dark_mean"].append(dark_channel_mean(o_b2))
            fd_b2["seam_excess"].append(measure_self_seam(o_b2, 256))

    # CPU-1T latency check
    torch.set_num_threads(1)
    m_b1_c, m_b2_c = m_b1.cpu().eval(), m_b2.cpu().eval()
    ysub = torch.rand(1, 12, 128, 128)
    def bench(fn):
        with torch.no_grad():
            for _ in range(15):
                fn()
            t0 = time.perf_counter()
            for _ in range(60):
                fn()
            return round((time.perf_counter() - t0) / 60 * 1000.0, 2)

    lat_b1 = bench(lambda: m_b1_c.forward_subpixel(ysub, defog=1.0))
    lat_b2 = bench(lambda: m_b2_c.forward_subpixel(ysub, defog=1.0))

    summary = {
        "params": {"optb_v1": 2873, "optb_v2": sum(p.numel() for p in m_b2_c.parameters())},
        "cpu_1t_defog_ms": {"optb_v1": lat_b1, "optb_v2": lat_b2},
        "defog_synth_4tile": {
            m: {
                "overall_psnr": round(float(np.mean([v for c in cats for v in stats[m][c]["psnr"]])), 2),
                "overall_ssim": round(float(np.mean([v for c in cats for v in stats[m][c]["ssim"]])), 4),
                "overall_seam_mae": round(float(np.mean([v for c in cats for v in stats[m][c]["seam"]])), 3),
                "by_cat": {c: {"psnr": round(float(np.mean(stats[m][c]["psnr"])), 2), "ssim": round(float(np.mean(stats[m][c]["ssim"])), 4)} for c in cats},
            }
            for m in modes
        },
        "foggy_driving_50_optb_v2_tiled": {k: round(float(np.mean(v)), 4) for k, v in fd_b2.items()},
        "real_sky_cast": real_sky_cast,
    }
    print("\n=== OPTION B v1 vs OPTION B v2 (Anti-Halo + Neutral-Color) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(out_dir, "metrics_optb_v2_antihalo.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
