import os
import glob
import json
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import pyiqa

from train_postnet_defog import dcp_dehaze_baseline, _load_bgr, _to_pil_rgb
from train_unicolor_ms_v2 import UniColorMSV2
from train_unicolor_noglobal_lite import UniColorNoGlobal
from eval_gctx_ablation import compute_global_gctx, forward_v2_with_override_gctx, measure_cross_seam
from eval_sota_defog_benchmark import run_tiled_generic, save_2row_comparison
from sota_defog.aodnet import AODNet
from sota_defog.gunet import gunet_t
from sota_defog.dehazeformer import dehazeformer_t
from sota_defog.MixDehazeNet import MixDehazeNet_t


def dark_channel_mean(img_01: torch.Tensor) -> float:
    """Mean 15x15 dark channel (classic physical fog density proxy: lower = less haze veil)."""
    min_c = img_01.min(dim=1, keepdim=True)[0]
    dark = -F.max_pool2d(-F.pad(min_c, (7, 7, 7, 7), mode="replicate"), kernel_size=15, stride=1)
    return float(dark.mean().item())


def measure_self_seam(img_hr: torch.Tensor, tile_hr: int = 256) -> float:
    """Measure boundary jump vs interior neighbor gradient (excess seam artifact in /255, no GT needed)."""
    _, _, H, W = img_hr.shape
    excess = []
    for y in range(tile_hr, H, tile_hr):
        j_b = (img_hr[:, :, y, :] - img_hr[:, :, y - 1, :]).abs().mean().item()
        j_in = 0.5 * (
            (img_hr[:, :, y + 1, :] - img_hr[:, :, y, :]).abs().mean().item()
            + (img_hr[:, :, y - 1, :] - img_hr[:, :, y - 2, :]).abs().mean().item()
        )
        excess.append(max(0.0, j_b - j_in) * 255.0)
    for x in range(tile_hr, W, tile_hr):
        j_b = (img_hr[:, :, :, x] - img_hr[:, :, :, x - 1]).abs().mean().item()
        j_in = 0.5 * (
            (img_hr[:, :, :, x + 1] - img_hr[:, :, :, x]).abs().mean().item()
            + (img_hr[:, :, :, x - 1] - img_hr[:, :, :, x - 2]).abs().mean().item()
        )
        excess.append(max(0.0, j_b - j_in) * 255.0)
    return float(np.mean(excess)) if excess else 0.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = "/home/jason/Project/SuperResolution/comparisons/real_dashcam_fog"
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

    clipiqa = pyiqa.create_metric("clipiqa", device=device)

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
    short_names = {
        "DCP": "DCP",
        "AOD-Net": "AOD-Net",
        "gUNet-T": "gUNet-T",
        "DehazeFormer-T": "DehazeFormer-T",
        "MixDehazeNet-T": "MixDehazeNet-T",
        "Ours_OptB_NoGlobal": "Ours OptB (2.8K)",
        "Ours_OptA_SharedGctx": "Ours OptA (8.3K)",
    }

    def run_method(name, img, tiled: bool, g_override=None):
        if name == "DCP":
            fn = lambda p: dcp_dehaze_baseline(p)
            return run_tiled_generic(fn, img, align=16) if tiled else fn(img)
        elif name == "AOD-Net":
            fn = lambda p: m_aod(p)
            return run_tiled_generic(fn, img, align=16) if tiled else fn(img)
        elif name == "gUNet-T":
            fn = wrap_neg1(m_gunet, align=32)
            return run_tiled_generic(fn, img, align=32) if tiled else fn(img)
        elif name == "DehazeFormer-T":
            fn = wrap_neg1(m_df, align=32)
            return run_tiled_generic(fn, img, align=32) if tiled else fn(img)
        elif name == "MixDehazeNet-T":
            fn = wrap_neg1(m_mix, align=32)
            return run_tiled_generic(fn, img, align=32) if tiled else fn(img)
        elif name == "Ours_OptB_NoGlobal":
            fn = lambda p: m_optb(p, defog=1.0)
            return run_tiled_generic(fn, img, align=8) if tiled else fn(img)
        elif name == "Ours_OptA_SharedGctx":
            if tiled:
                g_sh = g_override if g_override is not None else compute_global_gctx(m_opta, img)
                fn = lambda p: forward_v2_with_override_gctx(m_opta, p, g_sh, defog=1.0)
                return run_tiled_generic(fn, img, align=8)
            else:
                return m_opta(img, defog=1.0)
        raise ValueError(name)

    def bgr_to_rgb_01(t):
        return t[:, [2, 1, 0], :, :]

    # ==================== 1. ETH ZURICH FOGGY DRIVING (101 REAL FOG ROAD IMAGES) ====================
    fd_paths = sorted(glob.glob("/home/jason/Project/SuperResolution/data/Foggy_Driving/Foggy_Driving/leftImg8bit/**/*.png", recursive=True))
    print(f"[FOGGY DRIVING] Found {len(fd_paths)} real-world foggy road images", flush=True)

    # Evaluate on 50 evenly-spaced images (covers pedestrian, public, web heavy fog!) at 768x512 (= exact 3x2 = 6 tiles!)
    eval_paths = fd_paths[::2][:50]
    res_fd = {
        "Input": {"clipiqa": [], "dark_mean": []},
    }
    for name in method_order:
        res_fd[name] = {
            "whole": {"clipiqa": [], "dark_mean": [], "seam_excess": []},
            "tiled": {"clipiqa": [], "dark_mean": [], "seam_excess": [], "tile_vs_whole_mae": []},
        }

    # Pick 5 visually diverse scenes (including heavy web fog & Zurich road fog)
    vis_indices = {0, 8, 18, 30, 42}

    with torch.no_grad():
        for idx, p in enumerate(eval_paths):
            bgr = _load_bgr(p)
            bgr = cv2.resize(bgr, (768, 512), interpolation=cv2.INTER_AREA)
            t = torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

            in_clip = float(clipiqa(bgr_to_rgb_01(t)).item())
            in_dark = dark_channel_mean(t)
            res_fd["Input"]["clipiqa"].append(in_clip)
            res_fd["Input"]["dark_mean"].append(in_dark)

            row_w = [(f"Input (CLIP={in_clip:.3f})", _to_pil_rgb(t))] if idx in vis_indices else None
            row_t = [(f"6-Tile (3x2) Input", _to_pil_rgb(t))] if idx in vis_indices else None

            for name in method_order:
                o_w = run_method(name, t, tiled=False)
                o_t = run_method(name, t, tiled=True)

                cw = float(clipiqa(bgr_to_rgb_01(o_w)).item())
                ct = float(clipiqa(bgr_to_rgb_01(o_t)).item())
                dw = dark_channel_mean(o_w)
                dt = dark_channel_mean(o_t)
                sw = measure_self_seam(o_w, 256)
                st = measure_self_seam(o_t, 256)
                diff_wt = float((o_t - o_w).abs().mean().item() * 255.0)

                res_fd[name]["whole"]["clipiqa"].append(cw)
                res_fd[name]["whole"]["dark_mean"].append(dw)
                res_fd[name]["whole"]["seam_excess"].append(sw)
                res_fd[name]["tiled"]["clipiqa"].append(ct)
                res_fd[name]["tiled"]["dark_mean"].append(dt)
                res_fd[name]["tiled"]["seam_excess"].append(st)
                res_fd[name]["tiled"]["tile_vs_whole_mae"].append(diff_wt)

                if idx in vis_indices:
                    sn = short_names[name]
                    row_w.append((f"[W] {sn} ({cw:.3f})", _to_pil_rgb(o_w)))
                    row_t.append((f"[T] {sn} ({ct:.3f}, Δ={diff_wt:.1f})", _to_pil_rgb(o_t)))

            if idx in vis_indices:
                stem = os.path.splitext(os.path.basename(p))[0]
                save_2row_comparison(row_w, row_t, os.path.join(out_dir, f"foggy_driving_{idx:02d}_{stem}.png"), tile_size=300)
                print(f"Saved foggy_driving_{idx:02d}_{stem}.png", flush=True)

    summary_fd = {
        "num_images": len(eval_paths),
        "resolution": "768x512 (3x2 = 6 tiles)",
        "Input": {
            "clipiqa": round(float(np.mean(res_fd["Input"]["clipiqa"])), 4),
            "dark_mean": round(float(np.mean(res_fd["Input"]["dark_mean"])), 4),
        },
    }
    for name in method_order:
        summary_fd[name] = {
            "whole": {
                "clipiqa": round(float(np.mean(res_fd[name]["whole"]["clipiqa"])), 4),
                "dark_mean": round(float(np.mean(res_fd[name]["whole"]["dark_mean"])), 4),
                "seam_excess_255": round(float(np.mean(res_fd[name]["whole"]["seam_excess"])), 3),
            },
            "tiled": {
                "clipiqa": round(float(np.mean(res_fd[name]["tiled"]["clipiqa"])), 4),
                "dark_mean": round(float(np.mean(res_fd[name]["tiled"]["dark_mean"])), 4),
                "seam_excess_255": round(float(np.mean(res_fd[name]["tiled"]["seam_excess"])), 3),
                "tile_vs_whole_mae_255": round(float(np.mean(res_fd[name]["tiled"]["tile_vs_whole_mae"])), 2),
            },
        }

    # ==================== 2. REAL-WORLD 1080p DASHCAM VIDEO (TEMPORAL FLICKER + COMPARISON FRAMES) ====================
    vid_path = "/home/jason/Project/SuperResolution/data/demo_clips/07_dashcam_morning_fog.mp4"
    vid_summary = {}
    if os.path.exists(vid_path):
        cap = cv2.VideoCapture(vid_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        # Grab 60 frames starting at t=10s (real dense morning road fog)
        start_f = int(fps * 10)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        frames = []
        for _ in range(60):
            ok, fr = cap.read()
            if not ok:
                break
            fr_r = cv2.resize(fr, (1024, 512), interpolation=cv2.INTER_AREA)  # exact 4x2 = 8 tiles!
            frames.append(fr_r)
        cap.release()
        print(f"[DASHCAM VIDEO] Loaded {len(frames)} frames (1024x512 = 8 tiles) from {os.path.basename(vid_path)}", flush=True)

        # Render 2 representative dashcam frames across ALL 7 methods (Whole vs Tile-Based)
        for fi in [0, 30]:
            if fi >= len(frames):
                continue
            t = torch.from_numpy(frames[fi]).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            row_w = [("Dashcam Input (Whole)", _to_pil_rgb(t))]
            row_t = [("Dashcam Input (8-Tile)", _to_pil_rgb(t))]
            with torch.no_grad():
                for name in method_order:
                    o_w = run_method(name, t, tiled=False)
                    o_t = run_method(name, t, tiled=True)
                    diff_wt = float((o_t - o_w).abs().mean().item() * 255.0)
                    sn = short_names[name]
                    row_w.append((f"[W] {sn}", _to_pil_rgb(o_w)))
                    row_t.append((f"[T] {sn} (Δ={diff_wt:.1f})", _to_pil_rgb(o_t)))
            save_2row_comparison(row_w, row_t, os.path.join(out_dir, f"dashcam_video_f{fi:02d}.png"), tile_size=300)
            print(f"Saved dashcam_video_f{fi:02d}.png", flush=True)

        # Measure temporal flicker on 60 consecutive frames: Input vs Option B (Tile) vs Option A (1-Frame Pipelining Tile) vs MixDehazeNet-T (Tile)
        flicker = {"Input": [], "Ours_OptB_Tile": [], "Ours_OptA_1FramePipe_Tile": [], "MixDehazeNet_T_Tile": []}
        prev = {}
        prev_gctx = None
        mp4_out = os.path.join(out_dir, "dashcam_3panel_compare.mp4")
        writer = cv2.VideoWriter(mp4_out, cv2.VideoWriter_fourcc(*"mp4v"), min(fps, 30.0), (1536, 300))

        with torch.no_grad():
            for fi, fr in enumerate(frames):
                t = torch.from_numpy(fr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
                o_b = run_method("Ours_OptB_NoGlobal", t, tiled=True)
                # Option A realistic 1-frame pipelining: use previous frame's g_ctx!
                cur_gctx = compute_global_gctx(m_opta, t)
                used_gctx = cur_gctx if prev_gctx is None else prev_gctx
                o_a = run_method("Ours_OptA_SharedGctx", t, tiled=True, g_override=used_gctx)
                prev_gctx = cur_gctx
                o_mix = run_method("MixDehazeNet-T", t, tiled=True)

                cur_map = {
                    "Input": t,
                    "Ours_OptB_Tile": o_b,
                    "Ours_OptA_1FramePipe_Tile": o_a,
                    "MixDehazeNet_T_Tile": o_mix,
                }
                for k, v in cur_map.items():
                    if k in prev:
                        flicker[k].append(float((v - prev[k]).abs().mean().item() * 255.0))
                    prev[k] = v

                # Write 3-panel video frame (512x256 each + 44px header -> 1536x300)
                panels = []
                for lbl, ten in [("1. Original Dashcam (1080p)", t), ("2. Option B NoGlobal-Lite (8-Tile)", o_b), ("3. Option A 1-Frame Pipe (8-Tile)", o_a)]:
                    img_u8 = (ten[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                    img_r = cv2.resize(img_u8, (512, 256), interpolation=cv2.INTER_AREA)
                    hdr = np.full((44, 512, 3), 26, dtype=np.uint8)
                    cv2.putText(hdr, lbl, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 245), 2, cv2.LINE_AA)
                    panels.append(np.vstack([hdr, img_r]))
                writer.write(np.hstack(panels))
        writer.release()

        vid_summary = {
            "video": os.path.basename(vid_path),
            "frames": len(frames),
            "temporal_mean_abs_diff_255": {k: round(float(np.mean(v)), 3) for k, v in flicker.items()},
        }
        print(f"Saved {mp4_out}", flush=True)

    full_out = {"foggy_driving_50": summary_fd, "dashcam_video": vid_summary}
    print("\n================ REAL-WORLD DASHCAM & FOGGY DRIVING BENCHMARK ================", flush=True)
    print(json.dumps(full_out, indent=2), flush=True)
    with open(os.path.join(out_dir, "metrics_real_dashcam_fog.json"), "w") as f:
        json.dump(full_out, f, indent=2)


if __name__ == "__main__":
    main()
