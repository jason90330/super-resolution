import os
import time
import subprocess
import numpy as np
import cv2
import torch
import torch.nn.functional as F

from models import build_model
from post_net import PostNet
from metrics import infer_tiled


@torch.no_grad()
def run_sr_post_seamless(
    sr_model,
    post_net,
    roi_bgr_u8: np.ndarray,
    device: torch.device,
    gamma: float = 0.86,
    sat: float = 1.18,
    contrast: float = 1.04,
    local_strength: float = 0.60,
    tile: int = 128,
    halo: int = 8,
) -> np.ndarray:
    """
    Seamless 2x SR + PostNet v4 inference with 8px halo overlap + bilinear gain upsample.
    Zero tile seams!
    """
    lr_t = torch.from_numpy(roi_bgr_u8).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
    _, _, lh, lw = lr_t.shape
    sr_t = infer_tiled(sr_model, lr_t, tile=tile, overlap=halo, scale=2).clamp(0.0, 1.0)

    out = torch.zeros_like(sr_t)
    for y0 in range(0, lh, tile):
        for x0 in range(0, lw, tile):
            y1, x1 = min(y0 + tile, lh), min(x0 + tile, lw)
            iy0, ix0 = max(0, y0 - halo), max(0, x0 - halo)
            iy1, ix1 = min(lh, y1 + halo), min(lw, x1 + halo)
            lr_p = lr_t[:, :, iy0:iy1, ix0:ix1]
            sr_p = sr_t[:, :, iy0 * 2 : iy1 * 2, ix0 * 2 : ix1 * 2]
            y_tone = post_net.global_tone(sr_p, gamma=gamma, sat=sat, contrast=contrast)
            _, g128, _ = post_net.local_head(y_tone, local_strength=local_strength, lr_128=lr_p)
            g256 = F.interpolate(g128, size=y_tone.shape[2:], mode="bilinear", align_corners=False)
            o_p = (y_tone * g256).clamp(0.0, 1.0)
            cy0, cx0 = (y0 - iy0) * 2, (x0 - ix0) * 2
            cy1, cx1 = cy0 + (y1 - y0) * 2, cx0 + (x1 - x0) * 2
            out[:, :, y0 * 2 : y1 * 2, x0 * 2 : x1 * 2] = o_p[:, :, cy0:cy1, cx0:cx1]

    out_u8 = (out.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return out_u8


def render_pip_demo(
    in_mp4: str,
    out_mp4: str,
    roi_xywh: tuple[int, int, int, int],
    pip_xy: tuple[int, int],
    label: str,
    sr_model,
    post_net,
    device: torch.device,
    gamma: float,
    sat: float,
    contrast: float,
    local_strength: float,
    ffmpeg_bin: str,
):
    cap = cv2.VideoCapture(in_mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    x0, y0, rw, rh = roi_xywh
    px, py = pip_xy
    pw, ph = rw * 2, rh * 2

    # Pipe raw BGR frames directly into libx264 MP4 (universally playable in Chrome/VLC/PowerPoint!)
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", f"{fps:.3f}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    t0 = time.time()
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        roi = frame[y0 : y0 + rh, x0 : x0 + rw]
        enh = run_sr_post_seamless(
            sr_model, post_net, roi, device,
            gamma=gamma, sat=sat, contrast=contrast, local_strength=local_strength,
        )

        # Draw cyan ROI targeting box on source frame
        cv2.rectangle(frame, (x0, y0), (x0 + rw, y0 + rh), (255, 235, 0), 2)
        cv2.putText(frame, f"ROI {rw}x{rh}", (x0 + 4, max(18, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 235, 0), 2, cv2.LINE_AA)

        # Draw floating PiP OSD header + enhanced 2x window
        hdr_h = 28
        cv2.rectangle(frame, (px - 3, py - hdr_h - 3), (px + pw + 3, py + ph + 3), (24, 20, 15), -1)
        cv2.rectangle(frame, (px - 3, py - hdr_h - 3), (px + pw + 3, py + ph + 3), (255, 235, 0), 2)
        cv2.putText(frame, label, (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 235, 0), 2, cv2.LINE_AA)
        frame[py : py + ph, px : px + pw] = enh

        proc.stdin.write(frame.tobytes())
        idx += 1

    cap.release()
    proc.stdin.close()
    proc.wait()
    dt = time.time() - t0
    print(f"[DEMO VIDEO] {os.path.basename(out_mp4)} | {idx} frames @ {fps:.1f}fps | rendered in {dt:.1f}s ({idx/max(dt,1e-6):.1f} fps)", flush=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ffmpeg_bin = "/home/jason/anaconda3/lib/python3.11/site-packages/static_ffmpeg/bin/linux/ffmpeg"
    in_dir = "/home/jason/Project/SuperResolution/data/demo_clips"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/demo_videos"
    os.makedirs(out_dir, exist_ok=True)

    sr = build_model("exp0_baseline").to(device)
    sr.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/L7_aa_specialist/best_deployed.pt", map_location=device, weights_only=True))
    sr.eval()

    post = PostNet(gain_min=0.75, gain_max=2.20, use_v3_smooth=True, fast_128_input=True, tone_first=True, use_relu=True).to(device)
    post.local_head.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/postnet_v4_dark_hump_fast128_relu/best_postnet_head.pt", map_location=device, weights_only=True)
    )
    post.eval()

    jobs = [
        # (input, output, roi_xywh, pip_xy, label, gamma, sat, contrast, local)
        (
            "01_tarkov_night_raid.mp4",
            "demo01_tarkov_night_sniper_pip.mp4",
            (760, 380, 256, 256),
            (1372, 48),
            "AI NIGHT-VISION ZOOM 2x (L7 AA + PostNet v4)",
            0.84, 1.18, 1.04, 0.65,
        ),
        (
            "02_sniper_elite5_night.mp4",
            "demo02_sniper_elite5_night_pip.mp4",
            (832, 340, 256, 256),
            (1372, 48),
            "AI NIGHT-VISION SNIPER 2x (L7 AA + PostNet v4)",
            0.86, 1.18, 1.04, 0.58,
        ),
        (
            "03_lol_minimap.mp4",
            "demo03_lol_minimap_2x_pip.mp4",
            (1652, 812, 256, 256),
            (1372, 48),
            "AI MINIMAP MAGNIFIER 2x (L7 AA + PostNet v4)",
            0.92, 1.18, 1.05, 0.35,
        ),
        (
            "05_acc_night_mirror.mp4",
            "demo04_acc_night_mirror_2x_pip.mp4",
            (1480, 0, 384, 128),
            (576, 48),
            "AI NIGHT REAR-VIEW MIRROR 2x (L7 AA + PostNet v4)",
            0.86, 1.15, 1.04, 0.55,
        ),
    ]

    for inf, outf, roi, pip, lbl, g, s, c, loc in jobs:
        render_pip_demo(
            os.path.join(in_dir, inf),
            os.path.join(out_dir, outf),
            roi, pip, lbl, sr, post, device, g, s, c, loc, ffmpeg_bin,
        )
    print("\n[ALL 4 DEMO MP4 VIDEOS RENDERED!]", flush=True)


if __name__ == "__main__":
    main()
