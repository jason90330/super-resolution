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
def run_sr_and_post(
    sr_model,
    post_net,
    roi_bgr_u8: np.ndarray,
    device: torch.device,
    gamma: float,
    sat: float,
    contrast: float,
    local_strength: float,
    tile: int = 128,
    halo: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lr_t = torch.from_numpy(roi_bgr_u8).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
    _, _, lh, lw = lr_t.shape

    bic_t = F.interpolate(lr_t, size=(lh * 2, lw * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    sr_t = infer_tiled(sr_model, lr_t, tile=tile, overlap=halo, scale=2).clamp(0.0, 1.0)

    post_t = torch.zeros_like(sr_t)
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
            post_t[:, :, y0 * 2 : y1 * 2, x0 * 2 : x1 * 2] = o_p[:, :, cy0:cy1, cx0:cx1]

    def to_u8(t):
        return (t.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)

    return to_u8(bic_t), to_u8(sr_t), to_u8(post_t)


def render_3panel_video(
    in_mp4: str,
    out_mp4: str,
    roi_xywh: tuple[int, int, int, int],
    layout: str,  # 'horizontal' | 'vertical'
    sr_model,
    post_net,
    device: torch.device,
    gamma: float,
    sat: float,
    contrast: float,
    local_strength: float,
    ffmpeg_bin: str,
    sr_label: str = "L7 AA-Spec",
):
    cap = cv2.VideoCapture(in_mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    x0, y0, rw, rh = roi_xywh
    pw, ph = rw * 2, rh * 2
    hdr, gap = 42, 8

    if layout == "horizontal":
        out_w = pw * 3 + gap * 2
        out_h = ph + hdr
    else:
        out_w = pw
        out_h = (ph + hdr) * 3 + gap * 2
    # Ensure even dimensions for yuv420p
    out_w += out_w % 2
    out_h += out_h % 2

    titles = [
        "1. Bicubic 2x",
        f"2. {sr_label} 2x SR",
        f"3. {sr_label} 2x SR + PostNet v4",
    ]
    colors = [
        (200, 200, 200),
        (255, 220, 80),
        (80, 255, 160),
    ]

    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24", "-r", f"{fps:.3f}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # Pre-build static canvas background + headers once
    base_canvas = np.full((out_h, out_w, 3), (20, 20, 24), dtype=np.uint8)
    for k, (title, col) in enumerate(zip(titles, colors)):
        if layout == "horizontal":
            tx, ty = k * (pw + gap) + 12, 28
        else:
            tx, ty = 12, k * (ph + hdr + gap) + 28
        cv2.putText(base_canvas, title, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2, cv2.LINE_AA)

    t0 = time.time()
    idx = 0
    snap_saved = False
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        roi = frame[y0 : y0 + rh, x0 : x0 + rw]
        im_bic, im_sr, im_post = run_sr_and_post(
            sr_model, post_net, roi, device,
            gamma=gamma, sat=sat, contrast=contrast, local_strength=local_strength,
        )

        canvas = base_canvas.copy()
        for k, im in enumerate([im_bic, im_sr, im_post]):
            if layout == "horizontal":
                px, py = k * (pw + gap), hdr
            else:
                px, py = 0, k * (ph + hdr + gap) + hdr
            canvas[py : py + ph, px : px + pw] = im

        if not snap_saved and idx == 240:
            cv2.imwrite(out_mp4.replace(".mp4", "_snap.png"), canvas)
            snap_saved = True

        proc.stdin.write(canvas.tobytes())
        idx += 1

    cap.release()
    proc.stdin.close()
    proc.wait()
    dt = time.time() - t0
    print(f"[3-PANEL] {os.path.basename(out_mp4)} ({out_w}x{out_h}) | {idx} frames | {dt:.1f}s ({idx/max(dt,1e-6):.1f} fps)", flush=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ffmpeg_bin = "/home/jason/anaconda3/lib/python3.11/site-packages/static_ffmpeg/bin/linux/ffmpeg"
    in_dir = "/home/jason/Project/SuperResolution/data/demo_clips"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/demo_videos_3panel"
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
        ("01_tarkov_night_raid.mp4", "3panel_01_tarkov_night.mp4", (760, 380, 256, 256), "horizontal", 0.84, 1.18, 1.04, 0.65),
        ("02_sniper_elite5_night.mp4", "3panel_02_sniper_elite5.mp4", (832, 340, 256, 256), "horizontal", 0.86, 1.18, 1.04, 0.58),
        ("03_lol_minimap.mp4", "3panel_03_lol_minimap.mp4", (1652, 812, 256, 256), "horizontal", 0.92, 1.18, 1.05, 0.35),
        ("05_acc_night_mirror.mp4", "3panel_04_acc_night_mirror.mp4", (1480, 0, 384, 128), "vertical", 0.86, 1.15, 1.04, 0.55),
    ]

    for inf, outf, roi, layout, g, s, c, loc in jobs:
        render_3panel_video(
            os.path.join(in_dir, inf),
            os.path.join(out_dir, outf),
            roi, layout, sr, post, device, g, s, c, loc, ffmpeg_bin,
        )
    print("\n[ALL 4 3-PANEL COMPARISON VIDEOS RENDERED!]", flush=True)


if __name__ == "__main__":
    main()
