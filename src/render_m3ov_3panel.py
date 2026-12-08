import os
import time
import subprocess
import numpy as np
import cv2
import torch
import torch.nn.functional as F

from models import build_model
from post_net import PostNet


@torch.inference_mode()
def process_batch_seamless(sr_model, post_net, batch_u8: np.ndarray, device: torch.device):
    """
    GPU-batched (B, 256, 256, 3) BGR u8 -> (bic_u8, sr_u8, post_u8) each (B, 512, 512, 3) BGR u8.
    Uses full 256x256 tensor pass (equivalent to infinite halo, ZERO tile seams!) for max speed & quality.
    """
    lr = torch.from_numpy(batch_u8).permute(0, 3, 1, 2).to(device, non_blocking=True).float().div_(255.0)
    B, _, H, W = lr.shape

    bic = F.interpolate(lr, size=(H * 2, W * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    sr = sr_model(lr).clamp(0.0, 1.0)

    # Seamless PostNet v4 (balanced bidirectional Light-Up / Light-Down for mixed day+night 10m55s clip)
    y_tone = post_net.global_tone(sr, gamma=0.88, sat=1.15, contrast=1.04)
    _, g128, _ = post_net.local_head(y_tone, local_strength=0.60, lr_128=lr)
    g256 = F.interpolate(g128, size=(H * 2, W * 2), mode="bilinear", align_corners=False)
    post = (y_tone * g256).clamp(0.0, 1.0)

    def to_u8(t):
        return (t.permute(0, 2, 3, 1).mul_(255.0).add_(0.5).clamp_(0, 255).to(torch.uint8)).cpu().numpy()

    return to_u8(bic), to_u8(sr), to_u8(post)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ffmpeg_bin = "/home/jason/anaconda3/lib/python3.11/site-packages/static_ffmpeg/bin/linux/ffmpeg"
    in_vid = "/home/jason/Project/SuperResolution/data/demo_clips/M3Ov_eobVbo_1440p_0430_1525.webm"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/demo_videos_3panel_L8"
    os.makedirs(out_dir, exist_ok=True)
    out_mp4 = os.path.join(out_dir, "M3Ov_1440p_0430_1525_3panel_L8.mp4")

    # Center crosshair 256x256 ROI on 2560x1440 -> 512x512 per panel
    x0, y0, rw, rh = 1152, 592, 256, 256
    pw, ph = rw * 2, rh * 2
    hdr, gap = 42, 8
    out_w = pw * 3 + gap * 2  # 1552
    out_h = ph + hdr          # 554
    batch_size = 16

    sr = build_model("exp0_baseline").to(device)
    sr.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/L8_deblur_denoise_sharp/best_deployed.pt", map_location=device, weights_only=True)
    )
    sr.eval()

    post = PostNet(gain_min=0.75, gain_max=2.20, use_v3_smooth=True, fast_128_input=True, tone_first=True, use_relu=True).to(device)
    post.local_head.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/postnet_v4_dark_hump_fast128_relu/best_postnet_head.pt", map_location=device, weights_only=True)
    )
    post.eval()

    # Static 3-panel canvas header
    base_canvas = np.full((out_h, out_w, 3), (20, 20, 24), dtype=np.uint8)
    titles = [
        ("1. Bicubic 2x", (210, 210, 210)),
        ("2. L8 Deblur+Denoise 2x SR", (255, 220, 80)),
        ("3. L8 Deblur+Denoise 2x SR + PostNet v4", (80, 255, 160)),
    ]
    for k, (title, col) in enumerate(titles):
        cv2.putText(base_canvas, title, (k * (pw + gap) + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.70, col, 2, cv2.LINE_AA)

    # Fast ffmpeg reader that crops ONLY the 256x256 ROI in C before piping to Python!
    dec_cmd = [
        ffmpeg_bin, "-loglevel", "error",
        "-i", in_vid,
        "-vf", f"crop={rw}:{rh}:{x0}:{y0}",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-",
    ]
    enc_cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24", "-r", "60",
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        out_mp4,
    ]
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=rw * rh * 3 * 32)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=out_w * out_h * 3 * 8)

    frame_bytes = rw * rh * 3
    t0 = time.time()
    total_frames = 0
    snap_frames = {3600: "01m00s_day", 18000: "05m00s_dark", 32400: "09m00s_hall"}
    buf = []

    def flush_batch(frames_list):
        nonlocal total_frames
        arr = np.stack(frames_list, axis=0)
        b_bic, b_sr, b_post = process_batch_seamless(sr, post, arr, device)
        for i in range(len(frames_list)):
            canvas = base_canvas.copy()
            canvas[hdr : hdr + ph, 0:pw] = b_bic[i]
            canvas[hdr : hdr + ph, pw + gap : pw * 2 + gap] = b_sr[i]
            canvas[hdr : hdr + ph, (pw + gap) * 2 : out_w] = b_post[i]
            if total_frames in snap_frames:
                sp = os.path.join(out_dir, f"M3Ov_3panel_L8_snap_{snap_frames[total_frames]}.png")
                cv2.imwrite(sp, canvas)
            enc.stdin.write(canvas.tobytes())
            total_frames += 1

    while True:
        raw = dec.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        buf.append(np.frombuffer(raw, dtype=np.uint8).reshape(rh, rw, 3))
        if len(buf) == batch_size:
            flush_batch(buf)
            buf.clear()
            if total_frames % 6000 == 0:
                dt = time.time() - t0
                print(f"  [M3Ov 3-PANEL] {total_frames:5d} frames | {total_frames/max(dt,1e-6):.1f} fps | elapsed={dt:.1f}s", flush=True)

    if buf:
        flush_batch(buf)
        buf.clear()

    dec.stdout.close()
    dec.wait()
    enc.stdin.close()
    enc.wait()
    dt = time.time() - t0
    sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"[DONE] {out_mp4} ({sz_mb:.1f} MB) | {total_frames} frames @ 60fps in {dt:.1f}s ({total_frames/max(dt,1e-6):.1f} fps)", flush=True)


if __name__ == "__main__":
    main()
