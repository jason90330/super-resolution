import os
import glob
import time
import argparse
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from rrdbnet import load_realesrgan_x2plus


@torch.no_grad()
def infer_tiled_rgb(model, img_rgb: torch.Tensor, tile: int = 384, pad: int = 16, scale: int = 2) -> torch.Tensor:
    """
    Tiled inference for RealESRGAN_x2plus (avoids OOM on 12GB RTX 3060 and handles odd sizes).
    """
    b, c, h, w = img_rgb.shape
    out = torch.zeros((b, c, h * scale, w * scale), dtype=torch.float32, device=img_rgb.device)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1 = min(y0 + tile, h)
            x1 = min(x0 + tile, w)
            iy0 = max(0, y0 - pad)
            ix0 = max(0, x0 - pad)
            iy1 = min(h, y1 + pad)
            ix1 = min(w, x1 + pad)

            patch = img_rgb[:, :, iy0:iy1, ix0:ix1]
            # Pad to even dimensions for scale=2 PixelUnshuffle(2)
            ph = patch.shape[2] % 2
            pw = patch.shape[3] % 2
            if ph or pw:
                patch = F.pad(patch, (0, pw, 0, ph), mode="reflect")

            with torch.amp.autocast("cuda", dtype=torch.float16):
                sr = model(patch).float().clamp(0.0, 1.0)
            if ph or pw:
                sr = sr[:, :, : (iy1 - iy0) * scale, : (ix1 - ix0) * scale]

            cy0 = (y0 - iy0) * scale
            cx0 = (x0 - ix0) * scale
            cy1 = cy0 + (y1 - y0) * scale
            cx1 = cx0 + (x1 - x0) * scale
            out[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] = sr[:, :, cy0:cy1, cx0:cx1]
    return out


def process_folder(model, lr_dir: str, out_dir: str, device: torch.device, label: str):
    os.makedirs(out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(lr_dir, "*.png")))
    t0 = time.time()
    skipped = 0
    for idx, lp in enumerate(paths, 1):
        base = os.path.basename(lp)
        # Strip 'x2' so filename matches DIV2K HR stem (e.g. 0001x2.png -> 0001.png)
        out_name = base.replace("x2.png", ".png")
        out_path = os.path.join(out_dir, out_name)
        if os.path.exists(out_path):
            skipped += 1
            continue

        arr = np.array(Image.open(lp).convert("RGB"), dtype=np.uint8)
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        sr = infer_tiled_rgb(model, t, tile=384, pad=16, scale=2)
        sr_u8 = (sr.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(sr_u8).save(out_path, compress_level=1)

        if idx % 50 == 0 or idx == len(paths):
            elapsed = time.time() - t0
            print(f"[{label}] {idx:4d}/{len(paths)} done (skipped={skipped}) | {elapsed:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="/home/jason/Project/SuperResolution/data/weights/RealESRGAN_x2plus.pth")
    parser.add_argument("--div2k-dir", type=str, default="/home/jason/Project/SuperResolution/data/DIV2K")
    parser.add_argument("--out-root", type=str, default="/home/jason/Project/SuperResolution/data/DIV2K_RealESRGAN_X2")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading RealESRGAN_x2plus from {args.ckpt}...", flush=True)
    model = load_realesrgan_x2plus(args.ckpt, device)

    process_folder(
        model,
        os.path.join(args.div2k_dir, "DIV2K_valid_LR_bicubic", "X2"),
        os.path.join(args.out_root, "DIV2K_valid_RealESRGAN"),
        device,
        "VALID",
    )
    process_folder(
        model,
        os.path.join(args.div2k_dir, "DIV2K_train_LR_bicubic", "X2"),
        os.path.join(args.out_root, "DIV2K_train_RealESRGAN"),
        device,
        "TRAIN",
    )
    print("REALESRGAN_TARGETS_READY", flush=True)


if __name__ == "__main__":
    main()
