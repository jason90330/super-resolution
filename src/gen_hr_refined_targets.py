import os
import glob
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from compare_teachers import load_realesr_general_v3


@torch.no_grad()
def infer_hr_refined_1x(model, img_rgb: torch.Tensor, tile: int = 512, pad: int = 16) -> torch.Tensor:
    """
    Runs 4x SRVGGNetCompact (realesr-general-x4v3 d=0.5) on Clean HR in tiles,
    and immediately Area-SSAA 4x-downscales each tile back to 1x HR size to save VRAM
    and avoid holding a giant 8K tensor in GPU memory.
    """
    b, c, h, w = img_rgb.shape
    out = torch.zeros((b, c, h, w), dtype=torch.float32, device=img_rgb.device)
    scale = 4
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1 = min(y0 + tile, h)
            x1 = min(x0 + tile, w)
            iy0, ix0 = max(0, y0 - pad), max(0, x0 - pad)
            iy1, ix1 = min(h, y1 + pad), min(w, x1 + pad)

            patch = img_rgb[:, :, iy0:iy1, ix0:ix1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sr4x = model(patch).float().clamp(0.0, 1.0)

            cy0, cx0 = (y0 - iy0) * scale, (x0 - ix0) * scale
            cy1, cx1 = cy0 + (y1 - y0) * scale, cx0 + (x1 - x0) * scale
            crop4x = sr4x[:, :, cy0:cy1, cx0:cx1]
            # 4x4 optical box-filter (Area-SSAA) back to 1x HR resolution -> zero ringing!
            crop1x = F.interpolate(crop4x, size=(y1 - y0, x1 - x0), mode="area")
            out[:, :, y0:y1, x0:x1] = crop1x
    return out


def _save_png(arr_rgb_u8: np.ndarray, out_path: str):
    Image.fromarray(arr_rgb_u8).save(out_path, compress_level=1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wdir = "/home/jason/Project/SuperResolution/data/weights"
    hr_dir = "/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_HR"
    out_dir = "/home/jason/Project/SuperResolution/data/DIV2K_HR_Refined"
    os.makedirs(out_dir, exist_ok=True)

    model = load_realesr_general_v3(
        os.path.join(wdir, "realesr-general-x4v3.pth"),
        os.path.join(wdir, "realesr-general-wdn-x4v3.pth"),
        0.5,
        device,
    )
    hr_paths = sorted(glob.glob(os.path.join(hr_dir, "*.png")))
    print(f"[HR-REFINED GEN] Found {len(hr_paths)} DIV2K train HR images -> {out_dir}", flush=True)

    t0 = time.time()
    done = 0
    skipped = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = []
        for i, hp in enumerate(hr_paths, 1):
            name = os.path.basename(hp)
            op = os.path.join(out_dir, name)
            if os.path.exists(op):
                skipped += 1
                continue
            arr = np.array(Image.open(hp).convert("RGB"), dtype=np.uint8)
            inp = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            ref = infer_hr_refined_1x(model, inp, tile=512, pad=16)
            out_u8 = (ref.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            futures.append(pool.submit(_save_png, out_u8, op))
            done += 1
            if done % 50 == 0 or i == len(hr_paths):
                # Drain completed futures to cap RAM
                for f in futures:
                    f.result()
                futures.clear()
                dt = time.time() - t0
                rate = done / max(dt, 1e-6)
                rem = (len(hr_paths) - i) / max(rate, 1e-6)
                print(f"  [{i}/{len(hr_paths)}] done={done} skip={skipped} | {rate:.2f} img/s | elapsed={dt:.1f}s | ETA={rem:.0f}s", flush=True)
        for f in futures:
            f.result()

    print(f"[HR-REFINED GEN] Completed {done} images (skipped {skipped}) in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
