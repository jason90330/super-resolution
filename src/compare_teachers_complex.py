import os
import numpy as np
from PIL import Image
import torch

from rrdbnet import load_realesrgan_x2plus
from compare_teachers import load_realesr_general_v3, infer_x4_to_x2_ssaa, to_pil_rgb, save_strip
from gen_realesrgan_targets import infer_tiled_rgb


def find_max_texture_crop(hr_rgb: torch.Tensor, crop_size: int = 240):
    arr = hr_rgb.squeeze(0).mean(dim=0).cpu().numpy()
    h, w = arr.shape
    cs = min(crop_size, h // 2, w // 2)
    gx = np.abs(np.diff(arr, axis=1, prepend=arr[:, :1]))
    gy = np.abs(np.diff(arr, axis=0, prepend=arr[:1, :]))
    grad = gx + gy
    best_sc, best_yx = -1.0, (max(0, (h - cs) // 2), max(0, (w - cs) // 2))
    step = max(16, cs // 6)
    for y in range(0, h - cs + 1, step):
        for x in range(0, w - cs + 1, step):
            sc = float(grad[y : y + cs, x : x + cs].mean())
            if sc > best_sc:
                best_sc = sc
                best_yx = (y, x)
    return best_yx[0], best_yx[1], cs


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wdir = "/home/jason/Project/SuperResolution/data/weights"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/teacher_showdown_complex"
    os.makedirs(out_dir, exist_ok=True)

    m_x2plus = load_realesrgan_x2plus(os.path.join(wdir, "RealESRGAN_x2plus.pth"), device)
    m_v3_10 = load_realesr_general_v3(os.path.join(wdir, "realesr-general-x4v3.pth"), os.path.join(wdir, "realesr-general-wdn-x4v3.pth"), 1.0, device)
    m_v3_05 = load_realesr_general_v3(os.path.join(wdir, "realesr-general-x4v3.pth"), os.path.join(wdir, "realesr-general-wdn-x4v3.pth"), 0.5, device)

    cases = [
        (
            "Set14_baboon_fur",
            "/home/jason/Project/SuperResolution/data/benchmarks/Set14/Set14_LR_x2/baboon.png",
            "/home/jason/Project/SuperResolution/data/benchmarks/Set14/Set14_HR/baboon.png",
            200,
        ),
        (
            "Set14_zebra_grass",
            "/home/jason/Project/SuperResolution/data/benchmarks/Set14/Set14_LR_x2/zebra.png",
            "/home/jason/Project/SuperResolution/data/benchmarks/Set14/Set14_HR/zebra.png",
            200,
        ),
        (
            "Urban100_092_grille",
            "/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_LR_x2/img_092.png",
            "/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/img_092.png",
            220,
        ),
        (
            "DIV2K_0810_squirrel_fur",
            "/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_LR_bicubic/X2/0810x2.png",
            "/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/0810.png",
            260,
        ),
        (
            "DIV2K_0869_foliage_brick",
            "/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_LR_bicubic/X2/0869x2.png",
            "/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/0869.png",
            260,
        ),
    ]

    for tag, lp, hp, cs in cases:
        lr = torch.from_numpy(np.array(Image.open(lp).convert("RGB"))).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        hr = torch.from_numpy(np.array(Image.open(hp).convert("RGB"))).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        _, _, lh, lw = lr.shape
        hr = hr[:, :, : lh * 2, : lw * 2]

        y_x2p = infer_tiled_rgb(m_x2plus, lr, tile=384, pad=16, scale=2)
        y_v3_10 = infer_x4_to_x2_ssaa(m_v3_10, lr, tile=384, pad=16)
        y_v3_05 = infer_x4_to_x2_ssaa(m_v3_05, lr, tile=384, pad=16)
        y_hyb = (0.5 * hr + 0.5 * y_v3_05).clamp(0.0, 1.0)

        crop_box = find_max_texture_crop(hr, crop_size=cs)
        panels = [
            ("Clean HR (Original)", to_pil_rgb(hr)),
            ("RealESRGAN_x2plus", to_pil_rgb(y_x2p)),
            ("general-v3 SSAA d=1.0", to_pil_rgb(y_v3_10)),
            ("general-v3 SSAA d=0.5", to_pil_rgb(y_v3_05)),
            ("Hybrid 0.5*HR+0.5*v3", to_pil_rgb(y_hyb)),
        ]
        save_path = os.path.join(out_dir, f"{tag}_teachers.png")
        save_strip(panels, crop_box, save_path)
        print(f"Saved {save_path}", flush=True)


if __name__ == "__main__":
    main()
