import os
import glob
import json
import time
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from models import build_model, MODEL_REGISTRY
from metrics import calc_psnr, calc_ssim_y


def find_benchmark_pairs(bench_root: str, name: str):
    """
    Robustly locates (lr_path, hr_path, stem) pairs for Set5 / Set14 / Urban100.
    """
    ds_dir = os.path.join(bench_root, name)
    hr_candidates = glob.glob(os.path.join(ds_dir, "**", "*HR*", "*.png"), recursive=True)
    lr_candidates = glob.glob(os.path.join(ds_dir, "**", "*LR*", "*.png"), recursive=True)
    if not hr_candidates or not lr_candidates:
        raise FileNotFoundError(f"Could not find HR/LR PNGs in {ds_dir}")

    def norm_stem(p):
        s = os.path.splitext(os.path.basename(p))[0]
        for suf in ["_HR", "_LR", "x2", "_x2", "_bicubic"]:
            if s.endswith(suf):
                s = s[: -len(suf)]
        return s

    lr_map = {norm_stem(p): p for p in lr_candidates}
    pairs = []
    for hp in sorted(hr_candidates):
        st = norm_stem(hp)
        if st in lr_map:
            pairs.append((lr_map[st], hp, st))
    return pairs


def load_bgr_tensor(path: str, device: torch.device) -> torch.Tensor:
    img = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)


def tensor_bgr_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    rgb = arr[:, :, ::-1]
    return Image.fromarray(rgb)


def find_high_texture_crop(hr_pil: Image.Image, crop_size: int = 160):
    """
    Finds a high-gradient (edge-rich) crop window of size (crop_size x crop_size)
    so visual SR differences are immediately obvious.
    """
    arr = np.array(hr_pil, dtype=np.float32).mean(axis=2)
    h, w = arr.shape
    cs = min(crop_size, h, w)
    gx = np.abs(np.diff(arr, axis=1, prepend=arr[:, :1]))
    gy = np.abs(np.diff(arr, axis=0, prepend=arr[:1, :]))
    grad = gx + gy

    # Integral image for fast window sum
    best_score = -1.0
    best_yx = (max(0, (h - cs) // 2), max(0, (w - cs) // 2))
    step = max(8, cs // 8)
    for y in range(0, h - cs + 1, step):
        for x in range(0, w - cs + 1, step):
            sc = float(grad[y : y + cs, x : x + cs].mean())
            if sc > best_score:
                best_score = sc
                best_yx = (y, x)
    return best_yx[0], best_yx[1], cs


def make_comparison_strip(panels: list, save_path: str, crop_box=None, panel_size: int = 256):
    """
    panels: list of (label, pil_img, psnr_val)
    Creates a 2-row comparison image:
      - Row 1: Zoomed high-texture crop (resized nearest to panel_size x panel_size)
      - Row 2: Full image thumbnail (with red box showing crop region)
    """
    header_h = 34
    pad = 8
    n = len(panels)
    gt_w, gt_h = panels[0][1].size
    if crop_box is None:
        cy, cx, cs = find_high_texture_crop(panels[0][1], crop_size=min(144, gt_h // 2, gt_w // 2))
    else:
        cy, cx, cs = crop_box

    thumb_h = int(panel_size * gt_h / gt_w)
    thumb_h = min(max(thumb_h, 128), 256)

    total_w = n * panel_size + (n + 1) * pad
    total_h = header_h + panel_size + pad + thumb_h + pad * 2
    canvas = Image.new("RGB", (total_w, total_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    for idx, (label, img, psnr) in enumerate(panels):
        x0 = pad + idx * (panel_size + pad)
        title = f"{label}" if psnr is None else f"{label} ({psnr:.2f} dB)"
        draw.text((x0 + 4, 8), title, fill=(245, 245, 245), font=font)

        # Row 1: zoomed crop (nearest to preserve exact pixels)
        crop = img.crop((cx, cy, cx + cs, cy + cs)).resize((panel_size, panel_size), Image.NEAREST)
        canvas.paste(crop, (x0, header_h))

        # Row 2: full image thumbnail with red crop box
        thumb = img.resize((panel_size, thumb_h), Image.BICUBIC)
        tdraw = ImageDraw.Draw(thumb)
        rx0 = int(cx * panel_size / gt_w)
        ry0 = int(cy * thumb_h / gt_h)
        rx1 = int((cx + cs) * panel_size / gt_w)
        ry1 = int((cy + cs) * thumb_h / gt_h)
        tdraw.rectangle([rx0, ry0, rx1, ry1], outline=(255, 60, 60), width=2)
        canvas.paste(thumb, (x0, header_h + panel_size + pad))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)


@torch.no_grad()
def evaluate_benchmarks(
    bench_root: str = "/home/jason/Project/SuperResolution/data/benchmarks",
    runs_dir: str = "/home/jason/Project/SuperResolution/runs",
    comp_dir: str = "/home/jason/Project/SuperResolution/comparisons",
    report_path: str = "/home/jason/Project/SuperResolution/BENCHMARK_RESULTS.md",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = ["Set5", "Set14", "Urban100"]

    # Discover completed experiments in canonical order
    completed_exps = []
    for exp_name in MODEL_REGISTRY.keys():
        ckpt = os.path.join(runs_dir, exp_name, "best_deployed.pt")
        if os.path.exists(ckpt):
            completed_exps.append((exp_name, ckpt))

    # Load all completed deployed models
    models = {}
    for exp_name, ckpt in completed_exps:
        m = build_model(exp_name).get_deployed_model().to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        m.eval()
        models[exp_name] = m

    # Representative visual samples per benchmark (first matching stems or fallback to first 2)
    preferred_stems = {
        "Set5": ["butterfly", "bird", "baby"],
        "Set14": ["zebra", "ppt3", "baboon"],
        "Urban100": ["img_004", "img_062", "img_092"],
    }

    summary = {"Bicubic": {}}
    for exp_name in models:
        summary[exp_name] = {}

    for ds in datasets:
        pairs = find_benchmark_pairs(bench_root, ds)
        bic_psnrs, bic_ssims = [], []
        exp_psnrs = {e: [] for e in models}
        exp_ssims = {e: [] for e in models}

        # Pick which stems to save comparison images for
        all_stems = [st for _, _, st in pairs]
        chosen = [s for s in preferred_stems.get(ds, []) if s in all_stems]
        if len(chosen) < 2:
            chosen = all_stems[:2]

        for lp, hp, stem in pairs:
            lr = load_bgr_tensor(lp, device)
            hr = load_bgr_tensor(hp, device)
            # Align HR to exact 2x LR
            _, _, lh, lw = lr.shape
            hr = hr[:, :, : lh * 2, : lw * 2]

            # Bicubic baseline
            bic = F.interpolate(lr, size=(lh * 2, lw * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            p_bic = calc_psnr(bic, hr, shave=2, y_only=True)
            s_bic = calc_ssim_y(bic, hr, shave=2)
            bic_psnrs.append(p_bic)
            bic_ssims.append(s_bic)

            panels = None
            if stem in chosen:
                panels = [("GT", tensor_bgr_to_pil(hr), None), ("Bicubic", tensor_bgr_to_pil(bic), p_bic)]

            for exp_name, m in models.items():
                pad_h = lh % 2
                pad_w = lw % 2
                lr_in = F.pad(lr, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else lr
                sr = m(lr_in)[:, :, : lh * 2, : lw * 2].clamp(0.0, 1.0)
                p = calc_psnr(sr, hr, shave=2, y_only=True)
                s = calc_ssim_y(sr, hr, shave=2)
                exp_psnrs[exp_name].append(p)
                exp_ssims[exp_name].append(s)
                if panels is not None:
                    short_name = exp_name.replace("exp", "E").replace("_fusion3x3_ls_lrelu", "_f3ls").replace("_repconv_ecb", "_rep").replace("_freq_dark_loss", "_freq").replace("_wide_c10_b6", "_c10").replace("_s2d_64_c24_b4", "_s2d24").replace("_s2d_64_c32_b4", "_s2d32").replace("_wide_c12_b5", "_c12").replace("_c10_b6_331", "_c10_331").replace("_c10_b6_313", "_c10_313").replace("_c12_b5_331", "_c12_331")
                    panels.append((short_name, tensor_bgr_to_pil(sr), p))

            if panels is not None:
                save_path = os.path.join(comp_dir, f"{ds}_{stem}_compare.png")
                make_comparison_strip(panels, save_path)

        summary["Bicubic"][ds] = (float(np.mean(bic_psnrs)), float(np.mean(bic_ssims)))
        for exp_name in models:
            summary[exp_name][ds] = (float(np.mean(exp_psnrs[exp_name])), float(np.mean(exp_ssims[exp_name])))

    # Write BENCHMARK_RESULTS.md
    lines = [
        "# Set5 / Set14 / Urban100 (×2 SR) Benchmark 評估與視覺比較報告",
        "",
        f"> 自動產出於 `{time.strftime('%Y-%m-%d %H:%M:%S')}` | 評測標準：Y-channel PSNR / SSIM (shave=2)",
        "",
        "## 1. Benchmark 量化比較表（Bicubic vs Baseline vs Ablations）",
        "",
        "| 方法 | Set5 (PSNR / SSIM) | Set14 (PSNR / SSIM) | Urban100 (PSNR / SSIM) | 較 Baseline 平均 ΔPSNR |",
        "| :--- | :---: | :---: | :---: | ---: |",
    ]

    base_avg = None
    if "exp0_baseline" in summary:
        base_avg = np.mean([summary["exp0_baseline"][ds][0] for ds in datasets])

    order = ["Bicubic"] + list(models.keys())
    for name in order:
        vals = summary[name]
        avg_p = np.mean([vals[ds][0] for ds in datasets])
        if name == "exp0_baseline":
            delta_s = "基準"
        elif base_avg is not None:
            delta_s = f"{avg_p - base_avg:+.3f} dB"
        else:
            delta_s = "—"
        row = f"| `{name}` | {vals['Set5'][0]:.3f} / {vals['Set5'][1]:.4f} | {vals['Set14'][0]:.3f} / {vals['Set14'][1]:.4f} | {vals['Urban100'][0]:.3f} / {vals['Urban100'][1]:.4f} | {delta_s} |"
        lines.append(row)

    lines += [
        "",
        "## 2. 視覺對比圖（GT / Bicubic / Baseline / Ablations 局部放大）",
        "",
    ]
    for img_path in sorted(glob.glob(os.path.join(comp_dir, "*.png"))):
        rel = os.path.relpath(img_path, os.path.dirname(report_path))
        lines.append(f"- [{os.path.basename(img_path)}]({rel})")

    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    with open(os.path.join(comp_dir, "benchmark_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[BENCHMARK DONE] Updated {report_path} and {comp_dir}/", flush=True)
    for name in order:
        v = summary[name]
        print(f"  {name:25s} | Set5={v['Set5'][0]:.3f} | Set14={v['Set14'][0]:.3f} | Urban100={v['Urban100'][0]:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-root", type=str, default="/home/jason/Project/SuperResolution/data/benchmarks")
    parser.add_argument("--runs-dir", type=str, default="/home/jason/Project/SuperResolution/runs")
    parser.add_argument("--comp-dir", type=str, default="/home/jason/Project/SuperResolution/comparisons")
    parser.add_argument("--report", type=str, default="/home/jason/Project/SuperResolution/BENCHMARK_RESULTS.md")
    args = parser.parse_args()
    evaluate_benchmarks(args.bench_root, args.runs_dir, args.comp_dir, args.report)
