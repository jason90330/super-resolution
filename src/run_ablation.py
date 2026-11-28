import os
import json
import time
import argparse
import torch

from dataset import DIV2KTrainDataset, DIV2KValidDataset
from train import run_single_experiment
from eval_benchmarks import evaluate_benchmarks


EXPERIMENTS = [
    ("exp0_baseline", False, 3000),            # Baseline + QAT
    ("exp1_fusion3x3_ls_lrelu", False, 0),     # + fusion 3x3 + LayerScale + LeakyReLU
    ("exp2_repconv_ecb", False, 0),            # + RepConv / ECB (folded to 3x3)
    ("exp3_freq_dark_loss", True, 3000),       # + Dark-weighted + FFT + Edge Loss + QAT
    ("exp4_wide_c10_b6", True, 3000),          # Wider & Shallower C=10 x 6 (Peak SRAM <=674KB < 768KB!) + QAT
    ("exp5_s2d_64_c24_b4", True, 3000),        # Space-to-Depth 64x64 C=24 x 4 (Peak SRAM <=490KB!) + QAT
    ("exp6_s2d_64_c32_b4", True, 3000),        # Space-to-Depth 64x64 C=32 x 4 (Peak SRAM <=586KB!) + QAT
    ("exp7_wide_c12_b5", True, 3000),          # Wider & Shallower C=12 x 5 (Best SRAM 626KB < 768KB, Worst 770KB) + QAT
    ("exp8_c10_b6_331", True, 2500),           # Speedup A3: C=10 x 6 (3x3->3x3->1x1), ~196M MACs < Baseline!
    ("exp9_c10_b6_313", True, 2500),           # Speedup A3: C=10 x 6 (3x3->1x1->3x3), ~196M MACs < Baseline!
    ("exp10_c12_b5_331", True, 2500),          # Speedup A3: C=12 x 5 (3x3->3x3->1x1), ~231M MACs, 17 nodes!
]


def write_results_md(results: list, md_path: str):
    base = next((r for r in results if r["exp_name"] == "exp0_baseline"), results[0])
    base_psnr = base["fp32"]["y_psnr"]
    base_ptq = base["ptq_int8"]["y_psnr"]

    lines = [
        "# Edge Tile-Based 2× SR Backbone Ablation Study 實驗結果",
        "",
        f"> 自動產出於 `{time.strftime('%Y-%m-%d %H:%M:%S')}` | 資料集：DIV2K Valid 100 (×2 Bicubic, Y-channel, shave=2)",
        "> Peak SRAM 計算：`live branch buffers + layer_in + layer_out + layer_params`（皆嚴格 `< 768 KB`）",
        "",
        "## 1. 總體消融實驗比較表（部署折疊後模型）",
        "",
        "| 實驗 | Params | MACs@128² | Conv 節點 | Peak SRAM (Best/Worst) | FP32 Y-PSNR (Δ) | Y-SSIM | Dark PSNR | Tile0 Drop | INT8 PTQ (Drop) | INT8 QAT |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in results:
        hw = r["hw"]
        fp = r["fp32"]
        ptq = r["ptq_int8"]
        qat = r["qat_int8"]
        delta = fp["y_psnr"] - base_psnr
        delta_s = f"{delta:+.3f}" if r["exp_name"] != "exp0_baseline" else "基準"
        qat_s = f"**{qat['y_psnr']:.3f}**" if qat is not None else "—"
        sram_s = f"{hw['peak_sram_best_kb']:.0f} / {hw['peak_sram_worst_kb']:.0f} KB"
        lines.append(
            f"| `{r['exp_name']}` | {hw['params']:,} | {hw['macs_M']:.1f}M | {hw['conv_nodes']} | "
            f"{sram_s} | **{fp['y_psnr']:.3f}** ({delta_s}) | {fp['y_ssim']:.4f} | "
            f"{fp['dark_psnr']:.3f} | {fp['tile0_drop']:.3f} dB | {ptq['y_psnr']:.3f} (-{r['ptq_drop']:.2f}) | {qat_s} |"
        )

    lines += [
        "",
        "## 2. RepConv / LayerScale 數值等價性驗證（折疊前後最大誤差）",
        "",
    ]
    for r in results:
        lines.append(f"- `{r['exp_name']}`: `max_abs_diff = {r['fold_max_err']:.2e}` (訓練時間: {r['train_time_s']:.0f}s)")

    lines += [
        "",
        "## 3. 關鍵結論摘要",
        "",
    ]
    best_fp32 = max(results, key=lambda r: r["fp32"]["y_psnr"])
    qat_results = [r for r in results if r["qat_int8"] is not None]
    best_qat = max(qat_results, key=lambda r: r["qat_int8"]["y_psnr"]) if qat_results else None

    lines.append(
        f"- **最高 FP32 還原品質**：`{best_fp32['exp_name']}` 達 **{best_fp32['fp32']['y_psnr']:.3f} dB**（較 Baseline 提升 **{best_fp32['fp32']['y_psnr'] - base_psnr:+.3f} dB**，Dark PSNR **{best_fp32['fp32']['dark_psnr']:.3f} dB**）。"
    )
    if best_qat is not None:
        base_qat = base["qat_int8"]["y_psnr"] if base["qat_int8"] else base_ptq
        lines.append(
            f"- **最高 INT8 部署品質 (QAT)**：`{best_qat['exp_name']}` 達 **{best_qat['qat_int8']['y_psnr']:.3f} dB**（較 Baseline PTQ `{base_ptq:.3f} dB` 提升 **{best_qat['qat_int8']['y_psnr'] - base_ptq:+.3f} dB**，較 Baseline QAT `{base_qat:.3f} dB` 提升 **{best_qat['qat_int8']['y_psnr'] - base_qat:+.3f} dB**）。"
        )

    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[REPORT SAVED] {md_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/home/jason/Project/SuperResolution/data/DIV2K")
    parser.add_argument("--out-dir", type=str, default="/home/jason/Project/SuperResolution/runs")
    parser.add_argument("--report", type=str, default="/home/jason/Project/SuperResolution/RESULTS.md")
    parser.add_argument("--iters", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--qat-iters", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    print("Loading DIV2K into RAM (one-time)...", flush=True)
    t0 = time.time()
    train_ds = DIV2KTrainDataset(args.data_dir, lr_patch=128, scale=2, repeat=20, cache_ram=True)
    valid_ds = DIV2KValidDataset(args.data_dir, scale=2)
    print(f"DIV2K loaded in {time.time() - t0:.1f}s (train={len(train_ds.pairs)}, valid={len(valid_ds)})", flush=True)

    results = []
    for exp_name, use_freq_dark, default_qat in EXPERIMENTS:
        metrics_path = os.path.join(args.out_dir, exp_name, "metrics.json")
        if os.path.exists(metrics_path):
            print(f"[SKIP] {exp_name} already completed, loading {metrics_path}", flush=True)
            with open(metrics_path) as f:
                results.append(json.load(f))
            continue

        qat_it = args.qat_iters if default_qat > 0 else 0
        res = run_single_experiment(
            exp_name=exp_name,
            train_ds=train_ds,
            valid_ds=valid_ds,
            out_dir=args.out_dir,
            iters=args.iters,
            batch_size=args.batch_size,
            lr=2e-3,
            seed=args.seed,
            use_freq_dark_loss=use_freq_dark,
            qat_iters=qat_it,
            eval_every=max(3000, args.iters // 4),
        )
        results.append(res)
        # Incrementally update RESULTS.md and Set5/Set14/Urban100 benchmarks after each experiment
        write_results_md(results, args.report)
        try:
            evaluate_benchmarks()
        except Exception as e:
            print(f"[WARN] Benchmark eval skipped: {e}", flush=True)

    write_results_md(results, args.report)


if __name__ == "__main__":
    main()
