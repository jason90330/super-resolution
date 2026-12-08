# super-resolution

Edge Tile-Based 2× Super-Resolution Backbone (`128×128` tile, INT8, `< 768 KB` Peak SRAM, ~1 ms target) & LocalEnhance PostNet (`GlobalTone` + 117-param bidirectional Light-Up / Light-Down) research, ablation studies, and deployment optimizations.

## Documentation

- **[backbone_survey_expr.md](backbone_survey_expr.md)**: Super-Resolution literature survey, Edge NPU architecture diagrams (RLFN, SPAN, QuickSRNet, SESR, ECB), 768 KB Peak SRAM liveness analysis, full `exp0 ~ exp10` ablation results (DIV2K / Set5 / Set14 / Urban100 / INT8 PTQ & QAT), and Phase 2 DF2K roadmap.
- **[postnet_survey_expr.md](postnet_survey_expr.md)**: Auto Light-Up / Light-Down & Exposure Correction survey (Zero-DCE, CUDI, Retinex, MSEC, LCDP, HDRNet), Tile-based decoupling architecture, `LocalEnhance PostNet` v3/v4 (`fast128 + ReLU`, `gain_max=2.20`) dark-scene evaluations, and bit-exact `256²×3` Global Tone Chain optimizations (`OptA` / `OptC1` / `OptC2`).
- **[loss_target_survey_expr.md](loss_target_survey_expr.md)**: Phase 3 Teacher showdown (`4xNomos8kDAT` / `Real-HAT-GAN` / `HR-Refined`), `exp0_baseline`-anchored `L0 ~ L8` loss/target/degradation ablations, and NR-IQA (`CLIPIQA` / `CLIPIQA+` / Google `YouTube UVQ 1.5`) evaluations.
- **[data_generation.md](data_generation.md)**: Custom Anti-Aliasing synthetic dataset generation (`AA_Synth` v1 → `AA_Synth_v2` Linear-Light Analytic SDF → `AA_Synth_v3` Real-Textured Occlusion, Dark-on-Dark, Specular Glints, and 3D Perspective Warping).

## Demo & Test Video References

| 遊戲 / 場景 | 來源 YouTube 影片 | 解析度 | 裁切時間區間 | 測試 ROI 與對比配置 |
| :--- | :--- | :---: | :---: | :--- |
| **《Sniper Elite 5》長片實測（主力測試片）** | https://www.youtube.com/watch?v=M3Ov-eobVbo | **1440p 60fps** (`2560×1440`) | **`04:30 ~ 15:25`** *(10m55s)* | 中央準心 `256×256` (`x=1152, y=592`) → 3 格 `1552×554` (`Bicubic 2x ｜ L8 Deblur+Denoise 2x SR ｜ L8 + PostNet v4`)，腳本：`src/render_m3ov_3panel.py` |
| **《Escape from Tarkov》夜戰狙擊** | https://www.youtube.com/watch?v=00z8FyUrjwU | 1080p 60fps | `05:00 ~ 05:12` *(12s)* | 中央準心 `256×256` → 3 格 / PiP Demo (`src/render_demo_3panel.py`) |
| **《Sniper Elite 5》夜戰潛行** | https://www.youtube.com/watch?v=VC7hI_Oo3tg | 1080p 60fps | `12:00 ~ 12:12` *(12s)* | 中央視野 `256×256` → 3 格 / PiP Demo |
| **《League of Legends》小地圖放大** | https://www.youtube.com/watch?v=cIjqhw425Z4 | 1080p 60fps | `08:00 ~ 08:12` *(12s)* | 右下角小地圖 `256×256` (`x=1652, y=812`) → 3 格 / PiP Demo |
| **《ACC》紐柏林夜間後照鏡** | https://www.youtube.com/watch?v=ylIjPvOlQjs | 1080p 60fps | `02:00 ~ 02:12` *(12s)* | 右上後照鏡 `384×128` (`x=1480, y=0`) → 3 格直排 / PiP Demo |

## Source Code (`src/`)

- `src/models.py`: Baseline `SPABV2`, `RepConv3x3` (ECB weight-space dynamic folding), `RepConv1x1`, `EdgeSRNet` (mixed `3-3-1` / asymmetric patterns), `QuickRepSRNet` (`C=16` skip-free).
- `src/post_net.py`: `GlobalToneChain` (`OptA_Algebraic`), 117-param `LocalGainHead` (`std256` / `fast128`, `ReLU`, v3 `Pad(edge)+AvgPool 5×5`), and Guided Filter teacher.
- `src/train.py`, `src/run_ablation.py`, `src/train_phase2.py`, `src/train_postnet.py`: Training, QAT, DF2K + CutBlur + EMA + FAKD distillation, and PostNet distillation pipelines.
- `src/eval_benchmarks.py`, `src/eval_dark_detail.py`, `src/eval_global_tone_opt.py`, `src/compare_v3_vs_v4.py`: Evaluation & visual comparison scripts.
