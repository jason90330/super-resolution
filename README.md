# super-resolution

Edge Tile-Based 2× Super-Resolution Backbone (`128×128` tile, INT8, `< 768 KB` Peak SRAM, ~1 ms target) & LocalEnhance PostNet (`GlobalTone` + 117-param bidirectional Light-Up / Light-Down) research, ablation studies, and deployment optimizations.

## Documentation

- **[backbone_survey_expr.md](backbone_survey_expr.md)**: Super-Resolution literature survey, Edge NPU architecture diagrams (RLFN, SPAN, QuickSRNet, SESR, ECB), 768 KB Peak SRAM liveness analysis, full `exp0 ~ exp10` ablation results (DIV2K / Set5 / Set14 / Urban100 / INT8 PTQ & QAT), and Phase 2 DF2K roadmap.
- **[postnet_survey_expr.md](postnet_survey_expr.md)**: Auto Light-Up / Light-Down & Exposure Correction survey (Zero-DCE, CUDI, Retinex, MSEC, LCDP, HDRNet), Tile-based decoupling architecture, `LocalEnhance PostNet` v3/v4 (`fast128 + ReLU`, `gain_max=2.20`) dark-scene evaluations, and bit-exact `256²×3` Global Tone Chain optimizations (`OptA` / `OptC1` / `OptC2`).

## Source Code (`src/`)

- `src/models.py`: Baseline `SPABV2`, `RepConv3x3` (ECB weight-space dynamic folding), `RepConv1x1`, `EdgeSRNet` (mixed `3-3-1` / asymmetric patterns), `QuickRepSRNet` (`C=16` skip-free).
- `src/post_net.py`: `GlobalToneChain` (`OptA_Algebraic`), 117-param `LocalGainHead` (`std256` / `fast128`, `ReLU`, v3 `Pad(edge)+AvgPool 5×5`), and Guided Filter teacher.
- `src/train.py`, `src/run_ablation.py`, `src/train_phase2.py`, `src/train_postnet.py`: Training, QAT, DF2K + CutBlur + EMA + FAKD distillation, and PostNet distillation pipelines.
- `src/eval_benchmarks.py`, `src/eval_dark_detail.py`, `src/eval_global_tone_opt.py`, `src/compare_v3_vs_v4.py`: Evaluation & visual comparison scripts.
