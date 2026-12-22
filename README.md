# super-resolution

Edge Tile-Based 2× Super-Resolution Backbone (`128×128` tile, INT8, `< 768 KB` Peak SRAM, ~1 ms target) & LocalEnhance PostNet (`GlobalTone` + 117-param bidirectional Light-Up / Light-Down) research, ablation studies, and deployment optimizations.

## Documentation

- **[backbone_survey_expr.md](backbone_survey_expr.md)**: Super-Resolution literature survey, Edge NPU architecture diagrams (RLFN, SPAN, QuickSRNet, SESR, ECB), 768 KB Peak SRAM liveness analysis, full `exp0 ~ exp10` ablation results (DIV2K / Set5 / Set14 / Urban100 / INT8 PTQ & QAT), and Phase 2 DF2K roadmap.
- **[postnet_survey_expr.md](postnet_survey_expr.md)**: Auto Light-Up / Light-Down & Exposure Correction survey (Zero-DCE, CUDI, Retinex, MSEC, LCDP, HDRNet), Tile-based decoupling architecture, `LocalEnhance PostNet` v3/v4 (`fast128 + ReLU`, `gain_max=2.20`) dark-scene evaluations, and bit-exact `256²×3` Global Tone Chain optimizations (`OptA` / `OptC1` / `OptC2`).
- **[loss_target_survey_expr.md](loss_target_survey_expr.md)**: Phase 3 Teacher showdown (`4xNomos8kDAT` / `Real-HAT-GAN` / `HR-Refined`), `exp0_baseline`-anchored `L0 ~ L8` loss/target/degradation ablations, and NR-IQA (`CLIPIQA` / `CLIPIQA+` / Google `YouTube UVQ 1.5`) evaluations.
- **[data_generation.md](data_generation.md)**: Custom synthetic datasets (`AA_Synth` v1 → `AA_Synth_v2` Linear-Light SDF → `AA_Synth_v3` Real-Textured Occlusion & Dark-on-Dark → `Defog_Synth` Depth-Anything-V2 + Perlin volumetric game fog).
- **[postnet_defoggy_survey.md](postnet_defoggy_survey.md)**: Game Defogging / Dehazing literature survey (ASM, AOD-Net, DehazeFormer, MixDehazeNet, SGDN, CoA), `Depth-Anything-V2` + Perlin volumetric fog synthesis (`data/Defog_Synth/`), early `PostNet v5 / v5-MS`, **Real-World Dashcam Fog benchmark (`Foggy Driving` + 1080p dashcam video)**, and Option B color-cast / silhouette halo root-cause ablations.
- **[unicolor_ms_v2_design.md](unicolor_ms_v2_design.md)**: **Single Source of Truth for Stage 2 Unified Color Post-Processing** — 5-block Subpixel pipeline (**Defog + Gamma + Local + Saturation + Contrast**, BFS Peak TCM `448 KB`, bit-exact `(0,1,1,1,0)` identity), **Edge-Based SOTA Whole vs Tile-Based benchmark (`AOD-Net`, `gUNet-T`, `DehazeFormer-T`, `MixDehazeNet-T`)**, and final selection guide (**Option A `Shared g_ctx` `8.3K` `3.25ms`** for halo-free / cast-free SOTA quality vs **Option B v1 `NoGlobal-Lite` `2.8K` `3.49ms`** for zero cross-tile state).
- **[quantization_w4a8_survey.md](quantization_w4a8_survey.md)**: `8a4w per-channel` quantization benchmarks (**AMD Quark `0.11.2`** vs **MQBench `LSQ+ + Per-Channel MSE + QDrop`**), `overlap=8` tile seam elimination, `W4A8+W8IO` mixed-precision guardrail on DIV2K & Urban100 (100 imgs), and true ONNX opset-21 `TensorProto.INT4` QDQ export.

## Architecture & Per-Layer Dimensions (Input = `128×128×3`)

Finalized edge NPU pipeline combining **Stage 1: 2× SR Backbone (`EdgeSRNet L8`, `W4A8+W8IO`, `13,964` params)** + **Stage 2: Serial Subpixel `UniColor-NoGlobal-Lite` (Option B default, `2,873` params / INT4 `1.40 KB`, 100% tile-independent without `g_ctx`, 5 independent runtime knobs `(defog, gamma, sat, contrast, local)` with bit-exact identity at `(0,1,1,1,0)`, ZERO `256²` ops, BFS Peak TCM = `448 KB < 768 KB`)** with `8px Halo Overlap` tiling *(Option A `UniColor-MS v2 + Shared g_ctx` preserved in [`unicolor_ms_v2_design.md`](unicolor_ms_v2_design.md))*:

```mermaid
flowchart TD
    IN["Input LR Tile<br/>128×128×3 (UINT8, 48 KB)"]

    subgraph SR["Stage 1: 2× SR Backbone — EdgeSRNet L8 (13,964 params, BFS Peak = 448 KB)"]
        direction TB
        NEAR["conv_near: DWConv 3×3 (g=3) [W8A8]<br/>128×128×3 → 128×128×12 (192 KB)"]
        B0["Block 0 (SPABV2) [W4A8]<br/>conv1 3×3 (3→8)+ReLU → conv2/3 3×3 (8→8) + Add<br/>128×128×8 (128 KB)"]
        B17["Blocks 1 ~ 7 (7× SPABV2) [W4A8]<br/>每塊 3× Conv 3×3 (8→8) + 2× ReLU + Add<br/>128×128×8 (128 KB)"]
        FUS["fusion (DWPW) [W8A8]<br/>DW 3×3 (8→8) → PW 1×1 (8→12)<br/>128×128×12 (192 KB)"]
        ADD_SR["Add (near + deep) → y_sub<br/>128×128×12 (192 KB)<br/>※ 此刻 LR 與 SR 中間 Buffer 全部釋放！"]
    end

    IN --> NEAR
    IN --> B0
    B0 --> B17
    B17 --> FUS
    NEAR --> ADD_SR
    FUS --> ADD_SR

    subgraph UNI["Stage 2: Option B Default — UniColor-NoGlobal-Lite (2,873 params, BFS Peak = 448 KB, 免 g_ctx)"]
        direction TB
        S1["Step 1 Defoggy (2,756p): m_128 + DarkChannel → 128²×8 & 32²×12 (無 g_ctx)<br/>→ fuse 1×1 + head_defog (AvgPool5×5) → a1, b1 & 去霧縮圖 m1 (128²×3)"]
        S2["Step 2 Gamma (0p): m1 → Zero-DCE 2-iter → g_gamma (128²×3)"]
        S3["Step 3 Local Enhance (117p, PostNet v4): m1 → Conv3×3(3→4)→1×1(4→1)+AvgPool5×5 → g_loc"]
        S4["Step 4 Subpixel 乘法複合 (0p): A=g_loc·g_gamma·a1, B=g_loc·g_gamma·b1 → y1 (128²×12)"]
        S5["Step 5 Sat + Contrast (0p): y1 逐像素 Rec.601 摺疊 → y_enh (128²×12)<br/>※ (0, 1, 1, 1, 0) 位元級直通 Identity！"]
        S1 --> S2
        S1 --> S3
        S1 --> S4
        S2 --> S4
        S3 --> S4
        S4 --> S5
    end

    PS["PixelShuffle (r=2) — 唯一 256² 算子<br/>Final Output: 256×256×3 (192 KB)"]

    ADD_SR -->|"y_sub (192 KB)"| S1
    ADD_SR -->|"唯一存活殘差 (192 KB)"| S4
    S5 --> PS
```

### Per-Layer Dimensions (`128×128×3` Input, NHWC)

1. **Stage 1: SR Backbone (`EdgeSRNet L8`, `13,964` params, BFS Peak = `448 KB`)**

| Layer | Spec (`k / s / p / g`) | Input Dim | Output Dim | Params | Quant |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `conv_near` | `DWConv 3×3, s=1, p=1, g=3` | `128×128×3` | `128×128×12` | `120` | **W8A8** |
| `blocks.0` *(SPABV2)* | `Conv 3×3 (3→8)+ReLU` → `2× Conv 3×3 (8→8)` + `Add(base, f3)` | `128×128×3` | `128×128×8` | `1,392` | **W4A8** |
| `blocks.1 ~ 7` *(7× SPABV2)* | 每塊 `3× Conv 3×3 (8→8)` + `2× ReLU` + `Add(x, f3)` | `128×128×8` | `128×128×8` | `12,264` | **W4A8** |
| `fusion.0` *(DW)* | `DWConv 3×3, s=1, p=1, g=8` | `128×128×8` | `128×128×8` | `80` | **W8A8** |
| `fusion.1` *(PW)* | `Conv 1×1, s=1, p=0` | `128×128×8` | `128×128×12` | `108` | **W8A8** |
| `Add(near, deep)` | 輸出 `y_sub`（進入 Stage 2） | `128×128×12` | **`128×128×12`** | `0` | **INT8** |

2. **Stage 2: Unified Color Enhancer（雙路線皆為 BFS Peak = `448 KB << 768 KB`、零 `256²` 算子）**
   - **Option B（預設實機免 `g_ctx` 版）— `UniColor-NoGlobal-Lite` (`2,873` params / INT4 `1.40 KB`)**：`src/train_unicolor_noglobal_lite.py`，無 `GlobalAvgPool`（100% Tile 獨立），`32²` 採用 `12ch` + `AvgPool 5×5`，去霧後將 `m1 (128²×3)` 串列送入 `PostNet v4` `117p` `LocalGainHead`（消除中亮區過曝）。
   - **Option A（高畫質對照保留版）— `UniColor-MS v2 + Shared g_ctx` (`8,309` params / INT4 `4.06 KB`)**：`src/train_unicolor_ms_v2.py` + `src/eval_gctx_ablation.py`，透過 24-Byte 跨 Tile 共用 `g_ctx`（1-Frame Pipelining）達成零剪影光暈與 `60.7 dB` 無霧保底。

| Layer *(Option A / Option B Lite)* | Spec | Input Dim | Output Dim | Params (Opt A / Opt B) | Buffer |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Mean + DarkChannel` | Subpixel mean + `min_c/MinPool 5×5` | `128×128×12` | `128×128×4` | `0` / `0` | `64 KB` |
| `local_in + ReLU` | `Conv 3×3 (4→8)` | `128×128×4` | `128×128×8` | `296` / `296` | `128 KB` |
| `AvgPool(4) → ctx1` | `AvgPool 4×4` → `Conv 3×3 (8→24 / 8→12)+ReLU` | `128×128×8` | `32×32×24 / 12` | `1,752` / `876` | `24 / 12 KB` |
| `GlobalAvgPool → ctx_glob` | *(僅 Option A)* `AdaptiveAvgPool(1)` → `Conv 1×1 (24→24)` | `32×32×24` | `1×1×24` | `600` / **`0`** | `24 B` / `0` |
| `ctx2 → ctx_proj → Bilinear 4×` | `Conv 3×3` → `Conv 1×1 (→8)` → `4× Up` | `32×32×24 / 12` | `128×128×8` | `5,408` / `1,412` | `128 KB` |
| `fuse + head_defog + local` | `Conv 1×1 (16→8)` → `4ch Defog` + `Local (81p / m1→117p)` | `128×128×16` | `128×128×5` | `253` / `289` | `80 KB` |
| `5-Knob Subpixel + PixelShuffle(2)` | `(defog, gamma, sat, contrast, local)` → `DepthToSpace(2)` | `128×128×12` | **`256×256×3`** | `0` / `0` | `192 KB` |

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
- `src/gen_defog_dataset.py`, `src/train_postnet_defog.py`, `src/train_postnet_defog_ms.py`, `src/train_unicolor_ms_v2.py` *(Option A: Shared `g_ctx`)*, `src/train_unicolor_noglobal_lite.py` *(Option B: Tile-Independent `2.8K` Lite + `m1→117p`)*, `src/eval_gctx_ablation.py`, `src/eval_noglobal_final.py`: Depth-guided volumetric game fog synthesis, `PostNet v5 / v5-MS`, and BFS-friendly Stage 2 subpixel post-processing pipelines.
- `src/quant_quark_w4a8.py`, `src/eval_quark_w4a8_fix.py`, `src/quant_mqbench_lsq_w4a8.py`, `src/export_mqbench_to_onnx_qdq.py`: AMD Quark vs MQBench-LSQ `8a4w per-channel` quantization & true ONNX opset-21 `TensorProto.INT4` QDQ export.
