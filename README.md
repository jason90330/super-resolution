# super-resolution

Edge Tile-Based 2× Super-Resolution Backbone (`128×128` tile, INT8, `< 768 KB` Peak SRAM, ~1 ms target) & LocalEnhance PostNet (`GlobalTone` + 117-param bidirectional Light-Up / Light-Down) research, ablation studies, and deployment optimizations.

## Documentation

- **[backbone_survey_expr.md](backbone_survey_expr.md)**: Super-Resolution literature survey, Edge NPU architecture diagrams (RLFN, SPAN, QuickSRNet, SESR, ECB), 768 KB Peak SRAM liveness analysis, full `exp0 ~ exp10` ablation results (DIV2K / Set5 / Set14 / Urban100 / INT8 PTQ & QAT), and Phase 2 DF2K roadmap.
- **[postnet_survey_expr.md](postnet_survey_expr.md)**: Auto Light-Up / Light-Down & Exposure Correction survey (Zero-DCE, CUDI, Retinex, MSEC, LCDP, HDRNet), Tile-based decoupling architecture, `LocalEnhance PostNet` v3/v4 (`fast128 + ReLU`, `gain_max=2.20`) dark-scene evaluations, and bit-exact `256²×3` Global Tone Chain optimizations (`OptA` / `OptC1` / `OptC2`).
- **[loss_target_survey_expr.md](loss_target_survey_expr.md)**: Phase 3 Teacher showdown (`4xNomos8kDAT` / `Real-HAT-GAN` / `HR-Refined`), `exp0_baseline`-anchored `L0 ~ L8` loss/target/degradation ablations, and NR-IQA (`CLIPIQA` / `CLIPIQA+` / Google `YouTube UVQ 1.5`) evaluations.
- **[data_generation.md](data_generation.md)**: Custom synthetic datasets (`AA_Synth` v1 → `AA_Synth_v2` Linear-Light SDF → `AA_Synth_v3` Real-Textured Occlusion & Dark-on-Dark → `Defog_Synth` Depth-Anything-V2 + Perlin volumetric game fog).
- **[postnet_defoggy_survey.md](postnet_defoggy_survey.md)**: Game Defogging / Dehazing survey (ASM, AOD-Net, DehazeFormer, MixDehazeNet, SGDN, CoA), `Depth-Anything-V2` + Perlin volumetric fog synthesis (`data/Defog_Synth/`), and `PostNet v5` (`340` params) / `PostNet v5-MS` (`3,412` params, Multi-Scale + Dark-Channel) benchmarks.
- **[quantization_w4a8_survey.md](quantization_w4a8_survey.md)**: `8a4w per-channel` quantization benchmarks (**AMD Quark `0.11.2`** vs **MQBench `LSQ+ + Per-Channel MSE + QDrop`**), `overlap=8` tile seam elimination, `W4A8+W8IO` mixed-precision guardrail on DIV2K & Urban100 (100 imgs), and true ONNX opset-21 `TensorProto.INT4` QDQ export.

## Architecture & Per-Layer Dimensions (Input = `128×128×3`)

End-to-end edge pipeline combining **2× SR Backbone (`L8`)** + **Optional Game Defog (`PostNet v5-MS`)** + **Local Enhance (`PostNet v4`)** with `8px Halo Overlap` tiling:

```mermaid
flowchart TD
    IN["Input LR Tile<br/>128×128×3 (UINT8)"]

    subgraph SR["1. 2× SR Backbone: EdgeSRNet (L8 / exp0_baseline, 13,964 params)"]
        direction TB
        NEAR["conv_near: DWConv 3×3 (g=3) [W8A8]<br/>128×128×3 → 128×128×12"]
        B0["Block 0 (SPABV2) [W4A8]<br/>conv1 3×3 (3→8)+ReLU → base (128×128×8)<br/>conv2 3×3 (8→8)+ReLU → conv3 3×3 (8→8)<br/>Add(base, f3) → 128×128×8"]
        B17["Blocks 1 ~ 7 (7× SPABV2) [W4A8]<br/>每塊: conv1 3×3 (8→8)+ReLU<br/>→ conv2 3×3 (8→8)+ReLU → conv3 3×3 (8→8)<br/>→ Add(x, f3) → 128×128×8"]
        FUS["fusion (DWPW) [W8A8]<br/>DWConv 3×3 (8→8, g=8) → 128×128×8<br/>PWConv 1×1 (8→12) → 128×128×12"]
        ADD_SR["Add (near + deep)<br/>128×128×12"]
        PS["PixelShuffle (r=2)<br/>128×128×12 → 256×256×3"]
    end

    IN --> NEAR
    IN --> B0
    B0 --> B17
    B17 --> FUS
    NEAR --> ADD_SR
    FUS --> ADD_SR
    ADD_SR --> PS

    subgraph DEFOG["2. PostNet v5-MS: Multi-Scale Affine Defog (3,412 params, 可選去霧)"]
        direction TB
        DC["Dark Channel (0 params)<br/>min_c + MinPool 5×5 → 128×128×1"]
        CAT4["Concat(LR, dark)<br/>128×128×4"]
        LOC["local_in: Conv 3×3 (4→12)+ReLU [W4A8]<br/>128×128×12"]
        DS4["AvgPool 4×4 (stride=4)<br/>32×32×12"]
        CTX["ctx1+ctx2: 2× Conv 3×3 (12→12)+ReLU [W4A8]<br/>32×32×12 → Bilinear 4× → 128×128×12"]
        FUSE_D["Concat 128×128×24 → fuse 1×1 (24→12)+ReLU [W4A8]<br/>→ head 1×1 (12→4, Zero-Init) [W8A8] → 128×128×4"]
        SM_D["Pad(edge,2) + AvgPool 5×5 → Bilinear 2×<br/>a: 256×256×1, b_BGR: 256×256×3"]
        AFF_D["Affine: clamp(a · SR + b_BGR, 0, 1)<br/>256×256×3"]
    end

    IN --> DC
    IN --> CAT4
    DC --> CAT4
    CAT4 --> LOC
    LOC --> DS4
    DS4 --> CTX
    LOC --> FUSE_D
    CTX --> FUSE_D
    FUSE_D --> SM_D
    PS --> AFF_D
    SM_D --> AFF_D

    subgraph POST4["3. PostNet v4: LocalEnhance (GlobalTone + LocalGainHead, 117 params)"]
        direction TB
        GTC["GlobalToneChain (3 frozen params)<br/>2× Zero-DCE Curve → Rec.601 Luma 1×1 (3→1)<br/>OptA Algebraic Sat+Contrast → 256×256×3"]
        L1["local_s: Conv 3×3 (3→4)+ReLU [fast128]<br/>128×128×3 → 128×128×4"]
        L2["local_g: Conv 1×1 (4→1, Zero-Init)<br/>128×128×4 → 128×128×1"]
        SM_L["v3 Guardrail: Pad(edge,2) + AvgPool 5×5<br/>→ Bilinear 2× → gain: 256×256×1"]
        MUL_L["Multiply: clamp(y_tone · gain, 0, 1)<br/>Final Output: 256×256×3"]
    end

    AFF_D --> GTC
    IN --> L1
    L1 --> L2
    L2 --> SM_L
    GTC --> MUL_L
    SM_L --> MUL_L
```

### Per-Layer Dimensions (`128×128×3` Input, NHWC)

1. **SR Backbone (`EdgeSRNet L8`, `13,964` params)**

| Layer | Spec (`k / s / p / g`) | Input Dim | Output Dim | Params | Quant |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `conv_near` | `DWConv 3×3, s=1, p=1, g=3` | `128×128×3` | `128×128×12` | `120` | **W8A8** |
| `blocks.0` *(SPABV2)* | `Conv 3×3 (3→8)+ReLU` → `2× Conv 3×3 (8→8)` + `Add(base, f3)` | `128×128×3` | `128×128×8` | `1,392` | **W4A8** |
| `blocks.1 ~ 7` *(7× SPABV2)* | 每塊 `3× Conv 3×3 (8→8)` + `2× ReLU` + `Add(x, f3)` | `128×128×8` | `128×128×8` | `12,264` | **W4A8** |
| `fusion.0` *(DW)* | `DWConv 3×3, s=1, p=1, g=8` | `128×128×8` | `128×128×8` | `80` | **W8A8** |
| `fusion.1` *(PW)* | `Conv 1×1, s=1, p=0` | `128×128×8` | `128×128×12` | `108` | **W8A8** |
| `Add + PixelShuffle(2)` | `near + deep` → `DepthToSpace(r=2)` | `128×128×12` | **`256×256×3`** | `0` | **INT8** |

2. **PostNet v5-MS (`MultiScaleAffineDefogHead`, `3,412` params, 可選去霧)**

| Layer | Spec | Input Dim | Output Dim | Params | Quant |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `DarkChannel + Concat` | `min_c + MinPool 5×5` + `Concat(LR)` | `128×128×3` | `128×128×4` | `0` | — |
| `local_in + ReLU` | `Conv 3×3 (4→12)` | `128×128×4` | `128×128×12` | `444` | **W4A8** |
| `AvgPool(4) → ctx1 → ctx2` | `AvgPool 4×4` → `2× Conv 3×3 (12→12)+ReLU` | `128×128×12` | `32×32×12` | `2,616` | **W4A8** |
| `Bilinear 4× + Concat` | `32²→128²` 拼接 `local_in` | `32×32×12 + 128×128×12` | `128×128×24` | `0` | — |
| `fuse + ReLU` | `Conv 1×1 (24→12)` | `128×128×24` | `128×128×12` | `300` | **W4A8** |
| `head` *(Zero-Init)* | `Conv 1×1 (12→4)` *(1ch `Δa` + 3ch `Δb_BGR`)* | `128×128×12` | `128×128×4` | `52` | **W8A8** |
| `AvgPool 5×5 → Bilinear 2× → Affine` | `clamp(a · SR + b_BGR, 0, 1)` | `256×256×3 + 128×128×4` | **`256×256×3`** | `0` | — |

3. **PostNet v4 (`LocalEnhancePostNet`, `117` params)**

| Layer | Spec | Input Dim | Output Dim | Params |
| :--- | :--- | :---: | :---: | :---: |
| `GlobalToneChain` | `2× Zero-DCE` + 靜態 `luma_conv 1×1 (3→1)` + `OptA` | `256×256×3` | `256×256×3` | `3` *(frozen)* |
| `local_s + ReLU` *(fast128)* | `Conv 3×3 (3→4), s=1, p=1` | `128×128×3` | `128×128×4` | `112` |
| `local_g` *(Zero-Init)* | `Conv 1×1 (4→1), s=1, p=0` | `128×128×4` | `128×128×1` | `5` |
| `AvgPool 5×5 → Bilinear 2× → Mul` | `v3 Guardrail` + `clamp(y_tone · gain, 0, 1)` | `256×256×3 + 128×128×1` | **`256×256×3`** | `0` |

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
- `src/gen_defog_dataset.py`, `src/train_postnet_defog.py`, `src/train_postnet_defog_ms.py`: Depth-guided volumetric game fog synthesis & `PostNet v5 / v5-MS` defog training/evaluation.
- `src/quant_quark_w4a8.py`, `src/eval_quark_w4a8_fix.py`, `src/quant_mqbench_lsq_w4a8.py`, `src/export_mqbench_to_onnx_qdq.py`: AMD Quark vs MQBench-LSQ `8a4w per-channel` quantization & true ONNX opset-21 `TensorProto.INT4` QDQ export.
