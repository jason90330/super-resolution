# `8a4w Per-Channel` 低位元量化調研與實測報告（AMD Quark vs MQBench）

本文件記錄邊緣 Tile-Based 2× SR（`L8_deblur_denoise_sharp`，`13,964` 參數）與遊戲去霧頭（`PostNet v5-MS`，`3,412` 參數）在 **`8a4w`（INT8 Activation + INT4 Per-Channel Weight）** 下的實測優化歷程，並正面對比 **AMD Quark (`0.11.2`)** 與 **MQBench (`ModelTC/MQBench`)** 兩大開源量化框架的演算法差異與最佳部署配方。

---

## 一、AMD Quark vs MQBench 架構與方法論比較

| 比較維度 | **AMD Quark (`0.11.2`)** | **MQBench (`ModelTC/MQBench`)** |
| :--- | :--- | :--- |
| **開源 Repo** | [amd/quark](https://github.com/amd/quark) | [ModelTC/MQBench](https://github.com/modeltc/mqbench) |
| **核心量化演算法** | `PerTensorMinMax` / `Histogram` / `MSE` Observer + 靜態校準 + STE QAT | **`LSQ / LSQ+`（`LearnableFakeQuantize` 可學習步長）**、**Per-Channel MSE 網格初始化**、**`AdaRound / BRECQ / QDrop`** |
| **4-bit Per-Channel 實測表現** | MinMax PTQ 易被極端權重拉寬動態範圍（`L8 SR` 純 PTQ 掉 `4.82 dB`）；需靠動態 Observer QAT 拉回。<br>⚠️ **實測 Bug 紀錄**：Quark `0.11.2` 的 `lsq_observer.py` 第 43 行寫成 `if self.ch_axis:`，導致 `Conv2d` 的 `ch_axis=0` 在 Python 中被誤判為 `False` 而退化成 per-tensor。 | **Per-Channel MSE PTQ 光靠初始化即反超 Quark MinMax PTQ `+3.95 dB`！**<br>搭配 `LSQ+` 可學習步長（Esser 梯度縮放 $g=1/\sqrt{N\cdot Q_p}$）與 `QDrop`（前半程 `p=0.7`、後半程 `1.0`），在 `W4A8+W8IO` 下 **PSNR 與 SSIM 雙雙反超 FP32**。 |
| **PyTorch 2.11 相容與匯出** | 🏆 **部署鏈完整**：補 3 行 `torchao.quantization.pt2e` 相容層即可在 PyTorch 2.11 + CUDA 13 運行，並內建 **`export_onnx(uint4_int4_flag=True)` 原生 INT4 ONNX QDQ 匯出**。<br>⚠️ **實測 `quark.onnx 0.11.2` 限制**：雖然 `quark.onnx` 內建 `AdaRound` / `AdaQuant`（`FastFinetune`），但實測傳入 `QInt4` 會直接報錯 **`Fast finetune does not support int4 or uint4`**（僅支援 8-bit/16-bit），且 `quark.onnx` 一般 PTQ 對 `Conv` 傳入 `QInt4` 甚至會靜默退回 `INT8(27)`！因此 **CNN 真 `8a4w` 必須走 `quark.torch` 而非 `quark.onnx`**。 | 原版 FX repo 停留在舊版 PyTorch（1.13–2.1），但核心演算法極輕量，可直接移植至 PyTorch 2.11 進行高品質 4-bit QAT 訓練。 |

---

## 二、`8a4w Per-Channel` 量化配置與瑕疵根因排除

### 1. 量化規格定義
- **Activation（`input_tensors` & `output_tensors`）**：`INT8`（`[0, 255]`），Per-Tensor 非對稱靜態校準（`RoundType.half_even`）。
- **Weight（`weight`）**：`INT4`（`[-7, 7]`），**Per-Output-Channel（`ch_axis=0`）對稱量化**。

### 2. 兩大 4-bit 視覺瑕疵根因與解法
1. **邊緣拼貼十字接縫（Tile Seams）**：
   - **根因**：推論使用 `overlap=0` 無重疊切 `128×128` Tile 時，邊界經過 8 個 Block 的 zero-padding，在 4-bit 量化誤差放大後於每 256px 邊界形成明顯十字線。
   - **解法**：推論改用 **`overlap=8`（8px Halo Overlap）**，多張實測證明拼貼接縫 **100% 徹底消失**。
2. **PixelShuffle 棋盤格與暗部偏綠（4-bit I/O 層敏感度）**：
   - **根因**：
     - 在 2× SR 中，`conv_near`（12ch 最近鄰殘差）與 `fusion`（PixelShuffle 前最後一層）直接輸出 RGB 像素，強壓 4-bit 可學習步長會產生 2×2 棋盤格。
     - 在 `PostNet v5-MS` 中，最後 `head`（`Conv 1×1: 12→4`，僅 **48 個權重**）直接預測 3 通道色彩偏移 $b_{\text{BGR}}$，壓成 4-bit 會使暗部出現偏綠色階。
   - **解法（標準 NPU 混合精度護欄 `W4A8 + W8IO`）**：主幹 24 層 Conv 全維持 **W4A8 Per-Channel**，僅將極微小的首尾 I/O 層（`conv_near, fusion.0, fusion.1` 或 Defog `head`）保持 **W8A8**（額外權重不到 `1 KB`），即可徹底消除棋盤格與色偏。

---

## 三、完整量化評測總表

### 1. `L8_deblur_denoise_sharp`（2× SR，`13,964` 參數 → 約 `7 KB` INT4 權重，20 張 DIV2K Val）

| 量化方案 | 推論 Overlap | Clean Val (Y-PSNR / SSIM) | Degraded Val (Y-PSNR / SSIM) | 視覺與拼貼狀態 |
| :--- | :---: | :---: | :---: | :--- |
| **FP32 Baseline** | `8` | `32.40 dB` / `0.9042` | `31.21 dB` / `0.8807` | 參考基準 |
| **Quark All-W4A8 PTQ** *(MinMax)* | `0` | `26.86 dB` / `0.8726` | `26.43 dB` / `0.8511` | ❌ 色偏 + 明顯拼貼線 |
| **Quark All-W4A8 QAT v1** *(1.5K, 鎖死 Observer)* | `0` | `31.91 dB` / `0.8895` | `30.86 dB` / `0.8621` | ⚠️ 殘留淡拼貼線 |
| **Quark All-W4A8 QAT v2** *(3K, 動態 Observer)* | `0` | `32.18 dB` / `0.8915` | `31.04 dB` / `0.8622` | ❌ 仍有十字拼貼線 |
| **Quark All-W4A8 QAT v2** *(3K, 動態 Observer)* | `8` | `32.26 dB` / `0.8944` | `31.10 dB` / `0.8652` | ✅ 零拼貼線，僅差 FP32 `-0.11 dB` |
| **Quark W4A8+W8IO QAT v2** *(3K, 動態 Observer)* | `8` | `32.64 dB` / `0.9006` | `31.42 dB` / `0.8716` | ✅ 零拼貼線，反超 FP32 `+0.21 dB` |
| **MQBench All-W4A8 MSE-PTQ** *(0 iter QAT)* | `8` | `30.81 dB` / `0.8844` | `29.92 dB` / `0.8614` | 純 PTQ 即勝 Quark MinMax `+3.95 dB` |
| **MQBench All-W4A8 LSQ-QAT** *(3K + QDrop)* | `8` | `27.79 dB` / `0.7225` | `27.19 dB` / `0.7019` | ⚠️ `conv_near/fusion` 4-bit 導致 2×2 棋盤格 |
| **MQBench W4A8+W8IO MSE-PTQ** *(0 iter QAT)* | `8` | `32.74 dB` / `0.8952` | `31.69 dB` / `0.8729` | 純 PTQ 即反超 FP32！ |
| **MQBench W4A8+W8IO LSQ-QAT 🏆** *(3K + QDrop)* | `8` | **`32.95 dB` / `0.9076`** | **`31.70 dB` / `0.8818`** | 🏆 **PSNR 與 SSIM 雙雙反超 FP32，零拼貼線、零棋盤格！** |

### 2. Urban100 全部 100 張高頻建築基準集評測（`L8 SR`，`overlap=8`）

| 量化方案 | Urban100 Y-PSNR (100 張平均) | Urban100 Y-SSIM (100 張平均) | 與 FP32 落差與視覺觀察 |
| :--- | :---: | :---: | :--- |
| **FP32 (`L8_deblur_denoise_sharp`)** | `27.31 dB` | `0.8529` | 參考基準 |
| **Quark `W4A8 + W8IO` QAT v2** | `27.39 dB` | `0.8475` | `+0.08 dB` / `-0.0054`（平坦藍天有極輕微 4-bit 顆粒感） |
| **MQBench-LSQ `W4A8 + W8IO` QAT 🏆** | **`27.68 dB`** | **`0.8566`** | 🏆 **`+0.37 dB` / `+0.0037`（PSNR & SSIM 雙雙反超 FP32，藍天滑順無噪點）** |

### 3. `PostNet v5-MS`（遊戲去霧頭，`3,412` 參數 → 約 `1.7 KB` INT4 權重，100 張 `Defog_Synth/val`）

| 量化方案 | `DAY_FOG` (40) | `NIGHT_MIST` (30) | `BATTLE_SMOKE` (15) | `CLEAR` 保底 (15) |
| :--- | :---: | :---: | :---: | :---: |
| **FP32 Baseline** | `18.74 dB` / `0.8562` | `22.37 dB` / `0.8592` | `20.38 dB` / `0.8715` | `30.64 dB` / `0.9756` |
| **Quark All-W4A8 PTQ** *(MinMax)* | `18.79 dB` / `0.8449` | `22.26 dB` / `0.8471` | `18.96 dB` / `0.8298` | `26.55 dB` / `0.9601` |
| **Quark All-W4A8 QAT v2** *(3K)* | `18.73 dB` / `0.8556` | `22.11 dB` / `0.8554` | `20.37 dB` / `0.8719` | `29.25 dB` / `0.9740` |
| **Quark W4A8+W8Head QAT** *(3K)* | `18.72 dB` / `0.8553` | `22.42 dB` / `0.8582` | **`20.45 dB` / `0.8738`** | **`29.34 dB` / `0.9728`** |
| **MQBench-LSQ All-W4A8 QAT 🏆** *(3K + QDrop)* | **`18.86 dB` / `0.8562`** | **`22.44 dB` / `0.8512`** | `20.39 dB` / `0.8706` | `29.28 dB` / `0.9728` |

> **原始數據 JSON**：[`metrics_quark_w4a8.json`](comparisons/quark_w4a8/metrics_quark_w4a8.json) ｜ [`metrics_quark_w4a8_v2_fix.json`](comparisons/quark_w4a8/metrics_quark_w4a8_v2_fix.json) ｜ [`metrics_mqbench_lsq_w4a8.json`](comparisons/quark_w4a8/metrics_mqbench_lsq_w4a8.json) ｜ [`metrics_urban100_w4a8.json`](comparisons/quark_w4a8/metrics_urban100_w4a8.json)

---

## 四、推薦實機部署工作流與視覺對比

```mermaid
flowchart LR
    FP32["FP32 訓練模型<br/>(L8 SR / PostNet v5-MS)"] --> MSE["MQBench Per-Channel MSE<br/>網格初始化 4-bit 步長"]
    MSE --> LSQ["MQBench LSQ+ & QDrop QAT<br/>(FP32 教師蒸餾, 3K iters)<br/>主幹 W4A8 + 首尾 W8A8"]
    LSQ --> QUARK["AMD Quark 0.11.2<br/>Freeze + export_onnx(uint4_int4_flag=True)"]
    QUARK --> NPU["無縫 Tile 部署<br/>(128×128 + 8px Halo Overlap)"]
```

### 1. 執行指令
```bash
# 1. AMD Quark 8a4w per-channel 基礎 PTQ / QAT 與 INT4 ONNX 匯出
PYTHONPATH=src /home/jason/anaconda3/envs/py310/bin/python src/quant_quark_w4a8.py --target all --qat_iters 1500

# 2. Quark W4A8 v2（overlap=8 無縫 + 動態 Observer 3K QAT + W4A8+W8IO 多圖實測）
PYTHONPATH=src /home/jason/anaconda3/envs/py310/bin/python src/eval_quark_w4a8_fix.py

# 3. MQBench-LSQ + Per-Channel MSE + QDrop 8a4w 實測
PYTHONPATH=src /home/jason/anaconda3/envs/py310/bin/python src/quant_mqbench_lsq_w4a8.py
```

### 2. 多圖視覺對比（刻意將 256px Tile 交界置於畫面中央壓測）
- **MQBench-LSQ 多圖對比（`FP32 | All-W4A8 | W4A8+W8IO | Clean GT`）**：
  - 企鵝白腹（`30.95 dB` vs FP32 `29.99 dB`）：[`mqbench_lsq_sr_0801_compare.png`](comparisons/quark_w4a8/mqbench_lsq_sr_0801_compare.png)
  - 藍天山景（`29.21 dB` vs FP32 `28.84 dB`）：[`mqbench_lsq_sr_0808_compare.png`](comparisons/quark_w4a8/mqbench_lsq_sr_0808_compare.png)
  - 石雕紋理（`32.85 dB` vs FP32 `32.67 dB`）：[`mqbench_lsq_sr_0816_compare.png`](comparisons/quark_w4a8/mqbench_lsq_sr_0816_compare.png)
- **Quark v2 `ov=0` vs `ov=8` 無縫消線多圖驗證（6 張 DIV2K Val）**：
  - [`multi_sr_0801_compare.png`](comparisons/quark_w4a8/multi_sr_0801_compare.png) ｜ [`multi_sr_0804_compare.png`](comparisons/quark_w4a8/multi_sr_0804_compare.png) ｜ [`multi_sr_0808_compare.png`](comparisons/quark_w4a8/multi_sr_0808_compare.png)
  - [`multi_sr_0812_compare.png`](comparisons/quark_w4a8/multi_sr_0812_compare.png) ｜ [`multi_sr_0816_compare.png`](comparisons/quark_w4a8/multi_sr_0816_compare.png) ｜ [`multi_sr_0820_compare.png`](comparisons/quark_w4a8/multi_sr_0820_compare.png)
- **Urban100 高頻建築 5 張經典對比（`FP32 | Quark W4A8+W8IO | MQBench-LSQ W4A8+W8IO | Clean GT`）**：
  - [`urban100_img_004_compare.png`](comparisons/quark_w4a8/urban100_img_004_compare.png)（地鐵密集孔洞 `26.73 dB`）｜ [`urban100_img_011_compare.png`](comparisons/quark_w4a8/urban100_img_011_compare.png) ｜ [`urban100_img_012_compare.png`](comparisons/quark_w4a8/urban100_img_012_compare.png)（摩天樓藍天 `25.43 dB`）
  - [`urban100_img_062_compare.png`](comparisons/quark_w4a8/urban100_img_062_compare.png)（紅雕塑＋玻璃幕牆 `24.47 dB`）｜ [`urban100_img_092_compare.png`](comparisons/quark_w4a8/urban100_img_092_compare.png)（極限黑白斜條百葉窗 `20.60 dB`）
- **PostNet v5-MS 四大去霧情境 4-bit 對比**：
  - [`multi_defog_day_fog_compare.png`](comparisons/quark_w4a8/multi_defog_day_fog_compare.png) ｜ [`multi_defog_night_mist_compare.png`](comparisons/quark_w4a8/multi_defog_night_mist_compare.png) ｜ [`multi_defog_battle_smoke_compare.png`](comparisons/quark_w4a8/multi_defog_battle_smoke_compare.png) ｜ [`multi_defog_clear_compare.png`](comparisons/quark_w4a8/multi_defog_clear_compare.png)
