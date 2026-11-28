# Edge Tile-Based PostNet（Local Light-Up / Light-Down & Global Tone）：文獻調研、實作驗證與加速實驗報告

> 本文件整合 **曝光校正 / Light-Up & Light-Down 主流方法調研**、**Tile-Based (`128×128`) 局部視野解耦設計**、**`LocalEnhance PostNet` 雙向蒸餾與極暗高細節實測**、**`256²×3` Global Tone 鏈無損加速驗證**，以及 **納入 MSEC / LCDP / SICE 的後續對比實驗規劃**。

---

## 一、曝光校正與 Light-Up / Light-Down 五大主流方法調研

### 1. 像素級曲線估計（Curve-Based）：Zero-DCE / Zero-DCE++ / CUDI
- **核心公式**：透過迭代二次曲線彎曲亮度，天然保色彩順序與 `[0, 1]` 範圍：
  $$I_{n+1}(x) = I_n(x) + A_n(x) \cdot I_n(x)\bigl(1 - I_n(x)\bigr), \quad A_n \in [-1, 1]$$
  - $A > 0$：提亮暗部（Light-Up）；$A < 0$：壓暗高光（Light-Down）。
  - 你的 `GlobalToneChain` 即採用此式（`a = (1 - γ) * 1.5`，迭代 2 次）。
- **Zero-DCE / Zero-DCE++** *(CVPR 2020 / TPAMI 2021)*：免配對 GT，靠 4 項 Zero-Reference Loss（空間一致性、固定均值曝光控制 `E=0.6`、色彩恆常、照度平滑）訓練；缺點是固定均值容易把純黑夜景拉灰。
- **CUDI** *(Controllable Curve)*：加入使用者可調強度條件（對應你的 `post_params[4] = [γ, sat, contrast, local]`）。

### 2. Retinex 照度-反射分解：RetinexNet / KinD / SCI / Retinexformer
- **核心公式**：將影像拆為平滑照度 $L$ 與紋理反射 $R$：$I = R \odot L \Rightarrow \hat{I} = I \odot (\hat{L}/L)$。
- **與你 `post_net` v3 的對應**：你的 117 參 `LocalGainHead` 預測平滑增益表 $g$ 並強制經過 `Pad(edge) + AvgPool 5×5` 低通護欄（避免把紋理塞進增益表抹平細節），本質上就是**極致硬體化的 Retinex 增益估計（$g \approx \hat{L}/L$）**。

### 3. 雙向與局部非均勻光照校正：MSEC / LCDPNet / FECNet
- **MSEC** *(CVPR 2021)*：拉普拉斯金字塔由粗到細校正 5 檔位曝光（同時提供 **17,675 訓練 / 5,905 測試** 大規模成對資料集）。
- **LCDPNet** *(ECCV 2022)*：專攻**同張圖同時存在死黑暗部＋過曝高光（逆光 HDR）**，雙向照度分支＋局部色彩分佈先驗（提供 **~1,733 對** 非均勻光照資料集）。
- **FECNet** *(ECCV 2022)*：在傅立葉域修正振幅（曝光）並保留相位（結構）。
- **定位**：這些模型太重且依賴全域視野，無法直接進 1ms Tile NPU，但**最適合作為訓練資料與 Offline Teacher**。

### 4. 即時 Tone Mapping：HDRNet (Bilateral Grid) / 3D-LUT / SepLUT
- **HDRNet**：低解析預測 3D 雙邊網格仿射係數再切片至全解析，無跨邊界光暈。
- **3D-LUT / SepLUT**：超高速全域調色，但純 3D-LUT 缺乏空間局部適應力。

### 5. 方法與「Tile-Based `128×128` NPU」適用矩陣

| 方法家族 | Light-Up | Light-Down | 同圖逆光局部適應 | 適合 `128×128` Tile NPU | 關鍵風險（Tile 場景） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Zero-DCE / CUDI | ✅ | ✅ | ⚠️ 偏全域 | ✅（去全域 pooling） | 易把純黑拉灰；跨 tile 基準不一致 |
| Retinex / SCI | ✅ | ⚠️ 弱 | ✅ | ✅（純局部卷積） | 需低通護欄防紋理被吃掉 |
| MSEC / LCDP / FECNet | ✅ | ✅ | ✅ 強 | ❌（重且需全域） | **最適合當資料集與 Offline Teacher** |
| **本專案 `LocalEnhance PostNet` (117 參)** | **✅** | **✅ (`0.75~1.70`)** | **✅** | **✅ 100% 原生適配 CNN30** | 需搭配「CPU 全域 `γ` × NPU 局部 `h`」解耦 |

---

## 二、Tile-Based 黃金解耦架構（解決「只能看到 Local 資訊」）

```mermaid
flowchart LR
    subgraph Offline ["訓練階段：全域一致教材（杜絕 Tile 接縫）"]
        direction TB
        FULL["完整大圖 (MSEC / LCDP / SICE / 暗場遊戲圖)"] --> GT["全圖 GT 或 全圖 Guided Filter 老師"]
        GT --> CROP["同步裁切 128² LR Tile + 256² Target Tile"]
    end
    subgraph Runtime ["部署階段：Host 全域 × NPU 局部解耦"]
        direction TB
        CPU["Host CPU (看上一幀縮圖, <0.05ms)"] -->|"全幀 576 tiles 共用 post_params[γ,sat,con,local]"| NPU["NPU 128² Tile: GlobalTone + 117參 LocalGainHead"]
        NPU -->|"Pad(edge) + AvgPool 5x5 + Nearest 2x"| OUT["256² 零接縫輸出"]
    end
    Offline -.->|"蒸餾 / 監督訓練 117 參小頭"| Runtime
```

- **絕對鐵則**：`LocalGainHead` 不可使用任何 Tile 內部的 `Global Pooling / InstanceNorm`（否則相鄰 tile 亮度接縫會變成明顯棋盤格）；且老師公式（Guided Filter）或 GT 必須在**完整大圖**算完後再同步裁切 tile 餵給學生。

---

## 三、`LocalEnhance PostNet` 實作與實驗結果（[src/post_net.py](src/post_net.py)、[src/train_postnet.py](src/train_postnet.py)）

完整復現 [1000014943.jpg](ref/1000014943.jpg) ~ [1000014945.jpg](ref/1000014945.jpg) 的 **124 參架構**（`luma_conv 3` + `local_s 112` + `local_g 5` + `post_params 4`），含 v2 老師規則（`平暗不拉` + `防爆白 cap`）與 v3 護欄（`Pad(replicate) + AvgPool 5×5`，已驗證角落增益無 `0.57×` 暗框）。

### 1. Baseline Head (`std256`) vs 加速版 (`fast128`) 老師蒸餾對比（DIV2K Valid 100，`local=0.5`）

| Local Head 版本 | `local_s` 結構與輸入 | 參數量 | PSNR vs Teacher | Gain MAE |
| :--- | :--- | ---: | ---: | ---: |
| `std256`（Baseline Head v3） | `Conv 3×3 s2 (3→4)` 讀 `256²×3` (`y0`, 192 KB) | 117 | 31.43 dB | 0.0791 |
| `fast128`（B.2 加速版 v3） | `Conv 3×3 s1 (3→4)` 直讀 `128²×3` (`LR`, 48 KB) | 117 | 31.48 dB (+0.05) | 0.0782 |
| **`v4_dark_hump` (`fast128 + ReLU`)** | **`Conv 3×3 s1 + ReLU` 融合 (`gain ∈ [0.75, 2.20]` + 暗場增強)** | **117 (+0 ms)** | **32.06 dB (+0.63)** | **0.0775** |

> **Sniper Elite 實機夜戰截圖驗證（`local=0.7`, `g1/s1/c1`）**：

| 測試截圖 | 版本 | `meanY` | 爆白率 `clip` | 視覺觀感重點 | 對比圖連結 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **圖 1（狙擊鏡暗部敵兵）** | `y0`（原 SR） | 0.163 | 0.00% | 暗部敵兵與沙包偏暗 | [test1_sr_compare.png](comparisons/user_test/test1_Screenshot_from_2026-11-28_21-28-08_sr_compare.png) |
| | `v3`（線性, `max 1.70`） | 0.244 | 0.00% | 暗部開始可見，路燈不爆白 | [test1_postnet_grid.png](comparisons/user_test/test1_Screenshot_from_2026-11-28_21-28-08_postnet_grid.png) |
| | **`v4`（`ReLU`, `max 2.20`）** | **0.308** | **0.01%** | **暗部敵兵/木塔/沙包極度清晰，路燈柔和、黑框維持深黑** | [test1_v3_vs_v4.png](comparisons/user_test/test1_Screenshot_from_2026-11-28_21-28-08_v3_vs_v4.png) ｜ [1080p 大圖](comparisons/user_test/test1_Screenshot_from_2026-11-28_21-28-08_v4_local07_preview.png) |
| **圖 2（極暗夜城與敵兵）** | `y0`（原 SR） | 0.064 | 0.10% | 街道與敵兵幾乎隱沒於黑暗 | [test2_sr_compare.png](comparisons/user_test/test2_Screenshot_from_2026-11-28_21-29-22_sr_compare.png) |
| | `v3`（線性, `max 1.70`） | 0.104 | 0.17% | 全圖頂到 `1.70` 上限，仍偏暗 | [test2_postnet_grid.png](comparisons/user_test/test2_Screenshot_from_2026-11-28_21-29-22_postnet_grid.png) |
| | **`v4`（`ReLU`, `max 2.20`）** | **0.135** | **0.91%** | **巡邏敵兵/樹叢/建築外牆清晰辨識，亮窗與 `x4` HUD 乾淨銳利** | [test2_v3_vs_v4.png](comparisons/user_test/test2_Screenshot_from_2026-11-28_21-29-22_v3_vs_v4.png) ｜ [1080p 大圖](comparisons/user_test/test2_Screenshot_from_2026-11-28_21-29-22_v4_local07_preview.png) |

#### PostNet v4 設計與調參備忘
1. **為何加 `ReLU`（+0 參、+0 ms）**：`local_s` 與 `local_g` 中間插入可由 `gentool` 單節點融合的 `ReLU`，打破純線性單調限制，DIV2K 老師擬合直接提升 **`+0.58 dB`（`31.48 → 32.06 dB`）**。
2. **為何調整 `gain_max` 而非硬拉 `local`**：`local` 是斜率倍率（訓練抽樣 `[0, 0.7~0.8]`），在 `gain_max=1.70` 鎖死下硬拉 `local=1.5~2.0` 只會導致亮暗交界撞牆產生 halo；拉高 `gain_max=2.20` 搭配暗場增強才是正確提亮解。
3. **極暗灰邊（`Y ≈ 0.015`）微調旋鈕**：若遇到壓縮成微灰的黑邊想強制壓回 `1.0×`，可將訓練時 `loss_gain` 權重由 `0.1` 提高至 `0.5 ~ 1.0`（補足純黑處 `loss_pix` 梯度為 0 的效應）。
4. **`GlobalToneChain` 已同步合併 `OptA_Algebraic`**（[src/post_net.py](src/post_net.py#L29-L48)），4 個推論參數 `[γ, sat, contrast, local]` 全數支援即時 `換參不換模型` 且省 `34.8%` `256²×3` I/O。

### 2. 極暗高細節場景端到端評測（SR + LocalEnhance PostNet，`local=0.7`）

- **`NaturalDark`（N=8）**：DIV2K 最暗且邊緣密集的真實夜拍（如星空星軌 `meanY=0.189`）。
- **`ExtremeDark_u8`（N=10）**：高細節紋理壓暗至 **`meanY ≈ 0.06~0.10`** + 8-bit `u8` 量化（模擬暗場遊戲 `dark1080_810`）。
- **`RCret`（細節保留率）**：$\mathbb{E}[|\nabla \hat{Y}|] / \mathbb{E}[|\nabla Y_{\text{ref}}|]$，越接近 `1.0` 越好（過低=抹平、過高=振鈴/炸雜訊）。

| 管線組合（SR + Local Head） | NaturalDark `y0` | NaturalDark **提亮後 PSNR (SSIM)** | NaturalDark `RCret` | ExtremeDark `y0` | ExtremeDark **提亮後 PSNR (SSIM)** | ExtremeDark `RCret` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Bicubic + fast128` | 27.946 | 25.502 (0.8363) | 0.5909 | 34.755 | 30.566 (0.8698) | 0.5530 |
| `E0_base + std256`（原版基準） | 30.061 | 27.637 (0.8928) | 0.7485 | 36.638 | 32.431 (0.9139) | 0.7310 |
| `E4_c10 + fast128` | 30.172 | 27.784 (0.8962) | 0.7522 | 36.711 | 32.532 (0.9160) | **0.7358** |
| `E7_c12 + std256` | 30.306 | 27.901 (0.8972) | 0.7539 | 36.914 | 32.701 (0.9184) | 0.7286 |
| **`E7_c12 + fast128`**（最佳） | **30.306** | **27.915 (0.8973)** | **0.7545** | **36.914** | **32.730 (0.9186)** | 0.7323 |
| **`E10_c12_331 + fast128`** | 30.206 | 27.816 (0.8962) | 0.7507 | 36.665 | 32.482 (0.9149) | 0.7287 |

- **極暗場景差距擴大**：`E7_c12 + fast128` 較原版在 `NaturalDark` 高 **`+0.278 dB`**（星軌單張 **`+1.06 dB`**）、在 `ExtremeDark_u8` 高 **`+0.299 dB`**（極暗金屬網孔單張 **`+0.46 dB`**），且 **`fast128` 在所有場景皆略勝 `std256`**！

---

## 四、PostNet 兩大加速方向精算與實測

### 1. Local Head 加速：`fast128` vs `std256`
- `local_s` 輸入從 `256²×3 (192 KB, s=2)` 降為 `128²×3 (48 KB, s=1)`：**輸入頻寬省 75%、總 I/O 省 56.3%**，消除跨步存取。
- `local_s` 本身預估快 **1.6× ~ 2.0×**，在 `head→h`（佔全圖 `2.8% ≈ 50.5 us`）中省約 **`15 ~ 22 us`**（佔全圖 ~`1.0%~1.3%`，且畫質反而略升，零代價必換）。

### 2. Global Tone 鏈加速（[1000014943.jpg](ref/1000014943.jpg) 上方橘框，佔全圖 ~`20%~22% ≈ 360–400 us`，真正的大礦區！）

原版 15 個算子全跑在 `256²×3 (192 KB)` 上（每 tile 讀寫 **`~2,944 KB`**）。透過 [src/eval_global_tone_opt.py](src/eval_global_tone_opt.py) 在 20 張 DIV2K × 4 組參數預設上實測 4 種優化：

| 優化方案 | 數學核心 | `256²` 算子數 | 每 Tile I/O (省幅) | 與原版 PSNR | 平均 `u8` 誤差 | GPU 速度 | 保留 `換參不換模型` |
| :--- | :--- | :---: | :---: | ---: | ---: | :---: | :---: |
| `Baseline`（原版橘框） | `x/255 → γ×2 → clamp → luma → sat → contrast` | 15 | 2,944 KB | 基準 | 0 | 1.00× | ✅ |
| **`OptA_Algebraic`** | 吸收 `x/255` + 代數合併 $k_1 y + (k_2 L + k_3)$ | **10 (-33%)** | **1,920 KB (-34.8%)** | **100.00 dB** | **0.0000** | **1.21×** | **✅（零硬體門檻，立刻可上）** |
| `OptB_1Iter_Alg` | `OptA` + 1 次迭代近似 `γ×2` | 7 (-53%) | 1,344 KB (-54.3%) | 42.19 dB | 2.0449 | 1.74× | ✅（近似解） |
| **`OptC1_LUT_Alg`** | **1D 256-entry LUT** (`γ×2`) + `OptA` | **4 (-73%)** | **832 KB (-71.7%)** | **100.00 dB** | **0.0000** | **1.87×** | **✅（需 CNN30 1D LUT）** |
| **`OptC2_LUT_1x1`** | **1D LUT** + 單顆 **`Conv 1×1 (3→3)`** 色彩矩陣 | **2 (-87%)** | **576 KB (-80.4%)** | **100.00 dB** | **0.0000** | **1.83×** | 需 Host 更新 12 floats 權重 |

> **預估 CNN30 整圖效益**：`OptA_Algebraic` 無須特殊算子即可立刻省 34.8% `256²×3` 頻寬；若 CNN30 支援 1D LUT，`OptC1/OptC2` 可將 15 算子壓到 **2~4 節點**，預估砍掉 **`~220–300 us`（全圖直接快 12% ~ 16%）**！

---

## 五、後續實驗方向：納入 MSEC / LCDP / SICE 與 `LocalEnhance PostNet` Baseline 對比

以現有 117 參 **`LocalEnhance PostNet`（Guided Filter 老師蒸餾）** 作為 **Baseline (`P0`)**，後續統一在凍結冠軍骨幹（`exp7` / `exp10`）下進行四組對比：

| 實驗組 | 訓練資料與監督訊號 | 比較目的 |
| :--- | :--- | :--- |
| **P0 (`LocalEnhance PostNet` Baseline)** | Guided Filter 老師公式（v2 規則 + v3 低通） | 現有交付基準線 |
| **P1 (Paired on MSEC / LCDP / SICE)** | **MSEC + LCDP + SICE** 全圖 GT 同步切 Tile 監督 | 驗證真實多曝光/逆光 HDR GT 是否優於人工老師公式 |
| **P2 (Hybrid Distillation)** | MSEC / LCDP / SICE 成對 GT + 老師端 `平暗不拉` / `防爆白` 正則化 | 兼顧真實色彩自然度與暗場防發灰 |
| **P3 (Head 結構對比)** | 同 `≤200` 參預算下，對比 **局部 Zero-DCE/CUDI 曲線頭** vs 乘性 `LocalGainHead` (`fast128`) | 驗證二次曲線（天然不爆白）vs 線性乘性增益 |

**專屬評測指標**：(1) MSEC/LCDP/SICE 上之 PSNR / SSIM / CIELAB Delta-E 色差；(2) `128×128` Tile-Seam 亮度接縫 MAE；(3) 爆白率（`max(RGB) ≥ 254`）；(4) 純黑抬升度（`Y < 0.05` 平坦區發灰增量）；(5) 細節保留率 `RCret`。

---

## 六、視覺對比圖索引
- **雙向增益熱圖（黃=提亮、藍=壓暗）**：[postnet_bidirectional_fast128_0801.png](comparisons/postnet/postnet_bidirectional_fast128_0801.png)、[postnet_bidirectional_fast128_0802.png](comparisons/postnet/postnet_bidirectional_fast128_0802.png)、[postnet_bidirectional_fast128_0803.png](comparisons/postnet/postnet_bidirectional_fast128_0803.png)
- **極暗 `u8` 高細節提亮**：[ExtremeDark_u8_Urban_004_dark_compare.png](comparisons/dark_detail/ExtremeDark_u8_Urban_004_dark_compare.png)、[ExtremeDark_u8_Urban_011_dark_compare.png](comparisons/dark_detail/ExtremeDark_u8_Urban_011_dark_compare.png)、[ExtremeDark_u8_Urban_024_dark_compare.png](comparisons/dark_detail/ExtremeDark_u8_Urban_024_dark_compare.png)、[ExtremeDark_u8_Urban_062_dark_compare.png](comparisons/dark_detail/ExtremeDark_u8_Urban_062_dark_compare.png)
- **真實暗景高細節提亮**：[NaturalDark_DIV2K_0828_dark_compare.png](comparisons/dark_detail/NaturalDark_DIV2K_0828_dark_compare.png)、[NaturalDark_DIV2K_0876_dark_compare.png](comparisons/dark_detail/NaturalDark_DIV2K_0876_dark_compare.png)、[NaturalDark_DIV2K_0897_dark_compare.png](comparisons/dark_detail/NaturalDark_DIV2K_0897_dark_compare.png)

---

## 七、實機測試影片參考（YouTube，後續暗場 / 動態評測用）

- https://www.youtube.com/watch?v=M3Ov-eobVbo
- https://www.youtube.com/watch?v=VC7hI_Oo3tg
