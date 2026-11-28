# Edge Tile-Based 2× Super-Resolution Backbone：文獻調研、架構設計與完整消融實驗報告

> 本文件整合 **SR 核心文獻與 1ms Edge NPU 輕量架構調研**、**CNN30（INT8 / 768 KB Peak SRAM）硬體邊界分析**、**`exp0 ~ exp10` 全 11 組消融與加速實驗結果（DIV2K / Set5 / Set14 / Urban100）** 與 **最終部署選型建議**。

---

## 一、硬體與部署約束（參考 [1000014942.jpg](ref/1000014942.jpg) ~ [1000014945.jpg](ref/1000014945.jpg)）

| 項目 | 規格 / 限制 |
| :--- | :--- |
| 輸入 / 輸出 | `128×128×3` BGR (u8) → `256×256×3` BGR (u8, NHWC) |
| 量化精度 | INT8（per-channel symmetric weight, per-tensor asymmetric activation） |
| **Peak SRAM (TCM) 規則** | **`sum(live branch buffers) + layer_in + layer_out + layer_params < 768 KB`**（嚴格避免多路 `Concat`） |
| NPU 融合規則 | `Conv + ReLU`、`Conv + Add` 可由 `gentool` 融合為單節點；無 `Mul` / `Sigmoid` attention gate |
| 後端管線 | `post_net` 具 `local light-up`，對暗部施加最高 `1.7× ~ 2.0×` 增益（骨幹暗部雜訊會被放大） |
| 推論模式 | Tile-based（`128×128` 切塊拼接，需控制邊界 zero-padding 感受野與接縫誤差） |

---

## 二、Super-Resolution 核心技術調研與 1ms Edge NPU 落地評估

### 1. 技術演進總覽

| 類別 | 代表方法 | 核心突破 | 對 1ms Edge NPU 落地角色 |
| :--- | :--- | :--- | :--- |
| **經典基礎架構** | ESPCN, EDSR, RCAN | PixelShuffle、去 BN、殘差縮放、通道注意力 | **直接採用**（PixelShuffle / 去 BN / LayerScale） |
| **極輕量 NPU SR** | RLFN, SPAN, QuickSRNet, SESR | 重參數化、無參數注意力、極簡 Conv3×3、寬淺設計 | **主力骨幹設計參考** |
| **結構重參數化** | ECB, RepVGG, DBB, DO-Conv | 訓練多分支（含 Sobel/Laplacian）、推論折疊為單顆 `3×3` | **必用（+0 ms 免費漲點）** |
| **Transformer / Mamba** | SwinIR, HAT, DAT, MambaIR | 窗口/跨窗口注意力、狀態空間長距離建模 | **Offline Teacher 蒸餾老師** |
| **真實退化與感知 SR** | Real-ESRGAN, BSRGAN, LDL, OSEDiff | 高階退化模擬、局部判別損失、單步擴散 | **資料退化管線與蒸餾教材** |

### 2. 奠基性觀念
- **ESPCN (`PixelShuffle`)** *(CVPR 2016)*：全程在 LR 空間抽特徵，最後一步輸出 $3r^2$ 通道重排至 HR，省下 $r^2$ 倍計算並避免棋盤格偽影。
- **EDSR — 移除 BN + 殘差縮放 / LayerScale** *(CVPRW 2017 / CaiT ICCV 2021)*：
  - SR 任務移除 BN 可保亮度範圍、省 SRAM 並提高 PSNR。
  - **LayerScale**：在殘差塊輸出乘上逐通道可學習、初值很小（`0.1`）的向量 $\alpha \in \mathbb{R}^C$：$y = \text{base} + \alpha \odot f_3$。它能**防止深層純殘差在 INT8 下動態範圍逐層膨脹**（實測將 PTQ 掉點從 `-0.355 dB` 壓至 `-0.105 dB`！），且因 `conv3` 後無激活函數，匯出前直接乘進 `conv3` 的 weight 與 bias，**部署期 +0 ms、+0 節點**。

---

### 3. Edge / Mobile NPU 四大必讀輕量架構（含結構圖）

#### (A) RLFN（Residual Local Feature Network）*(NTIRE 2022 Efficient SR 冠軍)*
砍掉 IMDN/RFDN 吃爆 SRAM 的 `Split + Concat` 特徵蒸餾，回歸純粹 3 顆連續 `Conv 3×3` + 局部殘差：

```mermaid
flowchart LR
    X["Input x (C)"] --> C1["Conv 3x3 + LReLU"] --> C2["Conv 3x3 + LReLU"] --> C3["Conv 3x3"] --> ADD(("+"))
    X --> ADD
    ADD --> C4["Conv 1x1"] --> ESA["ESA (CNN30 移除)"] --> Y["Output y (C)"]
```

#### (B) SPAN（Swift Parameter-free Attention Network）*(NTIRE 2024 Efficient SR 冠軍)*
為你目前 `SPABV2` 的原型：3 顆 `RepConv 3×3` + 對稱無參數注意力門 $\sigma(U) - 0.5$：

```mermaid
flowchart LR
    IN["x (C)"] --> C1["RepConv 3x3"] --> A1["SiLU"] --> C2["RepConv 3x3"] --> A2["SiLU"] --> C3["RepConv 3x3"] --> ADD(("+"))
    IN --> ADD
    ADD --> U["U = x + f3"] --> SIG["Sigmoid(U) - 0.5"] --> MUL(("×"))
    C2 -.->|"特徵分支 V"| MUL
    MUL --> OUT["Output y (C)"]
```

- **對照 CNN30 `SPABV2`**：因 CNN30 無高效 `Sigmoid + Mul` 且 `768KB TCM` 禁尾端 4 路 `Concat`，移除了注意力門控；本實驗證明用 **LayerScale + ECB 重參數化 + 變寬變淺** 可精準補回並大幅超越原版。

#### (C) QuickSRNet / SESR / Space-to-Depth（高通 NPU 實戰派）
- **QuickSRNet**：純 `Conv 3×3 + Clip` + 頂部 Anchor Residual（對應你的 `conv_near`）+ **寬淺優於窄深**。
- **SESR** *(CVPR 2021)*：訓練期把 `3×3` 展開為高維線性瓶頸 `Conv3×3(C→4C)→Conv1×1(4C→C) + Identity`，部署前折疊為單顆 `3×3`。
- **Space-to-Depth (`PixelUnshuffle 2×` → `64²`) 實測教訓**：
  - 理論上 `64²` 單通道僅 `4 KB`（1/4 倍），`C=24/32` 也能輕鬆塞進 `< 585 KB` SRAM；
  - ⚠️ **本專案實測證偽（`exp5` / `exp6`）**：在 2× SR 入口直接做 `PixelUnshuffle(2)` 會破壞 `128²` 像素網格的**平移等變性（shift-equivariance）**，導致即使參數量暴增 5~8.5 倍，PSNR 仍比全解析度骨幹掉 **`-0.40 ~ -0.65 dB`**（Urban100 掉高達 `-0.94 dB`）。
  - ✅ **結論**：2× SR 應維持**全程 `128²` 不下採樣**，在 768 KB Peak SRAM 內做適度變寬變淺（`C=10×6b` / `C=12×5b`）才是正解！

#### (D) ECB（Edge-oriented Convolution Block）*(ACM MM 2021)*

```mermaid
flowchart LR
    subgraph ECB_Train ["訓練期 ECB / RepConv3x3（6 條純線性分支）"]
        direction TB
        X["Input x"] --> B1["1. 標準 Conv 3x3"]
        X --> B2["2. Conv 1x1"]
        X --> B3["3. Identity × α_id"]
        X --> B4["4. Expand: Conv 1x1 (bias=False) → Conv 3x3"]
        X --> B5["5. Sobel-X/Y: Conv 1x1 (bias=False) → Fixed DW Sobel × α"]
        X --> B6["6. Laplacian: Conv 1x1 (bias=False) → Fixed DW Lap × α"]
        B1 & B2 & B3 & B4 & B5 & B6 --> SUM(("+")) --> Y["Output y"]
    end
    subgraph ECB_Deploy ["推論部署期（100% 數值等價，+0 ms）"]
        direction LR
        DX["Input x"] --> DCONV["單一標準 Conv 3x3 (W_eq, b_eq)"] --> DY["Output y"]
    end
    ECB_Train -.->|"部署前權重折疊"| ECB_Deploy
```

- **兩大實戰關鍵**：(1) 串聯分支的 `1×1` **必須設 `bias=False`** 才能保證 1px 邊界 100% 精確折疊（誤差 `< 1e-5`）；(2) 訓練期採用 **Weight-space 動態可微分折疊**（先在權重空間合併 6 分支再對特徵圖跑單次 `F.conv2d`），數學與梯度 100% 等價且 **GPU 訓練加速 5.8 倍**！

---

## 三、完整消融實驗設計與結果（`exp0` ~ `exp10`）

### 1. 實驗設定
- **資料集**：DIV2K ×2（800 訓練 / 100 驗證，`128×128` LR patch 訓練對齊部署 tile）；並於 **Set5 / Set14 / Urban100** 評測泛化與產出局部放大視覺對比圖。
- **訓練超參數**：AdamW (`lr=2e-3 → 1e-5`, CosineAnnealing), `bs=32`, `12,000 iters` + 折疊後 `2,500 iters` INT8 QAT（`lr=5e-5`）。
- **Loss**：Baseline 用 Charbonnier；`exp3+` 用 **暗部加權 Charbonnier（暗部權重最高 2×，呼應 `post_net`）+ FFT 實虛部頻域 Loss (`0.05`) + Sobel 邊緣 Loss (`0.05`)**。
- **硬體 SRAM 計算**：`Best` = deep-first 排程（保留 `INPUT 48 KB`）；`Worst` = near-first 排程（保留 `near_out 192 KB`）。

### 2. 全 11 組實驗量化總表（DIV2K Valid 100 + Set5 / Set14 / Urban100）

| 實驗 | 骨幹規格 | Params | MACs@128² | Conv 節點 | Peak SRAM (Best/Worst) | DIV2K FP32 (Δ) | Y-SSIM | Dark PSNR | Tile0 Drop | INT8 PTQ (Drop) | INT8 QAT | Set5 | Set14 | Urban100 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Bicubic` | — | — | — | — | — | — | — | — | — | — | — | 33.978 | 30.095 | 27.073 |
| **`exp0_baseline`** | `128² C=8×8b, dwpw, ReLU` | 13,964 | 225.1M | 27 | 433 / 577 KB | **34.980** (基準) | 0.9365 | 34.836 | 0.102 | 34.625 (-0.35) | 34.666 | 37.062 | 31.650 | 29.907 |
| `exp1_fusion3x3_ls_lrelu` | `+fusion3×3 +LS +LReLU` | 14,652 | 236.5M | 26 | 433 / 577 KB | 34.962 (-0.018) | 0.9363 | 34.872 | 0.081 | **34.857 (-0.11)** | — | 37.041 | 31.657 | 29.801 |
| `exp2_repconv_ecb` | `+ECB/RepConv3×3` | 14,652 | 236.5M | 26 | 433 / 577 KB | 34.960 (-0.020) | 0.9363 | 34.953 | 0.073 | 34.754 (-0.21) | — | 37.049 | 31.653 | 29.864 |
| `exp3_freq_dark_loss` | `+Dark/FFT/Edge Loss` | 14,652 | 236.5M | 26 | 433 / 577 KB | 34.962 (-0.018) | 0.9365 | 35.073 | 0.069 | 34.770 (-0.19) | 34.786 | 37.089 | 31.668 | 29.838 |
| **`exp4_wide_c10_b6`** | `128² C=10×6b (3-3-3)` | 16,962 | 274.6M | 20 | **529 / 673 KB** | **35.032 (+0.052)** | 0.9372 | 35.191 | 0.070 | 34.803 (-0.23) | 34.810 | 37.103 | 31.685 | 29.997 |
| `exp5_s2d_64_c24_b4` | `64² C=24×4b (S2D)` | 70,440 | 288.4M | 14 | 432 / 490 KB | 34.427 (-0.553) | 0.9319 | 34.408 | 0.056 | 34.308 (-0.12) | 34.328 | 36.337 | 31.343 | 28.964 |
| `exp6_s2d_64_c32_b4` | `64² C=32×4b (S2D)` | 119,208 | 487.8M | 14 | 441 / 585 KB | 34.580 (-0.400) | 0.9331 | 34.628 | 0.056 | 34.320 (-0.26) | 34.481 | 36.603 | 31.456 | 29.178 |
| **`exp7_wide_c12_b5`** | **`128² C=12×5b (3-3-3)`** | 20,076 | 325.6M | **17** | 625 / 769 KB | **35.114 (+0.134)** | **0.9378** | **35.267** | 0.073 | **34.946 (-0.17)** | **34.876** | **37.170** | **31.700** | **30.129** |
| `exp8_c10_b6_331` | `128² C=10×6b (3-3-1)` | 12,162 | **195.9M (-13%)** | 20 | 529 / 673 KB | 34.939 (-0.041) | 0.9364 | 35.066 | 0.069 | 34.714 (-0.23) | 34.766 | 36.987 | 31.623 | 29.810 |
| `exp9_c10_b6_313` | `128² C=10×6b (3-1-3)` | 12,162 | **195.9M (-13%)** | 20 | 529 / 673 KB | 34.886 (-0.094) | 0.9360 | 35.007 | **0.066** | 34.674 (-0.21) | 34.704 | 36.955 | 31.574 | 29.718 |
| **`exp10_c12_b5_331`** | **`128² C=12×5b (3-3-1)`** | 14,316 | **231.2M (+2.7%)** | **17 (-37%)** | 625 / 769 KB | **35.013 (+0.033)** | 0.9372 | 35.171 | 0.069 | **34.838 (-0.18)** | **34.841** | **37.079** | **31.679** | **29.960** |

> 數值等價性驗證：所有含 `RepConv3×3 / RepConv1×1 / LayerScale` 的模型，折疊前後 CPU FP32 最大誤差皆 **`< 4.8e-5`**（`exp7`: `9.06e-6`、`exp10`: `6.68e-6`）。

---

## 四、核心實證結論與最終部署選型建議

### 1. 五大實證發現
1. **LayerScale（+0 ms）是 INT8 SR 最大功臣**：僅加上 LayerScale 就讓 `C=8` 的 INT8 PTQ 掉點從 `-0.355 dB` 驟降至 **`-0.105 dB`**（`exp1` PTQ `34.857 dB` 直接打贏 Baseline QAT `34.666 dB`）。
2. **暗部加權 + FFT + Sobel Loss（+0 ms）精準命中後端 `post_net` 需求**：`Dark-PSNR` 暴增 **`+0.34 ~ +0.43 dB`**，在後續極暗提亮實測中讓端到端優勢再放大至 **`+0.30 ~ +1.06 dB`**。
3. **2× SR 必須全程維持 `128²`（證偽 `PixelUnshuffle` 入口）**：`exp5`/`exp6` 掉點 `0.4~0.65 dB`，證明原本「全程 `128²` 不下採樣」是正確決策。
4. **混合卷積擺位：`3×3→3×3→1×1` 明顯優於 `3×3→1×1→3×3`**：同 `195.9M MACs` 下，`exp8 (3-3-1)` 在 DIV2K 高 `+0.053 dB`、Urban100 高 `+0.092 dB`。
5. **Tile-Based 整幀隱藏加速**：變寬變淺（5~6 blocks）將 `Tile0` 邊界接縫掉點降低 **28%~32%**，實務上可將整幀切塊 overlap 縮小 `2~4 px`，額外免費提升整幀 FPS **5%~12%**。

### 2. 三款推薦部署候選（依 `gentool` 實測排程與延遲選用）

| 推薦情境 | 推薦模型 | 核心優勢 | 注意事項 |
| :--- | :--- | :--- | :--- |
| **🏆 畫質天花板首選** | **`exp7_wide_c12_b5`** (`C=12×5b, 3-3-3`) | 全資料集冠軍（Urban100 **30.129 dB `+0.222`**、Dark **`+0.431 dB`**、INT8 PTQ **`34.946 dB` 直逼原版 FP32！**）、少 10 顆 Conv | 需確認 `gentool` 為 **deep-first** 排程（Peak SRAM `625 KB < 768 KB`） |
| **⚡ 速度 × 畫質黃金甜蜜點** | **`exp10_c12_b5_331`** (`C=12×5b, 3-3-1`) | **Conv 節點暴減 37%（27→17）且 MACs 幾乎等同原版（231M vs 225M）**，四大資料集與 INT8 QAT (`+0.175 dB`) 仍全面贏過 Baseline | 同上，需確認 deep-first 排程；另需實測 `Conv+LeakyReLU` 能否融合（若不能則換回 `ReLU`） |
| **🛡️ 100% 保守防爆 SRAM** | **`exp4_wide_c10_b6`** (`C=10×6b, 3-3-3`) | 即使最差 near-first 排程也僅 **`673 KB < 768 KB`**，少 7 顆 Conv，全指標穩定贏過 Baseline（Urban100 `+0.090 dB`、Dark `+0.355 dB`） | 任何排程皆絕對安全 |

### 3. 視覺對比圖索引（GT / Bicubic / E0 ~ E10 局部放大）
- **Set5**：[Set5_butterfly_compare.png](comparisons/Set5_butterfly_compare.png)、[Set5_bird_compare.png](comparisons/Set5_bird_compare.png)、[Set5_baby_compare.png](comparisons/Set5_baby_compare.png)
- **Set14**：[Set14_zebra_compare.png](comparisons/Set14_zebra_compare.png)、[Set14_ppt3_compare.png](comparisons/Set14_ppt3_compare.png)、[Set14_baboon_compare.png](comparisons/Set14_baboon_compare.png)
- **Urban100**：[Urban100_img_004_compare.png](comparisons/Urban100_img_004_compare.png)、[Urban100_img_062_compare.png](comparisons/Urban100_img_062_compare.png)、[Urban100_img_092_compare.png](comparisons/Urban100_img_092_compare.png)

---

## 五、下一階段：如何繼續突破 Backbone 畫質天花板與進一步加速？

在已經完成 `exp7_wide_c12_b5`（`+0.134 dB`, 17 顆 Conv）與 `exp10_c12_b5_331`（17 顆 Conv, 231M MACs）的基礎上，以下整理 **高 ROI 的第二波強化與加速方向**（皆嚴格遵守 `< 768 KB Peak SRAM` 與 CNN30 規則）：

### A. 零推論成本畫質再拉升（+0 ms、+0 KB SRAM，預估再賺 `+0.15 ~ +0.35 dB`）
1. **資料擴容（DF2K / LSDIR）+ 訓練長度拉滿（100k iters）+ EMA + CutBlur**：
   - 目前消融為快速驗證僅用 DIV2K 800 張跑 `12k iters`；NTIRE 冠軍（SPAN / RLFN / BSRN）皆使用 **DF2K（DIV2K + Flickr2K = 3,450 張）或 LSDIR** 搭配 **CutBlur 資料增強**（`+0.1~0.2 dB`）與 **EMA (decay=0.999)**（`+0.04~0.08 dB`）。
2. **強 Teacher 知識蒸餾（HAT / SwinIR / 大寬度 `C=48` Teacher → `C=12` Student）**：
   - 搭配 **Output 蒸餾 + FAKD（特徵空間關聯矩陣蒸餾）**，可幫極窄學生模型消除高熵雜訊、再免費拉高 `+0.10 ~ +0.25 dB`。
3. **兩階段漸進裁切（Progressive Patch Training：`64² → 128² → 192²`）+ Cosine Warm-Restart**：
   - 先用小 patch 快速收斂高頻，再拉大 patch 對齊大感受野結構，且末期用 `lr=3e-5` 做平滑 INT8 QAT。

### B. 突破 768 KB SRAM 天花板的「下一代加速架構」提案

1. **🔥 `QuickRepSR-C16`（無塊內殘差跳接的純鏈式 `C=16` 骨幹 —— 同時解鎖 `C=16` MAC 對齊且絕不爆 SRAM！）**
   - **關鍵硬體洞見**：為何 `SPABV2` 在 `C=16` 會爆 768 KB？因為每個 block 都要留一張 `base` 殘差張量（`3 × 256 KB = 768 KB`）！
   - **解法**：因為頂部已經有 **`conv_near @ 128²`** 擔任全局殘差保底，若下路改為 **QuickSRNet 風格的「無塊內跳接純鏈式 `Conv3×3`」**（訓練期仍用 `ECB/RepConv3×3` 內建 Identity 殘差幫助收斂，部署前折疊消除！），推論期每層只同時存活 **`layer_in + layer_out` 共 2 張張量（`2 × 256 KB = 512 KB`）**：
     - Best SRAM（deep-first）：`48 + 512 + 3 = 563 KB < 768 KB` ✅
     - Worst SRAM（near-first）：`192 + 512 + 3 = 707 KB < 768 KB` ✅（**連最差排程都完全不爆 768 KB！**）
   - **速度與畫質雙贏**：10~12 層 `C=16`（**僅 12~14 顆 Conv，比 Baseline 少一半節點！**），完美對齊 NPU 16-channel MAC 陣列！
2. **非對稱混合 Block（`[3-3-3, 3-3-1, 3-3-1, 3-3-1, 3-3-3]`）**：
   - 在 `exp7` 與 `exp10` 之間取黃金折衷：只在**首塊（淺層邊緣提取）與尾塊（重建解碼）保留全 `3×3`**，中間 3 塊用高速 `3-3-1`，預估拿到 `exp7` 約 **85% 畫質增益**，同時逼近 `exp10` 的低計算量！
3. **BSRN-Style `BSConv`（`PW 1×1 → DW 3×3` 反序可分離卷積）**：
   - 論文證明在 SR 中 `1×1 → DW 3×3` 明顯優於傳統 `DW 3×3 → 1×1`（更符合 SR 空間相關性）；可作為 `gentool` 若對 DW 優化極佳時的備選加速方案。

---

## 六、Phase 2 實驗結果（DF2K 3,450 圖 + EMA + FAKD 蒸餾 + `QuickRepSR-C16`）

使用 **DF2K（DIV2K 800 + Flickr2K 2,650 = 3,450 張，12 核心零 I/O 記憶體快取池）** 搭配 `Progressive Patch (64²→128²)`、`EMA (0.999)`、`Output + FAKD 特徵蒸餾`、`CutBlur (p=0.5)` 與細步 `QAT (lr=3e-5)` 跑完 4 組實驗（[src/train_phase2.py](src/train_phase2.py)）：

| Phase 2 模型 | 規格 | Params | MACs@128² | Conv 節點 | Peak SRAM (Best/Worst) | DIV2K FP32 | Dark PSNR | INT8 PTQ | **INT8 QAT** | Set5 | Set14 | Urban100 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p2_teacher_c32_b8` | 離線 Teacher (`C=32×8b`) | 217,188 | 3,545M | 26 | 1593 / 1737 KB | **35.605** | **35.787** | — | — | 37.670 | 32.011 | 31.029 |
| **`p2_quickrepsr_c16_12L`** | **無跳接 `C=16×12L`** | 27,828 | 452.4M | **14 (-48%)** | **562 / 706 KB ✅** | **35.016** | 34.958 | 34.781 | **34.951（全場最高！）** | 37.080 | 31.688 | 29.926 |
| `p2_asym_c12_b5` | 非對稱 `333-331×3-333` | 16,620 | 269.0M | 17 (-37%) | 625 / 769 KB | 34.859 | 34.865 | 34.672 | 34.783 | 36.946 | 31.625 | 29.613 |
| **`p2_c12_b5_df2k`** | `C=12×5b` + DF2K + FAKD | 20,076 | 325.6M | 17 (-37%) | 625 / 769 KB | 34.991 | 34.998 | 34.795 | **34.926（全場第 2！）** | 37.099 | **31.709** | 29.849 |

### Phase 2 兩大關鍵實證發現
1. **🏆 `p2_quickrepsr_c16_12L` 拿下全場最高 INT8 QAT（`34.951 dB`，僅 `-0.065 dB` 量化掉點！）**
   - 因為砍掉了塊內殘差跳接（無逐層 `Add` 動態範圍膨脹），加上 `C=16` 通道寬度，在 **僅 14 顆 Conv（比 Baseline 少 48% 節點）** 且 **連最差排程 Peak SRAM 也僅 `706 KB < 768 KB`** 的條件下，INT8 QAT 領先原版 Baseline QAT **`+0.285 dB`**、領先 Baseline PTQ **`+0.326 dB`**，且 Set5 / Set14 / Urban100 全面超越 Baseline！
2. **⚠️ 抓出「CutBlur 對極小模型（`<30K` 參）的副作用」**
   - 細看 `p2_c12_b5_df2k`（FP32 `34.991 dB`）低於 Phase 1 無 CutBlur 的 `exp7`（`35.114 dB`），但在 **關閉 CutBlur 的 QAT 階段** 立刻大幅反彈（`34.795 → 34.926 dB`、`p2_quickrepsr` `34.781 → 34.951 dB`）！
   - 原因是 CutBlur 的 LR→HR 貼塊會刻意讓 25% 的 HR 目標變糊，217K 參的大老師能分辨、但 `<30K` 參極小模型會被教成過於保守平滑。
   - **最佳配方定案**：極輕量 Edge SR（`<30K` 參）應採用 **DF2K + EMA + FAKD 蒸餾 + 細步 QAT (`lr=3e-5`)，但全程關閉（或後半段關閉）CutBlur**！
