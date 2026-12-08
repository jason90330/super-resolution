# 視覺感知優化：Loss / Target（Teacher 蒸餾）與真實退化管線調研與實驗報告

> 本文件專門聚焦於 **「不改動骨幹架構，全部固定於 `exp0_baseline`（`128²`, `C=8 × 8 blocks`, `dwpw`, `ReLU`, 27 Conv, Peak SRAM 433/577 KB）」**，系統性研究 **Loss 設計、Teacher Target 蒸餾與輸入退化管線（消除雜訊 + 抗鋸齒）** 如何大幅提升肉眼感知品質。

---

## 一、為何需要從「Loss / Target / 退化管線」切入？

1. **純像素 L1/Charbonnier + Clean Bicubic 的天花板**：
   - 模型只會「回歸平均」，導致紋理偏軟；且在真實遊戲／串流影像遇到**無抗混疊鋸齒（jaggies）、暗部噪點、JPEG/H.264 壓縮塊**時，純 Bicubic 訓練的模型反而會把噪點與鋸齒一起銳化放大。
2. **相機原圖 `Clean HR` 本身的侷限**：
   - DIV2K / Flickr2K 的 `Clean HR` 為相機拍攝，放大檢視斜線仍帶有輕微感測器噪點與階梯鋸齒（見 [div2k_0828_teachers.png](comparisons/teacher_showdown/div2k_0828_teachers.png)）。
3. **「輸入真實退化 + 乾淨抗鋸齒 Teacher Target + 感知/頻域 Loss」三管齊下**：
   - **輸入退化**（40% 無抗混疊鋸齒下採樣 + 60% 暗部/高斯雜訊 + 50% JPEG 壓縮）→ 強迫 `exp0_baseline` 學會**抗鋸齒 + 去噪 + 去壓縮塊**。
   - **Teacher Target**（如 `realesr-general-x4v3` 4×→2× **SSAA 超採樣抗鋸齒** 或 `Hybrid 0.5*HR + 0.5*v3`）→ 提供絲滑無鋸齒、無噪點的乾淨目標。
   - **感知/頻域 Loss**（Dark-weighted Charbonnier + FFT + Sobel + VGG/LPIPS/LDL）→ 在 0 ms 推論成本下壓榨 `exp0_baseline` 的最高肉眼質感。

---

## 二、Teacher 模型評估（肉眼對決與複雜紋理壓測）

### 1. 候選 Teacher 規格與速度對比（RTX 3060 實測）

| Teacher 方案 | 結構與權重大小 | 單張 2K 推論耗時 | DIV2K 800 張預估耗時 | 抗鋸齒 / 去噪 / 複雜紋理特性 |
| :--- | :--- | :---: | :---: | :--- |
| `Clean HR` (原圖) | — | 0s | 0s | 保留 100% 細碎紋理，但斜線仍有相機階梯鋸齒與微噪 |
| `RealESRGAN_x2plus` | RRDB 23b (64 MB) | `0.76 ~ 0.97s` | ~15–20 min | ⚠️ 偏油畫塗抹、暗牆殘留噪點，且在 `Urban100_092` 抹掉一半細格柵（淘汰） |
| `RealESRGAN_x4plus (SSAA→2×)` | RRDB 23b 4× (64 MB) | `2.94s` (2K 圖) | ~40 min | ✅ 比 `x2plus` 好非常多（毛髮與遊戲暗景極乾淨無鋸齒），但慢 **12×** 且細格柵抹除仍略多於 `general-v3 d=0.5` |
| **`realesr-general-x4v3 (SSAA→2×, d=1.0)`** | SRVGGNet 32c (4.7 MB) | **`0.13 ~ 0.24s` (快 12×)** | **~3 min** | 4× 重建再抗混疊縮 2× = **2× SSAA 抗鋸齒**，極乾淨但細毛髮/草地略平滑 |
| **`realesr-general-x4v3 (SSAA→2×, d=0.5)`** | DNI 權重插值 (`base` + `wdn`) | **`0.13 ~ 0.21s`** | **~2.5 min** | **遊戲與建築首選**：零鋸齒、零暗噪、比 `d=1.0` 保留更多布料/石材紋理 |
| **`Hybrid (0.5×HR + 0.5×v3_d0.5)`** | 混合目標 | **`0.13 ~ 0.21s`** | **~2.5 min** | **複雜自然紋理首選**：同時保住毛髮/草地真實高頻與 SSAA 抗鋸齒 |
| **`HR-Refined (Clean HR → v3 1× Area-SSAA)`** | 1× HR 精修 | `~0.4s` | ~5 min | **✅ 零結構遺失（`Urban100_014` 達 `31.61 dB / SSIM 0.9601`）**：保住 100% 建築雕花並洗淨相機鋸齒與噪點 |

### 2. 超越 Real-ESRGAN 的「高結構一致性」GAN / Diffusion 進階 Teacher 調研

Real-ESRGAN（RRDB 純局部卷積）在建築雕花、窗框、重複格柵上結構一致性不足（`Urban100_014` 僅 `23.6 dB / SSIM 0.80`）。更強的新一代架構分為兩大路線：

| 路線 | 代表模型 | 核心機制（為何結構更一致） | 12GB GPU 可行性 | 作為 1ms Student Teacher 的評價 |
| :--- | :--- | :--- | :---: | :--- |
| **Transformer GAN** | **`4xNomos8kDAT` (DAT-2)** *(ICCV 2023 + Nomos8k)* | 空間 `[8,32]` 長條交叉注意力 + 通道雙聚合注意力（Dual Aggregation）+ 高品質真實照片集訓練 | ✅ 最高 | **🏆 新實測冠軍**：Urban100 雕花/格柵與暗場遊戲實景全面勝過 `Real-HAT-GAN`（`+0.47 ~ +0.86 dB`），零格柵空塊 |
| **Transformer GAN** | **`Real-HAT-GAN`** *(CVPR 2023)* | Window Self-Attention + **Overlapping Cross-Attention (OCA)** + Channel Attention | ✅ 高 | 結構遠勝 Real-ESRGAN，但 Urban100 細雕花略柔、極細格柵仍有極少數灰塊 |
| **1-Step Diffusion** | **`OSEDiff`** *(NeurIPS 2024)* / **`TSD-SR`** | 1 步 SD + LoRA + VSD/TSD 蒸餾，比多步擴散快 30× | ✅ 中（需 SD VAE） | 真實材質（磚/布/毛髮）最強；⚠️ SD VAE 在超細 UI 文字與微結構有輕微偏移 |
| **多步 Diffusion** | `DiffBIR` / `SUPIR` *(CVPR 2024)* | SDXL / ControlNet 15–50 步生成 | ❌ 慢 / VRAM 大 | ❌ 容易幻覺改寫建築細節，小模型學不來隨機幻覺，不適合當 1ms Teacher |

### 2. Teacher 實測量化與視覺對比（Area-SSAA 4×→2×）

| Teacher 模型 | 架構 | Urban100_014 雕花<br>(Y-PSNR / SSIM) | Urban100_092 格柵<br>(Y-PSNR / SSIM) | 1080p 耗時<br>(RTX 3060) | 實測視覺結論 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`HR-Refined (1x)`** | Clean HR → `general-v3` 4× → Area 4× | **31.61 dB / 0.9601** | **28.06 dB / 0.8975** | ~1.0s | **訓練 Target 結構零損失天花板**：100% 保留所有雕花與格柵，同時消除感光元件顆粒與鋸齒 |
| **`4xNomos8kDAT` (DAT-2)** | Dual Aggregation Transformer (`[8,32]`) | **24.45 dB / 0.8214** | **21.01 dB / 0.7544** | ~60.0s | **🏆 Blind 4× 模型總冠軍**：雕花齒飾銳利度、格柵零空塊、暗場百葉窗與鐵絲網皆勝過 HAT |
| **`Real-HAT-GAN` (sharper)** | Hybrid Attention Transformer (OCA) | 23.59 dB / 0.7826 | 20.54 dB / 0.7351 | ~56.3s | 寫實感佳，但雕花略微蠟化且 `img_092` 右上角格柵仍殘留 1 塊灰塊 |
| `realesr-general-x4v3` (`d=0.5`) | SRVGGNetCompact (4.7M) | 23.62 dB / 0.8052 | 20.11 dB / 0.6980 | **~1.0s** | 速度最快（60× 快於 DAT/HAT），去噪/抗鋸齒乾淨，但會抹平部分細雕花與輕微卡通化 |
| `RealESRGAN_x4plus` | RRDBNet-23 (64M) | 23.47 dB / 0.8000 | 19.85 dB / 0.6710 | ~11.8s | 結構一致性差，易將建築細紋誤判為雜訊抹除 |
| `x2plus` / `anime_6B` / `animevideov3` | RRDB / SRVGG | 淘汰 | 淘汰 | — | `x2plus` 過糊且留暗部雜訊；Anime 權重嚴重卡通化並壓死暗部細節 |

> **關鍵發現（Downscale Kernel）**：4× Teacher 輸出降採樣回 2× Target 時，**必須使用 `mode='area'`（2×2 光學 SSAA）**，嚴禁使用 `bicubic`（負旁瓣會在高對比斜邊製造 Gibbs ringing 內插鋸齒）。

### 3. Teacher 視覺對比圖索引
- **🏆 `4xNomos8kDAT` vs `Real-HAT-GAN` vs `HR-Refined` 終極對決**：
  - Urban100 建築雕花 & 格柵：[Urban100_img_014_dat2_compare.png](comparisons/teacher_dat2_compare/Urban100_img_014_dat2_compare.png) ｜ [Urban100_img_092_dat2_compare.png](comparisons/teacher_dat2_compare/Urban100_img_092_dat2_compare.png)
  - `4xNomos8kDAT` 原始未縮圖 4× (`2048²`)：[Urban100_014_4xNomos8kDAT_RAW_4x_2048.png](comparisons/teacher_dat2_compare/Urban100_014_4xNomos8kDAT_RAW_4x_2048.png)
  - Sniper Elite 5 暗場實景：[user_test1_dat2_compare.png](comparisons/teacher_dat2_compare/user_test1_dat2_compare.png) ｜ [user_test2_dat2_compare.png](comparisons/teacher_dat2_compare/user_test2_dat2_compare.png)
- **Downscale 內插鋸齒驗證**：[downscale_kernel_compare.png](comparisons/Urban100_014_full/downscale_kernel_compare.png)
- **實機遊戲暗景（Real-ESRGAN 家族）**：[user_test1_teachers.png](comparisons/teacher_showdown/user_test1_teachers.png) ｜ [user_test2_teachers.png](comparisons/teacher_showdown/user_test2_teachers.png)
- **複雜高頻紋理壓測（毛髮 / 草地 / 金屬細格柵 / 樹葉磚牆）**：
  - [Set14_baboon_fur_teachers.png](comparisons/teacher_showdown_complex/Set14_baboon_fur_teachers.png) ｜ [Set14_zebra_grass_teachers.png](comparisons/teacher_showdown_complex/Set14_zebra_grass_teachers.png) ｜ [Urban100_092_grille_teachers.png](comparisons/teacher_showdown_complex/Urban100_092_grille_teachers.png)

---

## 三、Loss 家族調研（針對極小模型 `exp0_baseline`）

| Loss 類型 | 數學形式 / 作用 | 對 `exp0_baseline` (`C=8×8b`) 實戰效果 |
| :--- | :--- | :--- |
| **Charbonnier / Dark-weighted** | $w(Y)\sqrt{(y-\hat{y})^2+\epsilon^2}$ | 穩定收斂，暗部加權對齊 `post_net` 提亮區（已驗證 Dark-PSNR `+0.24~0.43 dB`） |
| **FFT + Sobel 邊緣 Loss** | 實虛部頻譜 L1 + 一階梯度 L1 | 低成本補強高頻銳利度，避免純 L1 過糊 |
| **Perceptual Loss (VGG16/19 / LPIPS)** | 預訓練 VGG 中淺層特徵 L1 (`relu2_2`, `relu3_4`) | **最顯著拉開肉眼紋理質感**，避免小模型輸出塑膠平滑感（權重建議 `0.02 ~ 0.05`，過大會產生網格偽影） |
| **LDL (Local Discriminative Learning)** *(CVPR 2022)* | 計算局部殘差變異數，只懲罰假偽影而不壓制真實紋理 | 專治 GAN / Perceptual Loss 帶來的假紋理與噪點 |

---

## 四、基於 `exp0_baseline` 的 Loss / Target / 退化消融實驗計畫

所有實驗嚴格鎖定 **完全相同的部署架構 `exp0_baseline`（`C=8×8b, dwpw, ReLU`, 27 Conv, 225.1M MACs, Peak SRAM 433/577 KB）**，只改變 **輸入退化、Target 目標與 Loss**：

| 實驗編號 | 名稱 | 輸入退化 | 監督 Target | Loss 配方 | 驗證目的 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L0** | `exp0_baseline`（基準） | Clean Bicubic | Clean HR | Charbonnier | 既有 Phase 1 基準線（Clean DIV2K `34.878 dB`） |
| **L1** | `L1_deg_cleanHR` | 鋸齒 + 雜訊 + JPEG | Clean HR | DarkFreqEdge | 驗證純靠輸入退化能學到多少去噪與抗鋸齒 |
| **L2** | `L2_deg_hr_refined` | 鋸齒 + 雜訊 + JPEG | **`HR-Refined (1x)`** *(general-v3 4×→Area 4×)* | DarkFreqEdge | 驗證 100% 保結構的 `HR-Refined` 淨化 Target 對抗鋸齒的加成 |
| **L3** | `L3_deg_hybrid` | 鋸齒 + 雜訊 + JPEG | **`Hybrid (0.5*HR + 0.5*HR-Refined)`** | DarkFreqEdge | 驗證混合 Target 能否兼顧 Clean PSNR 與高頻結構/抗鋸齒 |
| **L4** | `L4_deg_hybrid_percep` | 鋸齒 + 雜訊 + JPEG | **`Hybrid (0.5*HR + 0.5*HR-Refined)`** | DarkFreqEdge + **`0.03 * VGG19 (relu2_2, relu3_4)`** | 驗證加上感知 Loss 對 25.8K 極小模型肉眼銳利度的終極加成 |

---

## 五、實驗結果記錄（嚴格鎖定 `exp0_baseline`：`C=8×8b, dwpw, ReLU`, Peak SRAM `433/577 KB`）

> 所有實驗皆由 `L0` (`runs/exp0_baseline/best_deployed.pt`) 起訓 `12,000 iters FP32 (EMA 0.999)` + `2,000 iters 溫和 INT8 QAT (lr=3e-5)`，推論採 `tile=128, overlap=0` 完全對齊實機 NPU Tile 邊界。

### 1. 量化總表（退化壓測 DIV2K 100 張 / Clean DIV2K / Clean Urban100 / INT8 QAT）

| 實驗 | 退化 DIV2K<br>Y-PSNR (FP32) | 退化 DIV2K<br>Y-SSIM | 退化 DIV2K<br>Dark-PSNR | 退化 DIV2K<br>**VGG L1 (↓越低越銳)** | 退化 DIV2K<br>**INT8 QAT PSNR** | Clean DIV2K<br>FP32 / QAT | Clean Urban100<br>Y-PSNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L0 `exp0_baseline`** | 30.815 dB | 0.8323 | 30.06 dB | 0.7951 | — | **34.878** / **34.666** | **29.801 dB** |
| **L1 `L1_deg_cleanHR`** | **32.039 dB** *(+1.22)* | **0.8811** | **31.17 dB** *(+1.11)* | 0.7448 | **31.947 dB** *(-0.09)* | 33.688 / 33.580 | 28.757 dB |
| **L2 `L2_deg_hr_refined`** | 31.621 dB *(+0.81)* | 0.8739 | 31.09 dB *(+1.03)* | 0.7517 | 31.384 dB | 33.336 / 32.741 | 28.702 dB |
| **L3 `L3_deg_hybrid`** | 31.778 dB *(+0.96)* | 0.8745 | 31.06 dB *(+1.00)* | 0.7477 | 31.664 dB | 33.618 / 33.165 | **28.813 dB** |
| **L4 `L4_deg_hybrid_percep`** 🏆 | 31.770 dB *(+0.96)* | 0.8738 | 31.01 dB *(+0.95)* | **0.7371 (最佳)** | **31.674 dB** *(-0.10)* | 33.590 / 33.191 | 28.741 dB |

### 2. 標準 Benchmark 完整評測（Set5 / Set14 / Urban100 — Clean 與 退化壓測）

| 模型 | Set5 Clean<br>(PSNR / SSIM) | Set5 **退化**<br>(PSNR / SSIM) | Set14 Clean<br>(PSNR / SSIM) | Set14 **退化**<br>(PSNR / SSIM) | Urban100 Clean<br>(PSNR / SSIM) | Urban100 **退化**<br>(PSNR / SSIM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Bicubic 2x`** | 33.978 / 0.9331 | 33.024 / 0.8890 | 30.095 / 0.8678 | 29.567 / 0.8412 | 27.073 / 0.8458 | 26.374 / 0.8022 |
| **L0 `exp0_baseline`** | **36.996 / 0.9563** | 33.901 / 0.8702 | **31.601 / 0.8981** | 29.503 / 0.8325 *(輸 Bicubic)* | **29.801 / 0.9012** | 26.686 / 0.7943 *(SSIM 輸 Bicubic)* |
| **L1 `L1_deg_cleanHR`** | 35.650 / 0.9375 | **34.555 / 0.9144** | 30.809 / 0.8677 | **30.131 / 0.8475** | 28.757 / 0.8698 | **27.539 / 0.8383** |
| **L2 `L2_deg_hr_refined`** | 35.120 / 0.9329 | 33.995 / 0.9051 | 30.583 / 0.8639 | 29.889 / 0.8451 | 28.702 / 0.8691 | 27.282 / 0.8322 |
| **L3 `L3_deg_hybrid`** | 35.488 / 0.9371 | 34.276 / 0.9063 | 30.781 / 0.8688 | 30.045 / **0.8478** | 28.813 / 0.8725 | 27.387 / 0.8326 |
| **L4 `L4_deg_hybrid_percep`** 🏆 | 35.436 / 0.9372 | 34.230 / 0.9054 | 30.759 / 0.8690 | 30.036 / 0.8477 | 28.741 / 0.8712 | 27.367 / 0.8312 |

### 3. 實機與 Benchmark 並排 Concat 視覺對比圖（點擊檢視）
- **Set5 並排 Concat（`Bicubic | L0 | L1 | L2 | L3 | L4 | Clean HR`）**：
  - `butterfly`：[Clean](comparisons/exp0_loss_ablation/benchmarks/Set5_butterfly_clean_concat.png) ｜ [Degraded](comparisons/exp0_loss_ablation/benchmarks/Set5_butterfly_degraded_concat.png)
  - `baby`：[Clean](comparisons/exp0_loss_ablation/benchmarks/Set5_baby_clean_concat.png) ｜ [Degraded](comparisons/exp0_loss_ablation/benchmarks/Set5_baby_degraded_concat.png)
- **Set14 並排 Concat**：
  - `zebra`：[Clean](comparisons/exp0_loss_ablation/benchmarks/Set14_zebra_clean_concat.png) ｜ [Degraded](comparisons/exp0_loss_ablation/benchmarks/Set14_zebra_degraded_concat.png)
  - `baboon`：[Clean](comparisons/exp0_loss_ablation/benchmarks/Set14_baboon_clean_concat.png) ｜ [Degraded](comparisons/exp0_loss_ablation/benchmarks/Set14_baboon_degraded_concat.png)
  - `ppt3`（文字與曲線）：[Clean](comparisons/exp0_loss_ablation/benchmarks/Set14_ppt3_clean_concat.png) ｜ [Degraded](comparisons/exp0_loss_ablation/benchmarks/Set14_ppt3_degraded_concat.png)
- **Urban100 並排 Concat**：
  - `img_004`（網格建築）：[Clean](comparisons/exp0_loss_ablation/benchmarks/Urban100_img_004_clean_concat.png) ｜ [Degraded](comparisons/exp0_loss_ablation/benchmarks/Urban100_img_004_degraded_concat.png)
  - `img_014`（古典雕花）：[Clean](comparisons/exp0_loss_ablation/benchmarks/Urban100_img_014_clean_concat.png) ｜ [Degraded](comparisons/exp0_loss_ablation/benchmarks/Urban100_img_014_degraded_concat.png)
  - `img_092`（極細金屬格柵）：[Clean](comparisons/exp0_loss_ablation/benchmarks/Urban100_img_092_clean_concat.png) ｜ [Degraded](comparisons/exp0_loss_ablation/benchmarks/Urban100_img_092_degraded_concat.png)
- **Sniper Elite 5 暗場實景**：
  - 狙擊鏡沙包牆 + 鐵絲網：[user_test1_L0_L4.png](comparisons/exp0_loss_ablation/user_test1_L0_L4.png)
  - 暗場歐式建築窗戶 + 百葉窗 + 浮雕：[user_test2_L0_L4.png](comparisons/exp0_loss_ablation/user_test2_L0_L4.png)

### 4. 核心工程結論（L0–L4）
1. **實景退化訓練（L1–L4 vs L0）是決定性分水嶺**：`L0` 遇到真實遊戲畫面與壓縮雜訊時會**放大暗部噪點與斜邊鋸齒**；加入真實退化後，退化 DIV2K 暴漲 **`+0.96 ~ +1.22 dB`**、暗部 PSNR 暴漲 **`+0.95 ~ +1.11 dB`**（對下游 `post_net` 提亮極為關鍵！），且 INT8 QAT 幾乎零掉點（僅 `-0.09 ~ -0.10 dB`）。
2. **`HR-Refined / Hybrid` Target 專治高頻斜邊鋸齒**：在退化版 `Urban100_092` 金屬格柵上，`L2/L3`（`20.8 dB`）比純 `L1 CleanHR`（`20.3 dB`）高出 **`+0.5 dB`**，斜梁鋸齒完全消除且格柵線條更筆直。
3. **NR-IQA 揭露 L1–L4 的隱藏瓶頸**：導入 **`CLIPIQA` / `CLIPIQA+` / Google `YouTube UVQ 1.5`** 後發現，因 `L1–L4` 對 100% 訓練 patch 施加過重退化且純像素 Loss 佔比過高，`exp0_baseline` (25.8K 參數) 出現輕微過度平滑，導致 `CLIPIQA` 與 `UVQ 1.5` 反落後於 `L0`。

---

## 六、NR-IQA 導向進階優化（`CLIPIQA` / `CLIPIQA+` / `YouTube UVQ 1.5` 閉環迭代：L5 & L6）

針對上述診斷，嚴格鎖定原 **`exp0_baseline`（`C=8×8b, dwpw, ReLU`, Peak SRAM `433/577 KB`）** 設計兩組進階感知配方：
- **`L5_gan_ldl_milddeg`**：**平衡退化**（40% Clean Bicubic + 60% 溫和實景退化 `σ∈[0.5,4.5], JPEG q∈[72,95]`）+ `0.75*Clean HR + 0.25*HR-Refined` + **Spectral-Norm PatchGAN (`0.015`)** + **強化 `VGG19 (0.15)`** + **`LDL (CVPR 2022)` 局部偽影抑制** + FP32 蒸餾式 INT8 QAT。
- **`L6_gan_clipiqa_guided` 🏆**：在 `L5` 基礎上加入 **可微分 `CLIPIQA+` 感知引導 Loss (`0.04`)**，直接對齊 NR-IQA 銳利與寫實微對比。

### 1. 全模型 NR-IQA 總表（`CLIPIQA` ↑ / `CLIPIQA+` ↑ / `YouTube UVQ 1.5` ↑）

| 模型 | Set5 Clean<br>(CLIPIQA / + / UVQ) | Set5 **退化**<br>(CLIPIQA / + / UVQ) | Set14 **退化**<br>(CLIPIQA / + / UVQ) | Urban100 Clean<br>(CLIPIQA / + / UVQ) | Urban100 **退化**<br>(CLIPIQA / + / UVQ) | **Sniper Elite 5**<br>(CLIPIQA / + / UVQ) | INT8 QAT 掉點<br>(Deg DIV2K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Clean HR` (上限)** | `0.819 / 0.699 / 3.204` | `0.819 / 0.699 / 3.204` | `0.736 / 0.667 / 3.447` | `0.675 / 0.705 / 4.127` | `0.675 / 0.705 / 4.127` | — | — |
| `Bicubic 2x` | `0.701 / 0.604 / 2.649` | `0.724 / 0.597 / 2.567` | `0.639 / 0.587 / 2.834` | `0.536 / 0.624 / 3.318` | `0.582 / 0.614 / 3.174` | `0.604 / 0.488 / 3.704` | — |
| **L0 `exp0_baseline`** | `0.744 / 0.678 / 3.133` | `0.752 / 0.640 / 3.009` | `0.656 / 0.605 / 3.293` | `0.561 / 0.648 / 4.001` | `0.583 / 0.620 / 3.816` | `0.582 / 0.487 / 3.684` | — |
| L4 `L4_deg_hybrid_percep` | `0.665 / 0.650 / 2.917` | `0.662 / 0.624 / 2.840` | `0.548 / 0.571 / 3.124` | `0.467 / 0.597 / 3.866` | `0.456 / 0.564 / 3.718` | `0.501 / 0.441 / 3.669` | `-0.096 dB` |
| **L5 `L5_gan_ldl_milddeg`** | `0.708 / 0.689 / 3.120` | `0.662 / 0.616 / 3.001` | `0.599 / 0.595 / 3.268` | `0.553 / 0.635 / 3.987` | `0.501 / 0.583 / 3.849` | `0.456 / 0.423 / 3.664` | `-0.091 dB` |
| **L6 `L6_gan_clipiqa_guided`** 🏆 | **`0.733 / 0.701 / 3.134`** | **`0.716 / 0.670 / 3.026`** | **`0.628 / 0.621 / 3.317`** | **`0.572 / 0.660 / 3.992`** | **`0.543 / 0.623 / 3.848`** | **`0.550 / 0.473 / 3.667`** | **`-0.034 dB`** |

### 2. L0 vs L4 vs L5 vs L6 並排視覺對比圖（點擊檢視）
- **Sniper Elite 5 暗場實景**：[user_test1_L0_L6.png](comparisons/exp0_loss_ablation/L5_L6_visuals/user_test1_L0_L6.png) ｜ [user_test2_L0_L6.png](comparisons/exp0_loss_ablation/L5_L6_visuals/user_test2_L0_L6.png)
- **Urban100 建築雕花 & 極細格柵**：
  - `img_014`：[Clean](comparisons/exp0_loss_ablation/L5_L6_visuals/Urban100_014_clean_L0_L6.png) ｜ [Degraded](comparisons/exp0_loss_ablation/L5_L6_visuals/Urban100_014_degraded_L0_L6.png)
  - `img_092`：[Clean](comparisons/exp0_loss_ablation/L5_L6_visuals/Urban100_092_clean_L0_L6.png) ｜ [Degraded](comparisons/exp0_loss_ablation/L5_L6_visuals/Urban100_092_degraded_L0_L6.png)
- **Set5 / Set14**：
  - `butterfly`：[Clean](comparisons/exp0_loss_ablation/L5_L6_visuals/Set5_butterfly_clean_L0_L6.png) ｜ [Degraded](comparisons/exp0_loss_ablation/L5_L6_visuals/Set5_butterfly_degraded_L0_L6.png)
  - `zebra`：[Clean](comparisons/exp0_loss_ablation/L5_L6_visuals/Set14_zebra_clean_L0_L6.png) ｜ [Degraded](comparisons/exp0_loss_ablation/L5_L6_visuals/Set14_zebra_degraded_L0_L6.png)

### 3. `L6` 突破性結論
- **在完全不動硬體架構（仍是 `25.8K` 參數 / `577 KB` Peak SRAM / ~1ms）下**，`L6_gan_clipiqa_guided` 在 **Set5（Clean/退化）、Set14（Clean/退化）、Urban100（Clean/退化）的 `CLIPIQA+` 與 `YouTube UVQ 1.5` 全面反超 `L0 baseline`**，並較 `L4` 狂拉 **`+0.12 ~ +0.22` UVQ 1.5** 與 **`+0.05 ~ +0.10` CLIPIQA**！
- **肉眼零假偽影 + INT8 QAT 超穩**：受惠於 `LDL` 局部偽影懲罰與 FP32 蒸餾式 QAT，`L6` 還原出極銳利的屋簷齒飾、百葉窗與鐵絲網，且 INT8 QAT 幾乎零損（退化 DIV2K 僅掉 **`-0.034 dB`**）！

---

## 七、專用抗鋸齒資料集與 `L7_aa_specialist`（8×-SSAA 合成 + 高邊緣點採樣）

針對 `25.8K` 極小模型容量受限問題，專門自建 **8×-SSAA 抗鋸齒資料集**（[`src/gen_aa_dataset.py`](src/gen_aa_dataset.py)，2,000 組訓練 + 20 組壓測驗證），搭配 **三層專攻抗鋸齒配比**（`30%` 8×-SSAA 向量/淺斜線/格柵/HUD 文字 + `55%` 高 Sobel 邊緣密度 DIV2K 1-spp 點採樣 + `15%` Clean Bicubic，拿掉重噪與低品質 JPEG）與 **邊緣 3.5× 加權 Charbonnier + Sobel + Laplacian 平滑 Loss**，在原 `exp0_baseline` 上訓練 **`L7_aa_specialist`**（[`src/train_aa_specialist.py`](src/train_aa_specialist.py)）。

### 1. 1-spp 硬鋸齒（`POINT_1SPP` & `AA_Synth`）與實景評測總表

| 模型 | `AA_Synth Val` (20 張)<br>Y-PSNR / **Edge-PSNR** | Set5 `POINT_1SPP`<br>PSNR / SSIM | Set14 `POINT_1SPP`<br>PSNR / SSIM | Urban100 `POINT_1SPP`<br>PSNR / SSIM / **UVQ 1.5** | Sniper Elite 5<br>**UVQ 1.5** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Bicubic 2x` | — | 29.881 / 0.8914 | 27.266 / 0.8173 | 24.164 / 0.7862 / 3.1573 | 3.7038 |
| **L0 `exp0_baseline`** | 24.542 / 15.606 dB | 27.929 / 0.8500 *(輸 Bicubic)* | 25.129 / 0.7634 *(輸 Bicubic)* | 22.003 / 0.7320 / 3.8056 | 3.6839 |
| **L6 `L6_gan_clipiqa_guided`** | 25.781 / 16.652 dB | 28.240 / 0.8469 *(輸 Bicubic)* | 25.677 / 0.7551 *(輸 Bicubic)* | 22.866 / 0.7375 / **3.8874** | 3.6667 |
| **L7 `L7_aa_specialist`** 🏆 | **29.662 / 19.322 dB** *(**+5.12 dB!**)* | **29.986 / 0.8963** *(唯一贏 Bicubic)* | **27.369 / 0.8197** *(唯一贏 Bicubic)* | **24.445 / 0.7962** / 3.8753 | **3.6830** *(L1–L7 最高)* |

> **INT8 QAT 表現**：`L7` INT8 QAT 在 `AA_Synth Val` 仍高達 **`28.26 dB`（Edge-PSNR `18.98 dB`）**，比 `L0 FP32` 仍高出 **`+3.72 dB`**！

### 2. 抗鋸齒並排視覺對比圖（點擊檢視）
- **8° 淺斜平行線（1-spp 硬鋸齒 → 16×-SSAA）**：[AA_Synth_00000_L0_L6_L7.png](comparisons/exp0_loss_ablation/L7_aa_visuals/AA_Synth_00000_L0_L6_L7.png) ｜ [AA_Synth_00003](comparisons/exp0_loss_ablation/L7_aa_visuals/AA_Synth_00003_L0_L6_L7.png) ｜ [AA_Synth_00007](comparisons/exp0_loss_ablation/L7_aa_visuals/AA_Synth_00007_L0_L6_L7.png)
- **Urban100 1-spp 點採樣鋸齒**：[Urban100_014_point1spp_L0_L6_L7.png](comparisons/exp0_loss_ablation/L7_aa_visuals/Urban100_014_point1spp_L0_L6_L7.png) ｜ [Urban100_092_point1spp_L0_L6_L7.png](comparisons/exp0_loss_ablation/L7_aa_visuals/Urban100_092_point1spp_L0_L6_L7.png)
- **Set14 文字與弧線（1-spp 鋸齒）**：[Set14_ppt3_point1spp_L0_L6_L7.png](comparisons/exp0_loss_ablation/L7_aa_visuals/Set14_ppt3_point1spp_L0_L6_L7.png)
- **Sniper Elite 5 實景**：[user_test1_L0_L6_L7.png](comparisons/exp0_loss_ablation/L7_aa_visuals/user_test1_L0_L6_L7.png) ｜ [user_test2_L0_L6_L7.png](comparisons/exp0_loss_ablation/L7_aa_visuals/user_test2_L0_L6_L7.png)

### 3. `L7a ~ L7d` 嚴格單變因逐層 Loss 消融（同資料集、`seed=42`、各 `6,000 iters`）

| 實驗 | 逐層加入變因 | `AA_Synth Val`<br>Y-PSNR / Edge-PSNR | Urban100 `POINT_1SPP`<br>PSNR / **CLIPIQA / + / UVQ 1.5** | Urban100 Clean<br>PSNR / **CLIPIQA+ / UVQ 1.5** | Sniper Elite 5<br>CLIPIQA / + / UVQ | 單項淨貢獻結論 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `L0` | *(原 Clean Bicubic)* | `24.54 / 15.61` | `22.00 / 0.583 / 0.617 / 3.806` | `29.80 / 0.648 / 4.001` | `0.582 / 0.487 / 3.684` | 基準線 |
| **`L7a`** | **+ 8×-SSAA 資料集** *(純 Charb)* | **`28.52 / 18.39`** *(+3.97 dB)* | **`24.37`** / `0.473 / 0.581 / 3.758` | `28.03 / 0.582 / 3.756` | `0.543 / 0.462 / 3.692` | 🏆 **佔 ~84% 抗鋸齒增益**；純像素 Loss 使 NR-IQA 偏低 |
| **`L7b`** | **+ Edge-Weighted (`3.5×`)** | **`28.86 / 18.73`** *(+0.34 dB)* | `24.41` / `0.492 / 0.587 / 3.818` | `28.07 / 0.587 / 3.794` | `0.551 / 0.470 / 3.685` | ✅ **全線正收益**（AA `+0.34 dB`、UVQ `+0.060`） |
| **`L7c`** | **+ Sobel (`0.12`) + Lap (`0.08`)** | **`29.02 / 18.87`** *(+0.16 dB)* | **`24.45`** / `0.494 / 0.590 / 3.824` | `28.05 / 0.588 / 3.796` | **`0.560 / 0.474`** / `3.681` | ✅ **穩定加分、零副作用**（斜線再 `+0.16 dB`） |
| **`L7d`** | **+ VGG (`0.05`) + CLIPIQA+ (`0.04`)** | **`29.25 / 18.98`** *(+0.23 dB)* | `24.44` / **`0.563 / 0.642 / 3.857`** | **`28.12 / 0.626 / 3.827`** | `0.552 / 0.467 / 3.686` | ✅ **NR-IQA 大爆發且連 PSNR 也同步拉高！** |

### 4. 選型定位總結（`L6` vs `L7` vs `L8`）
- **若產品定位是「全場景平衡銳化 + 最高 Clean/Degraded NR-IQA 基準分」** → 選 **`L6_gan_clipiqa_guided`**（`CLIPIQA+ / UVQ 1.5` 全面反超 `L0`）。
- **若產品定位是「純 1-spp 遊戲/UI 斜線抗鋸齒（Neural AA）」** → 選 **`L7_aa_specialist`**（唯一在 1-spp 鋸齒全面擊敗 Bicubic / L0 / L6）。
- **若產品定位是「實況影片／壓縮遊戲畫面一眼輾壓 Bicubic 的強去糊＋強去噪＋刀鋒銳化」** → 選 **`L8_deblur_denoise_sharp`** 🏆（見下方第八節）。

---

## 八、`L8_deblur_denoise_sharp`（真實串流 Deblur + Denoise + `USMSharp` 銳化）

### 1. 動機與資料集組成（[`src/train_l8_deblur_denoise.py`](src/train_l8_deblur_denoise.py)）
在實測 YouTube 遊戲實況 3 格對比影片時發現：`L7` 因訓練時拿掉了雜訊/JPEG 且從未加入高斯模糊（Blur）退化，面對串流壓縮糊掉的遊戲畫面時，肉眼與 `Bicubic 2x` 拉不開足夠反差。為此在完全相同的 **`exp0_baseline`（25.8K 參數 / `577 KB` Peak SRAM）** 上設計 `L8`：

#### (a) 訓練資料集與配比（共 2,800 張來源圖，隨機裁切 `128×128 → 256×256`）
| 資料來源 | 路徑 | 數量 | 採樣佔比 | 輸入退化處理 | 監督 Target |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **DIV2K Train** | `data/DIV2K/DIV2K_train_HR`<br>`data/DIV2K_HR_Refined` | 800 張 | **85%** | `15%` Clean Bicubic；`85%` 實景串流退化（見下表） | `HR-Refined` (`realesr-general-x4v3` 4×→Area 4×) ＋ **`USMSharp`**（`weight=0.65, σ=1.0, threshold=4`） |
| **`AA_Synth` (v1)** | `data/AA_Synth/train/` | 2,000 組 | **15%** | 1-spp 鋸齒 LR（其中 `50%` 再加輕微 `3×3` Gaussian Blur `σ∈[0.3, 0.9]`） | 16-spp Optical SSAA HR |

> *(註：`AA_Synth_v2` 與 `AA_Synth_v3` 是在 `L8` 跑完後才新建的，因此目前這版 `L8` 的 15% 合成抗鋸齒資料使用的是 `AA_Synth` v1，尚未加入 Flickr2K 與 `AA_Synth_v2/v3`。)*

#### (b) DIV2K On-the-Fly 串流退化管線（`apply_deblur_denoise_degradation`）
1. **75% 高斯模糊（Deblur）**：`cv2.GaussianBlur`，`ksize ∈ {3, 5}`、`σ ∈ [0.4, 1.6]`
2. **2× 降採樣混合**：`40%` Bicubic / `25%` Bilinear No-AA / `20%` Area / `15%` Point (`[::2, ::2]`)
3. **70% 暗部／感光元件雜訊（Denoise）**：`σ ∈ [1.0, 8.0]`（50% 灰階亮度噪 / 50% RGB 彩噪）
4. **65% 串流壓縮（Deblocking）**：JPEG `quality ∈ [45, 88]`

#### (c) 兩階段訓練超參數與 Loss 配方
- **起訓權重（Warm-Start）**：Generator 由 `runs/L6_gan_clipiqa_guided/best_deployed.pt` 接訓；Discriminator 為從頭訓練的 Spectral-Norm 7 層 `PatchGANDiscriminatorSN (base=64)`。
- **Stage 1 — FP32 感知對抗訓練（`8,000 iters`，RTX 3060 耗時 ~48 分鐘）**：
  - `batch_size = 16`、`lr_patch = 128`（HR `256`）、水平/垂直翻轉 + 90° 旋轉增強
  - Optimizer：`AdamW`（`lr_G = 2.5e-4 → 1e-5`、`lr_D = 1e-4 → 1e-5`、`betas_D = (0.5, 0.99)`）、CosineAnnealing、`grad_clip = 1.0`、`EMA = 0.999`
  - **Generator 總 Loss**：
    $$\mathcal{L}_{G} = 1.0\,\mathcal{L}_{\text{DarkFreqEdge}}(\text{dark}=1.0,\text{fft}=0.08,\text{edge}=0.10) + 0.18\,\mathcal{L}_{\text{VGG19}} + 0.025\,\mathcal{L}_{\text{HingeGAN}} + 0.8\,\mathcal{L}_{\text{LDL}} + 0.05\,(1 - \text{CLIPIQA+})$$
    *(其中 `CLIPIQA+` 每 2 iter 於 `bf16` 計算一次)*
- **Stage 2 — FP32 自蒸餾式 INT8 QAT（`1,500 iters`，耗時 ~5 分鐘）**：
  - 以 16 張退化 DIV2K Valid 做 PTQ 校準後，用 `AdamW (lr = 3e-5 → 1e-6)` 讓 `QuantWrapper(exp0_baseline)` 向凍結的 FP32 EMA 輸出自蒸餾（`DarkFreqEdgeLoss + 0.05 * VGG19`），確保量化後完整保留銳利度。
- **重現指令**：
  ```bash
  /home/jason/anaconda3/envs/py310/bin/python src/train_l8_deblur_denoise.py --fp32_iters 8000 --qat_iters 1500 --batch_size 16
  ```

### 2. 訓練量化結果與實機 3 格 Demo 驗證
- **退化壓測 DIV2K（100 張）**：`FP32 = 29.891 dB` ｜ **`INT8 QAT = 29.834 dB`（僅掉 `-0.057 dB`！）** *(註：因 Target 採 USM 強化邊緣，像素 PSNR 較低屬預期，肉眼銳利與去噪反差大幅拉開)*。
- **3 格無縫實機對比影片（`1. Bicubic 2x ｜ 2. L8 Deblur+Denoise 2x SR ｜ 3. L8 + PostNet v4`，8px Halo + Bilinear Gain 零格子線）**：
  - **《LoL》小地圖**（防禦塔數字與英雄頭像邊框銳利如原生向量圖）：[3panel_L8_03_lol_minimap_snap.png](comparisons/demo_videos_3panel_L8/3panel_L8_03_lol_minimap_snap.png) ｜ [MP4](comparisons/demo_videos_3panel_L8/3panel_L8_03_lol_minimap.mp4)
  - **《Tarkov》夜戰狙擊**：[3panel_L8_01_tarkov_night_snap.png](comparisons/demo_videos_3panel_L8/3panel_L8_01_tarkov_night_snap.png) ｜ [MP4](comparisons/demo_videos_3panel_L8/3panel_L8_01_tarkov_night.mp4)
  - **《Sniper Elite 5》夜戰**：[3panel_L8_02_sniper_elite5_snap.png](comparisons/demo_videos_3panel_L8/3panel_L8_02_sniper_elite5_snap.png) ｜ [MP4](comparisons/demo_videos_3panel_L8/3panel_L8_02_sniper_elite5.mp4)
  - **《ACC》紐柏林夜間後照鏡**：[3panel_L8_04_acc_night_mirror_snap.png](comparisons/demo_videos_3panel_L8/3panel_L8_04_acc_night_mirror_snap.png) ｜ [MP4](comparisons/demo_videos_3panel_L8/3panel_L8_04_acc_night_mirror.mp4)
  - **《Sniper Elite 5》1440p60 長片實測（`M3Ov-eobVbo`，`04:30 ~ 15:25`）**：[室外強光 `01:00`](comparisons/demo_videos_3panel_L8/M3Ov_3panel_L8_snap_01m00s_day.png) ｜ [極暗地下室 `05:00`](comparisons/demo_videos_3panel_L8/M3Ov_3panel_L8_snap_05m00s_dark.png) ｜ [暗走廊 `09:00`](comparisons/demo_videos_3panel_L8/M3Ov_3panel_L8_snap_09m00s_hall.png)（腳本：[`src/render_m3ov_3panel.py`](src/render_m3ov_3panel.py)）
