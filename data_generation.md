# 抗鋸齒與實景超解析資料集生成指南（`data_generation.md`）

本文件紀錄本專案為 **極輕量邊緣 2× 超解析模型**（`exp0_baseline` `25.8K` 參數 / `Peak SRAM < 768 KB` / ~1 ms）所設計的 **合成抗鋸齒資料集（`AA_Synth` → `AA_Synth_v2`）** 與 **真實世界退化／銳化 Teacher Target 生成管線**。

---

## 一、為什麼極小模型需要自建抗鋸齒資料集？

1. **自然照片資料集缺乏硬鋸齒（1-spp Aliasing）**：
   - DIV2K / Flickr2K 來自光學相機鏡頭（自帶光學低通濾波），且官方 `LR_x2` 使用 `antialias=True` 的 Bicubic 縮圖；模型幾乎沒看過遊戲引擎關閉 MSAA 時的 **1-spp 點採樣階梯鋸齒（Staircasing）**。
2. **容量稀缺效應（`25.8K` 參數）**：
   - 嚴格單變因消融實驗（[`loss_target_survey_expr.md`](loss_target_survey_expr.md) 的 `L0 → L7a`）已實證：僅僅加入自建 8×-SSAA 合成資料集，就讓 `exp0_baseline` 在 1-spp 硬鋸齒壓測暴漲 **`+3.97 dB`**（佔全部 `L7` 抗鋸齒增益的 **~84%**），並讓原本在 1-spp 鋸齒上慘輸 Bicubic 的 SR 模型在 Set5 / Set14 / Urban100 全面反超 Bicubic。

---

## 二、資料集演進：v1 (`AA_Synth`) vs v2 (`AA_Synth_v2` 向量級)

| 項目 | v1：`data/AA_Synth/` | **v2：`data/AA_Synth_v2/`（最新版 🏆）** |
| :--- | :--- | :--- |
| 生成腳本 | [`src/gen_aa_dataset.py`](src/gen_aa_dataset.py) | [`src/gen_aa_dataset_v2.py`](src/gen_aa_dataset_v2.py) |
| HR 抗鋸齒渲染方式 | 8× 畫布在 **sRGB 空間** 做 `4×4` Box Filter (`INTER_AREA`) | **75% 解析式 SDF 連續覆蓋率** + **25% 8× Linear-Light SSAA** |
| 色彩混合空間 | 非線性 sRGB（易在細斜線產生 **珠串／繩結明暗波紋**） | **Linear Light (`γ = 2.2`)**（`sRGB → x^2.2 → 混合 → x^(1/2.2)`） |
| 灰階過渡解析度 | 僅 16 階（`4×4` 子採樣） | **256 階連續解析過渡**（$C^1$ Hermite Smoothstep） |
| LR 鋸齒輸入模擬 | 1-spp 點採樣 `canvas[off::8, off::8]` | 精準解析 1-spp 像素中心採樣（75%）+ `HR[::2, ::2]`（25%） |
| 資料規模 | `2,000` train (`128→256`) + `20` val (`256→512`) | `2,000` train (`128→256`) + `20` val (`256→512`) |

### 1. v2 核心數學原理（如何生出「向量線條感」HR？）

1. **解析式有號距離場（Analytic Signed Distance Field, SDF）**：
   - 對每一條斜線、平行格柵、同心圓環與多邊形，在每個 HR 像素中心 $(x+0.5, y+0.5)$ 直接計算精準幾何有號距離 $d(x, y)$（形狀內為負、形狀外為正）。
   - 使用 $C^1$ 平滑 Hermite 濾波核（寬度 `aa_width = 1.25 px`）映射出連續次像素覆蓋率 $\alpha \in [0, 1]$：
     $$t = \text{clamp}\!\left(0.5 - \frac{d}{1.25},\; 0,\; 1\right), \qquad \alpha = t^2(3 - 2t)$$
2. **線性光空間混合（Linear-Light Alpha Blending）**：
   - 避免 sRGB 非線性空間直接平均造成的暗帶與珠串顆粒感（Rope / Beading effect）：
     $$I_{\text{HR}} = \Big((1 - \alpha)\,I_{\text{bg}}^{2.2} + \alpha\,I_{\text{fg}}^{2.2}\Big)^{1/2.2}$$
3. **文字／HUD 元素的 Linear-Light 16-spp SSAA**：
   - 對無法用單純 SDF 表達的字體與準心 HUD（佔 25%），先在 `8×` 解析度硬邊繪製，**先轉入 Linear Light (`x^2.2`) 再以 `INTER_AREA` 縮到 `2×` HR，最後轉回 sRGB**，確保字體與小地圖圓環同樣具備均勻無珠串的向量級抗鋸齒。

---

## 三、場景分佈設計（專攻遊戲與顯示器痛點）

| 場景類型 | 佔比 | 渲染方法 | 對應實戰應用場景 |
| :--- | :---: | :---: | :--- |
| **淺角度斜線 (`shallow_lines`)** | ~19.5% | Analytic Linear SDF | 75% 集中於鋸齒最嚴重的 `4°–26°` / `64°–86°`（狙擊鏡鐵絲網、電線、建築屋簷） |
| **平行格柵 (`parallel_grille`)** | ~18.0% | Analytic Linear SDF | 歐式百葉窗、高樓金屬格柵、Urban100 類高頻重複線條 |
| **多邊形輪廓 (`polygons`)** | ~15.0% | Analytic Linear SDF | 3D 遊戲模型硬邊剪影、武器與載具多邊形邊緣 |
| **同心圓／弧線 (`arcs_rings`)** | ~13.5% | Analytic Linear SDF | 狙擊鏡刻度環、賽車儀表板、LoL 小地圖英雄頭像外圈 |
| **複合幾何 (`mixed`)** | ~9.0% | Analytic Linear SDF | 多層重疊幾何遮擋關係 |
| **HUD 文字／準心 (`hud_text`)** | **25.0%** | 8× Linear-Light SSAA | 遊戲 UI 字體、距離數字、小地圖圖示、十字準心 |

---

## 四、視覺與 NR-IQA 實測驗證（`v1` vs `v2`）

對比圖檢視：[aa_vector_hr_compare.png](comparisons/aa_vector_hr_compare.png)（上排 `1:1 原圖`，下排 `4× 像素放大`）。

| 版本 | 整張圖 (`512×512`)<br>`CLIPIQA` / **`CLIPIQA+`** / `UVQ 1.5` | 7° 淺斜線<br>`CLIPIQA` / **`CLIPIQA+`** / `UVQ 1.5` | 暗底白圓環<br>`CLIPIQA` / **`CLIPIQA+`** / **`UVQ 1.5`** |
| :--- | :---: | :---: | :---: |
| 1. `1-spp Aliased`（無抗鋸齒） | `0.7461` / `0.6109` / `3.0489` | `0.6562` / `0.5196` / `2.8945` | `0.7419` / `0.6547` / `2.4822` |
| 2. `Old AA_Synth HR`（4× sRGB Box） | `0.7052` / `0.6418` / `3.0406` | `0.6770` / `0.5689` / `2.9034` | `0.6663` / `0.6426` / `2.6068` |
| **3. `Vector-Grade HR`（Linear-Light SDF）** 🏆 | `0.6963` / **`0.6469`** / `2.9821` | **`0.6787`** / **`0.5811`** / `2.8948` | `0.6601` / **`0.6498`** / **`2.6447`** |

> **評測指標避坑筆記**：原始 zero-shot `CLIPIQA` 會把 1-spp 硬鋸齒誤當成「高銳度」而給虛高分（`0.7461`）；經人眼 MOS 微調的 **`CLIPIQA+`** 與 **`YouTube UVQ 1.5`**（暗底白圓環 `+0.163` vs 1-spp、`+0.038` vs 舊版）能準確反映出 Linear-Light SDF 的向量級平滑優勢。

---

## 五、搭配真實資料集的完整訓練資料管線（`L7` / `L8`）

1. **純抗鋸齒專家配比（`L7`）**：
   - `30%` `AA_Synth_v2`（1-spp → Linear-Light SDF HR）
   - `55%` 高 Sobel 邊緣密度 DIV2K（3 取 1 最高邊緣能量裁切，點採樣 / No-AA 降採樣，無重噪與低品質 JPEG）
   - `15%` Clean Bicubic DIV2K（保底乾淨圖銳利度）
2. **強去糊＋強去噪＋刀鋒銳化實況配比（`L8`）**：
   - `85%` DIV2K 強退化輸入（`75%` Gaussian Blur `σ∈[0.4,1.6]` + `70%` 暗噪 `σ∈[1,8]` + `65%` 串流 JPEG `q∈[45,88]`）→ **`HR-Refined`（`realesr-general-x4v3` 4×→Area 4×）＋ `USMSharp`（`weight=0.65, threshold=4`）** 銳化 Target
   - `15%` `AA_Synth_v2`（附輕微模糊，保住 UI 文字、LoL 小地圖圖示與斜線抗鋸齒）

---

## 六、快速重現指令

```bash
# 生成最新版 Vector-Grade Linear-Light SDF 抗鋸齒資料集（約 15~25 秒，12 核心並行）
/home/jason/anaconda3/envs/py310/bin/python src/gen_aa_dataset_v2.py

# 輸出目錄結構
# data/AA_Synth_v2/
# ├── train/  (2,000 組: LR 128x128 -> HR 256x256)
# └── val/    (   20 組: LR 256x256 -> HR 512x512)
```

---

## 七、進階研究：真實複雜紋理、暗部與前後景混雜合成架構（`AA_Synth_v3` 藍圖）

### 1. `AA_Synth_v2` 的真實場景盲區
`AA_Synth_v2` 解決了純幾何斜線與文字的向量級抗鋸齒，但真實 3D 遊戲（Tarkov / Sniper Elite 5 / Cyberpunk 2077 / ACC 夜賽）最難的 4 種失真在純色幾何合成中仍覆蓋不足：
1. **前後景紋理混雜（Textured Occlusion）**：有紋理的前景（迷彩服、沙包、石柱）遮擋有紋理的背景（磚牆、草叢），模型必須學會「**只平滑遮擋輪廓、保留兩側微紋理**」。
2. **暗部低對比紋理 + 暗場高光鋸齒（Dark-on-Dark + Specular Aliasing）**：夜戰常出現 `Y=0.05` 暗物體貼在 `Y=0.03` 暗牆上（且下游 `PostNet v4` 會拉亮 `2.2×`），旁側卻緊鄰 `Y=0.95` 路燈／車頭燈高光點。
3. **鏤空細結構穿透背景（Alpha-Test / Foliage / Fence Aliasing）**：鐵絲網、灌木細枝、百葉窗縫隙覆蓋在複雜背景上（DLSS/FSR 論文公認最難的次像素鋸齒）。
4. **3D 透視縮短摩爾紋（Perspective Foreshortening）**：地面石磚、遠方屋瓦、賽道柏油隨距離頻率急遽升高。

### 2. 零外部 3D 引擎的五大合成支柱（以 DF2K 3,450 張真實材質為貼圖庫）

| 支柱 | 合成機制（HR 真值 vs LR 鋸齒輸入） | 解決的真實痛點 |
| :--- | :--- | :--- |
| **1. 紋理前後景 SDF 遮擋合成**<br>*(Textured Occlusion)* | 從 DF2K 隨機抽兩張真實照片 $T_{\text{bg}}, T_{\text{fg}}$：<br>• **HR**：用解析 SDF 平滑遮罩 $\alpha_{\text{HR}}$ 在 **Linear Light (`γ=2.2`)** 合成<br>• **LR**：用硬邊 1-spp 遮罩 $\alpha_{\text{LR}}\in\{0,1\}$ 搭配 `T[::2, ::2]` 合成 | 教會小模型區分「遮擋邊緣鋸齒」與「物體表面真實紋理」，不糊掉沙包/磚牆細節 |
| **2. 暗部低對比 + 暗場高光**<br>*(Dark-on-Dark + Specular)* | 35% 樣本將 $T_{\text{bg}}, T_{\text{fg}}$ 壓暗至 `Y ∈ [0.02, 0.25]`（刻意壓低前景背景差 `ΔY ∈ [0.02, 0.12]`），疊加 1～3 處高光細條／點光源與輕微暗部 Poisson-Gaussian 噪聲 | 對齊 `PostNet v4` 暗部提亮 `2.2×` 需求，防止暗景邊緣鋸齒與暗部塊噪被放大 |
| **3. 鏤空細結構穿透背景**<br>*(Foliage / Fence Cutout)* | 用 SDF 產生細鐵絲網、交錯細枝葉、百葉窗縫隙（貼深色金屬/植物紋理），覆蓋於真實 DF2K 背景照片上 | 專攻狙擊鏡鐵絲網、草叢掩體、遠處電線等次像素鏤空鋸齒 |
| **4. 3D 透視投影紋理**<br>*(Perspective Homography)* | 對 DF2K 建築/磚地/文字施加隨機 `cv2.warpPerspective`：<br>• **HR**：4× 畫布透視變換 → Linear-Light `INTER_AREA`（等效 16× AF + SSAA）<br>• **LR**：直接 `INTER_NEAREST` 點採樣（重現關閉 AF/MSAA 的遠景摩爾紋） | 專攻賽車夜間柏油/路緣石、建築遠景牆面與斜向文字的透視鋸齒 |
| **5. 4K 實況遊戲光學 SSAA 配對**<br>*(Real Engine 4K→1080p)* | 從 4K (`3840×2160`) 遊戲實錄截幀：<br>• **HR (`1080p`)** = `4K → Area 2×`（光學 SSAA）<br>• **LR (`540p`)** = `4K → Nearest 4×`（1-spp 點採樣 + 輕微串流壓縮） | 補齊真實 3D 引擎的 PBR 材質、陰影貼圖、景深與遊戲 UI 字體分佈 |

### 3. 建議的 `AA_Synth_v3` 訓練黃金配比
- **40% 紋理前後景 SDF 遮擋合成**（45% 為暗部低對比 + 暗場高光點／細燈條）
- **25% 鏤空細結構（鐵絲網／百葉窗／交錯細枝）穿透真實背景**
- **20% 3D 透視投影紋理（斜視建築／石磚／地面）**
- **15% 實景暗底 HUD 文字／準心／小地圖圓環**

### 4. `AA_Synth_v3` 實作與抽樣檢視
- **生成腳本**：[`src/gen_aa_dataset_v3.py`](src/gen_aa_dataset_v3.py)（DIV2K 800 張 Train 紋理池 / DIV2K 100 張 Valid 獨立紋理池，零資料洩漏，12 核心生成 2,000 train + 20 val 僅需 `~30 秒`）
- **抽樣對比圖（LR 1-spp vs HR Linear SDF）**：[aa_synth_v3_samples.png](comparisons/aa_synth_v3_samples.png)

```bash
# 生成最新版真實複雜紋理 + 暗部 + 前後景混雜抗鋸齒資料集 (data/AA_Synth_v3/)
/home/jason/anaconda3/envs/py310/bin/python src/gen_aa_dataset_v3.py
```

---

## 八、遊戲深度＋體積霧資料集（`Defog_Synth`，供 `PostNet v5 / v5-MS` 去霧訓練）

針對遊戲畫面去霧需求（詳見 [`postnet_defoggy_survey.md`](postnet_defoggy_survey.md)），我們實作了基於單目深度估計與多頻 Perlin 體積霧的物理合成管線 [`src/gen_defog_dataset.py`](src/gen_defog_dataset.py)：

### 1. 生成機制（Depth-Guided Volumetric ASM）
1. 以 `depth-anything/Depth-Anything-V2-Small-hf` 對 DIV2K 800 Train / 100 Valid 推論相對深度圖 $d(x) \in [0, 1]$（`0` = 近景，`1` = 遠景，零資料洩漏）。
2. 套用**多頻 Perlin 體積霧大氣散射模型**：
   $$t(x) = \exp\!\Big(-\beta \cdot d(x) \cdot \big(1 + \gamma \cdot \text{Perlin}(x)\big)\Big), \qquad I_{\text{hazy}}(x) = J_{\text{clean}}(x)\,t(x) + A\,(1 - t(x))$$
3. **4 種遊戲場景配比**：
   - `day_fog`（35%）：白晝遠景霧，$A \in [0.70, 0.96]$，$\beta \in [0.6, 2.4]$
   - `night_mist`（35%）：夜戰冷藍／暗灰霧，先對場景施加夜間暗化作為 $J_{\text{clean}}$，再疊加暗藍灰霧 $A \in [0.16, 0.46]$
   - `battle_smoke`（15%）：戰場不均勻飄霧，強多頻 Perlin（$\gamma \in [0.4, 0.85]$）＋微帶色偏的大氣光 $A$
   - `clear`（15%）：無霧晴天保底（$I_{\text{hazy}} = J_{\text{clean}}$），防止模型誤殺無霧畫面暗部與色彩

### 2. 目錄結構與檔案命名邏輯
```text
data/Defog_Synth/
├── train/
│   ├── hazy/   # 1,600 張 512×512（DIV2K 800 Train × 2 次隨機裁切）
│   └── clean/  # 1,600 張對應無霧真值（與 hazy/ 同名一對一配對）
└── val/
    ├── hazy/   # 100 張 512×512（40 day_fog + 30 night_mist + 15 battle_smoke + 15 clear）
    └── clean/  # 100 張對應無霧真值
```
- **命名規則**：`<流水號>_<霧氣類別>.png`（如 `00000_night_mist.png`、`00001_battle_smoke.png`、`00004_day_fog.png`、`00007_clear.png`），`hazy/` 與 `clean/` 採**完全同名一對一配對**。
- **各後綴對應的 `clean/` 真值定義**：
  - `*_day_fog.png` / `*_battle_smoke.png`：`clean/` 為無霧原圖。
  - `*_night_mist.png`：`clean/` 為**暗化後的無霧夜景**（非白天亮圖），確保模型只剝除冷藍霧而不把夜戰誤拉成白天。
  - `*_clear.png`：`hazy/` 與 `clean/` 完全相同（無霧晴天保底）。
- **`train/` vs `val/` 排序**：`train/` 用 5 位數（`00000~01599`）且 4 種後綴隨機交錯（每次裁切依上述機率抽樣）；`val/` 用 4 位數（`0000~0099`）且依類別連續分組（`0000~0039` 白晝霧、`0040~0069` 夜霧、`0070~0084` 戰場煙霧、`0085~0099` 無霧保底），方便評測腳本按後綴分組計分。
- **壓縮與復現**：完整 `data/Defog_Synth/` 約 `1.4 GB`（超過 GitHub 100 MB 單檔上限），repo 內附壓縮抽樣包 [`data/Defog_Synth_sample.tar.gz`](data/Defog_Synth_sample.tar.gz)（4 類別各 5 對無損 PNG），完整資料集可隨時用下方指令在 ~3 分鐘內一鍵重建：

```bash
# 重新生成完整 data/Defog_Synth/（RTX 3060 約 174 秒）
/home/jason/anaconda3/envs/py310/bin/python src/gen_defog_dataset.py
```


