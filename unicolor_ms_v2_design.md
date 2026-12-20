# Stage 2 `UniColor-MS v2` 設計原理與架構規格書

本文件完整闡述本專案 Stage 2 統一色彩後處理模組 **`UniColor-MS v2`**（實作於 [`src/train_unicolor_ms_v2.py`](src/train_unicolor_ms_v2.py)）的物理公式、硬體 BFS TCM（768 KB SRAM）排程最佳化、5 個獨立執行期旋鈕數學推導、兩階段解耦訓練策略，以及多 Tile 實機部署規範。

---

## 一、設計動機與硬體約束

在邊緣 NPU（`128×128` Tile、INT8/W4A8、**Strict Peak TCM `< 768 KB`**、**Compiler 預設 BFS 廣度優先排程**）上，同時部署 **2× SR + Defoggy（去霧）+ Gamma / Contrast / Saturation + Local Enhance（局部暗部拉亮）** 面臨三大瓶頸：

1. **BFS 排程下的多分支 SRAM 爆炸**：
   - 舊版架構將 `LR (48 KB)` 同時分叉給 `SR`、`PostNet v5-MS`、`GlobalToneChain`、`PostNet v4`；BFS 逐層推進時所有未匯合分支 buffer 同時常駐 TCM，峰值衝破 **`~920 KB > 768 KB`**（被迫 spill DDR）。
2. **`256×256×3` 高解析度記憶體頻寬浪費**：
   - 舊版在 `PixelShuffle(2)` 之後於 `256×256×3`（單張 `192 KB`）上反覆讀寫 6 次（Defog、2× Zero-DCE、Rec.601 Luma、Sat/Contrast、Local Gain）。
3. **多任務同時訓練的梯度衝突與無法獨立開關**：
   - 去霧需要「減去大氣光、壓回深黑位」，而暗部增強需要「拉亮低亮度區」；直接混訓會互相拉扯，且缺乏 `(defog, gamma, sat, contrast, local)` 的獨立執行期控制。

> **核心破局思想**：將所有色彩增強以**數學等價**方式搬至 `PixelShuffle(2)` **之前的 `128×128×12` Subpixel 空間**，串列接在 Stage 1 SR 之後執行——讓 Stage 1 所有 SR buffer 完全釋放後才啟動 Stage 2，達成 **零 `256²` 算子、BFS Peak TCM 嚴格鎖死 `448 KB`、5 旋鈕位元級直通**！

---

## 二、整體架構與 BFS Live SRAM 逐層精算

```mermaid
flowchart TD
    YSUB["Stage 1 SR 輸出 y_sub<br/>128×128×12 (192 KB)<br/>※ 此刻 Stage 1 所有中間 Buffer 已全部釋放"]

    subgraph FEAT["1. 多尺度物理特徵提取 (BFS Peak = 448 KB)"]
        direction TB
        M128["Subpixel Mean (4 subpixels 平均)<br/>m_128: 128×128×3 (48 KB)"]
        DC["Zero-Param Dark Channel<br/>min_c + MinPool 5×5 → dark: 128×128×1 (16 KB)"]
        FLOC["local_in: Conv 3×3 (4→8) + ReLU<br/>f_loc: 128×128×8 (128 KB)"]

        FDS["AvgPool 4×4 (stride=4)<br/>f_ds: 32×32×8 (8 KB)"]
        C1["ctx1: Conv 3×3 (8→24) + ReLU<br/>c1: 32×32×24 (24 KB)"]
        GLOB["GlobalAvgPool (32²→1²) + ctx_glob 1×1 (24→24)<br/>g_ctx: 1×1×24 (僅 24 Bytes！)<br/>※ 多 Tile 部署由整幀縮圖算一次共用"]
        C2["ctx2: Conv 3×3 (24→24) + ReLU (輸入 c1 + g_ctx)<br/>ctx_proj: Conv 1×1 (24→8) + ReLU → 32×32×8 (8 KB)"]
        UP4["Bilinear 4×<br/>f_ctx_up: 128×128×8 (128 KB)"]

        FUSE["Concat(f_loc, f_ctx_up) → 128×128×16<br/>fuse: Conv 1×1 (16→8) + ReLU → f: 128×128×8 (128 KB)"]
    end

    subgraph HEADS["2. 兩階段解耦預測頭 + 5 旋鈕代數合成"]
        direction TB
        HDF["head_defog: Conv 1×1 (8→4, Zero-Init)<br/>+ AvgPool 3×3 Guardrail → a1 (1ch), b1 (3ch)"]
        HLOC["local_mid 1×1 (8→8)+ReLU → head_local 1×1 (8→1, Zero-Init)<br/>+ AvgPool 5×5 Guardrail → g_loc (1ch)"]
        GAM["Zero-DCE 2-iter Local Gamma Linearization<br/>m1 = a1·m_128 + b1 → g_gamma (3ch)"]
        MUL["乘法複合 (128×128×12 Subpixel 原地計算)<br/>A = g_loc·g_gamma·a1, B = g_loc·g_gamma·b1<br/>y1 = clamp(A_sub · y_sub + B_sub, 0, 1)"]
        SC["逐像素 Rec.601 Saturation + Contrast (128×128×12)<br/>y_enh = clamp(c·s·y1 + c(1-s)·Y + 0.5(1-c), 0, 1)"]
    end

    PS["PixelShuffle (r=2) — 唯一 256² 算子<br/>Final Output: 256×256×3 (192 KB)"]

    YSUB --> M128
    YSUB -->|"唯一跨段殘差 (192 KB)"| MUL
    M128 --> DC
    M128 --> FLOC
    DC --> FLOC
    FLOC --> FDS
    FDS --> C1
    C1 --> GLOB
    C1 --> C2
    GLOB --> C2
    C2 --> UP4
    FLOC --> FUSE
    UP4 --> FUSE
    FUSE --> HDF
    FUSE --> HLOC
    HDF --> GAM
    M128 --> GAM
    HDF --> MUL
    GAM --> MUL
    HLOC --> MUL
    MUL --> SC
    SC --> PS
```

### 逐層 Dimension、參數量與 BFS Live TCM 精算表（`128×128×12` Input，INT8）

| 執行步驟 / 層名稱 | 算子規格 | Output Dim (`H×W×C`) | 參數量 | 該層 Buffer | **BFS 同時存活總 TCM** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Input `y_sub`** | Stage 1 SR 匯合輸出 | `128×128×12` | `0` | `192 KB` | `192 KB` |
| **`m_128` + `dark`** | Subpixel Mean + `min_c/MinPool 5×5` | `128×128×4` | `0` | `64 KB` | `256 KB` |
| **`local_in + ReLU`** | `Conv 3×3 (4→8), s=1, p=1` | `128×128×8` | `296` | `128 KB` | `384 KB` *(含 `m_128`)* |
| **`AvgPool(4)` → `ctx1`** | `AvgPool 4×4` → `Conv 3×3 (8→24)+ReLU` | `32×32×24` | `1,752` | `24 KB` | `392 KB` |
| **`GlobalAvgPool` → `ctx_glob`** | `AdaptiveAvgPool(1)` → `Conv 1×1 (24→24)+ReLU` | `1×1×24` | `600` | **`24 B`** | `392 KB` *(0 KB 增幅！)* |
| **`ctx2` → `ctx_proj`** | `Conv 3×3 (24→24)+ReLU` → `Conv 1×1 (24→8)+ReLU` | `32×32×8` | `5,408` | `8 KB` | `376 KB` |
| **`Bilinear 4×` (`f_ctx_up`)** | `32×32×8 → 128×128×8` | `128×128×8` | `0` | `128 KB` | **`448 KB`（全圖峰值！）** |
| **`fuse + ReLU`** | `Conv 1×1 (16→8)` | `128×128×8` | `136` | `128 KB` | `368 KB` |
| **`head_defog`** *(Zero-Init)* | `Conv 1×1 (8→4)` + `AvgPool 3×3` | `128×128×4` | `36` | `64 KB` | `384 KB` |
| **`local_mid` → `head_local`** | `Conv 1×1 (8→8)+ReLU` → `Conv 1×1 (8→1)` + `AvgPool 5×5` | `128×128×1` | `81` | `16 KB` | `336 KB` |
| **Subpixel 5-Knob + `PixelShuffle(2)`** | 原地仿射 + Rec.601 3×3 → `DepthToSpace(2)` | **`256×256×3`** | `0` | `192 KB` | `384 KB` |
| **總計** | **純標準 NPU 算子（零 `256²` 運算）** | **`256×256×3`** | **`8,309`**<br>*(INT4 `4.06 KB`)* | — | **Peak = `448 KB << 768 KB`** |

> **關鍵硬體洞見**：全圖 BFS Peak 卡在 `128×128` 拼接點（`y_sub 192 + f_loc 128 + f_ctx_up 128 = 448 KB`），因此我們在 **`32×32`** 層內放心將通道擴寬至 **`24ch`**（佔整顆頭 84% 權重，卻僅佔 `24 KB` SRAM 與極微 MACs），離開 `32×32` 前再用 `ctx_proj (24→8)` 壓回 `8ch`——**語意去霧容量放大 3 倍，BFS Peak SRAM 卻 0 KB 增加！**

---

## 三、五大核心設計原理（數學與物理推導）

### 原理 1：零參數物理暗通道（Dark Channel Prior）＋ `128×128` 邊緣保真支線
- 根據大氣散射模型（ASM）：$I(x) = J(x)\,t(x) + A\,(1 - t(x))$，對無霧前景物體而言局部三通道最小值趨近於 0，因此：
  $$I_{\text{dark}}(x) = \min_{y \in \Omega_{5\times 5}(x)} \Big(\min_{c \in \{B,G,R\}} I_c(y)\Big) \approx A\,(1 - t(x))$$
- 直接在 `128×128` 將 `dark (1ch)` 與 `m_128 (3ch)` 拼接送入 `local_in (Conv 3×3: 4→8)`：
  - **零參數**直接提供物理霧濃度先驗。
  - 在 `128×128` 完整保留 **1 像素級前景物體輪廓**（對比純 `64²` 單鏈架構，可將濃霧人像／樹葉周圍光暈大幅收斂）。

### 原理 2：`32×32` 寬語意分支 + `1×1` 全域大氣光估計（`GlobalAvgPool`）
- 大氣光 $A$ 是**整張畫面的全域物理常數**；純局部卷積（感受野 `~48px`）面對大片白牆或純藍天空時容易誤判為白晝濃霧。
- 在 `32×32×24` 層內加入 `g_ctx = ReLU(Conv1x1(AdaptiveAvgPool2d(1)(c1)))` 並以殘差 `c1 + g_ctx` 注入：
  - 僅佔 **24 Bytes**，卻讓模型具備 **100% 全視野大氣光感知**。
  - **實測成效**：無霧晴天保底 `CLEAR` 從 `30.64 dB` 暴漲至 **`61.06 dB / 0.9990 SSIM`**，黃昏獵豹（`0062_night_mist`）從舊版 `19.3 dB`（大光暈）躍升至 **`37.3 dB`（光暈 100% 消失）**！

### 原理 3：精準 ASM 4-Channel 參數化與「乘法複合代數」
1. **為何 `head_defog` 採用 `4ch (1ch a + 3ch b_BGR)` 而非 `6ch (3a + 3b)`？**
   - 反解 ASM 得：$J_c(x) = \underbrace{\frac{1}{t(x)}}_{a(x)\text{ (1ch)}} I_c(x) \underbrace{- A_c\Big(\frac{1}{t(x)} - 1\Big)}_{b_c(x)\text{ (3ch)}}$。
   - 物理上透射率 $1/t(x)$ 三色共用（1 通道），僅大氣光偏移 $b_{\text{BGR}}$ 帶色偏（3 通道）。鎖定單通道 $a$ 消除了多餘自由度，精準還原深邃黑位（暗部 `<0.01` 佔比 `6.82%`，對齊 GT `9.09%`）與飽滿自然飽和度。
   - 搭配較緊緻的 **`AvgPool 3×3` Guardrail**（取代舊版 `5×5`），將前景輪廓光暈半徑再縮小 ~40%。
2. **為何 `Defog` 與 `Gamma + Local` 必須用「乘法複合」而非線性相加？**
   - 連續套用去霧 $f_1(y) = a_1 y + b_1$ 與色調縮放 $f_2(z) = g_{\text{total}} \cdot z$ 的嚴格數學複合為：
     $$f_2\big(f_1(y)\big) = \underbrace{(g_{\text{total}} \cdot a_1)}_{A_{\text{128}}}\,y + \underbrace{(g_{\text{total}} \cdot b_1)}_{B_{\text{128}}}$$
   - 若誤用加法 `1 + Δa_1 + Δa_2` 會在濃霧與調色雙開時造成暗部泛綠；改採嚴格乘法複合後，兩者在 `128×128` 合併成**單次 `Mul + Add`**，零色偏且零額外算力。

### 原理 4：5 個獨立執行期旋鈕與 `(0, 1, 1, 1, 0)` 位元級直通

呼叫介面：`forward_subpixel(y_sub, defog=0.0, gamma=1.0, sat=1.0, contrast=1.0, local=0.0)`

| 旋鈕 | 預設直通值 | 建議範圍 | 內部數學公式（全在 `128×128` Subpixel 完成） |
| :--- | :---: | :---: | :--- |
| **`defog`** | **`0.0`** | `[0.0, 1.0]` | $a_1 = \text{clamp}(1 + \text{defog}\cdot \Delta a,\; 0.70, 3.00),\;\; b_1 = \text{clamp}(\text{defog}\cdot \Delta b_{\text{BGR}},\; -0.85, 0.40)$ |
| **`gamma`** | **`1.0`** | `[0.7, 1.3]` | 對去霧後亮度 $m_1 = a_1 m_{128} + b_1$ 迭代 2 次 Zero-DCE：$m_g \leftarrow m_g + 1.5(1-\gamma)m_g(1-m_g)$，等效增益 $g_\gamma = m_g / m_1$ |
| **`local`** | **`0.0`** | `[0.0, 1.0]` | $g_{\text{loc}} = \text{clamp}(1 + \text{local}\cdot \Delta d_{\text{loc}},\; 0.75, 2.20)$ *(由 Stage 2 獨立 `head_local` 預測)* |
| **`sat`** | **`1.0`** | `[0.0, 2.0]` | 於 `128×128×12` 重塑 `(B, 3, 4, H, W)` 算**逐像素** Rec.601 亮度 $Y = 0.114B + 0.587G + 0.299R$，零邊界溢色 |
| **`contrast`** | **`1.0`** | `[0.7, 1.4]` | 與 `sat` 摺疊為單次線性運算：$y_{\text{out}} = \text{clamp}\!\big((c\cdot s)\,y_1 + c(1-s)\,Y + 0.5(1-c),\; 0, 1\big)$ |

- **位元級 Identity 保證**：當 `(defog=0, gamma=1, sat=1, contrast=1, local=0)` 時，實測 `max_diff = 0.00000000`。
- **場景預設值建議**：
  - **日間／一般清晰畫面**：`(defog=0.0, gamma=1.00, sat=1.12, contrast=1.02, local=0.00)`（避免在亮景同時疊加 `gamma<1` 與 `local>0` 造成 `g_total > 1.35×` 而使亮部過曝）。
  - **夜戰／暗場遊戲**（Tarkov / Sniper Elite 5）：`(defog=0.5~0.7, gamma=0.86, sat=1.22, contrast=1.06, local=0.5~0.6)`。
  - **進階防過曝護欄（可選）**：若希望日間開著 `local > 0` 也不會拉爆亮部，可在公式中對 `d_loc` 乘上 `(1 - m_128)` 亮部衰減係數。

### 原理 5：兩階段解耦訓練（2-Stage Decoupled Training）與 Chroma 色差 Loss
- **Stage 1（6,000 iters — 100% 專注去霧）**：
  - 全網路（`local_in ~ head_defog`）僅訓練去霧任務，完全不受 `local` 暗部拉亮梯度干擾。
  - Loss = $\mathcal{L}_{\text{Charb}} + 0.15\,\mathcal{L}_{\text{Sobel-Edge}} + 0.15\,\mathcal{L}_{\text{Chroma}}$，其中色差項 $\mathcal{L}_{\text{Chroma}} = \frac{1}{2}\big(\|(B-G)_p - (B-G)_t\|_1 + \|(R-G)_p - (R-G)_t\|_1\big)$ 專門對齊去霧後的色彩飽和度。
- **Stage 2（2,000 iters — 凍結去霧主幹，單訓局部增強頭）**：
  - 凍結 `local_in ~ head_defog` 所有權重（`requires_grad = False`），僅訓練 `local_mid + head_local`（81 參數），以 `PostNet v4` 的 `LocalGainHead` 為教師蒸餾。
  - **好處**：去霧精度 **0.00 dB 退化**，且局部增強頭完整繼承多尺度語意特徵！

---

## 四、多 Tile 實機部署關鍵規範（Frame-Global / ROI-Global `g_ctx`）

> [!IMPORTANT]
> **`GlobalAvgPool` 在多 Tile (`128×128`) 推論時的必備處理！**
> - 若在多個 `128×128` Tile 上**各自**獨立執行 `AdaptiveAvgPool2d(1)`，純白天空 Tile 與深色前景 Tile 會算出截然不同的 `g_ctx`，導致相鄰 Tile 拼貼處出現明顯的明暗斷層（即使是 `2×2 = 4` Tiles 的局部 ROI，也會在正中央形成十字接縫）。
> - **核心原則**：**只要超過 1 個 Tile，同一區域內的所有 Tile 就必須共用同一組 `24-float`（INT8 僅 `24 Bytes`）的 `g_ctx`**，搭配 **`overlap=8`（8px Halo）** 推論，即可同時保有 `61 dB` 無霧判別力與 **100% 無縫拼接**。

### 依實機應用場景的三種標準部署模式

| 部署場景 | 需要共用 `g_ctx` 嗎？ | 推薦實作方式 | 額外算力／SRAM 開銷 |
| :--- | :---: | :--- | :--- |
| **1. 單 Tile ROI**<br>(`128×128` LR → `256×256` HR) | 不需要（僅 1 個 Tile） | 直接原地跑 `GlobalAvgPool`，無拼貼接縫問題。 | **`0`** |
| **2. 局部多 Tile ROI**<br>*(例如狙擊鏡／後照鏡 `2×2 = 4 tiles` = `256×256` LR)* | **需要！**<br>*(否則正中央會出現十字明暗斷層)* | **不需縮放整張 1080p 畫面！** 僅對此 4 個 ROI Tile 共用同一組 `g_ctx`：<br>• **即時遊戲影片（推薦）— 1-Frame Pipelining**：跑第 $t$ 幀 4 個 Tile 時順手累加各 Tile 的 `mean(c1)`（24 個數），除以 4 後過一次 `ctx_glob`（576 MACs），直接給第 $t+1$ 幀的 4 個 Tile 共用。<br>• **首幀／靜態單圖**：將 `256×256` ROI 做一次 `2×2` Box-Average 成 `128×128`，跑前半段取得 1 組 `g_ctx`。 | **幾乎為 `0`**<br>*(1-Frame Pipelining 零縮圖開銷；僅 24 Bytes 暫存 + 576 MACs)* |
| **3. 全畫面多 Tile**<br>*(例如 `1920×1080` 整幀)* | **需要！**<br>*(已於 DIV2K 4 張大圖實測驗證)* | • **靜態單圖／首幀**：每幀開頭把整張 LR 縮成單張 `128×128` 跑一次前半段（`local_in → ctx1 → GlobalAvgPool → ctx_glob`），整幀只算這 1 次，產出 `1×1×24` 廣播給全圖所有 Tile。<br>• **60 FPS 影片串流**：同樣可用 **1-Frame Pipelining**（將第 $t$ 幀所有 Tile 的 `mean(c1)` 累加平均後送入 `ctx_glob`，作為第 $t+1$ 幀全域 `g_ctx`），連縮圖開銷都能歸零。 | 縮圖版 `~0.01 ms`；<br>Pipelining 版 **`~0 ms`** |

> [!TIP]
> **為什麼狙擊鏡 ROI「只平均 ROI 內 4 個 Tile」反而比「整張 1080p 縮圖」更好？**
> - 狙擊鏡開鏡時，畫面外圍常有大面積**黑色遮罩（Scope Vignette / Bezel）**或近景暗部；若拿整張 1080p 畫面來算 `g_ctx`，黑色外框會把全域平均亮度拉低，反而誤導鏡內遠景的大氣光估計。
> - 直接對 **ROI 內的 4 個 Tile** 做 **1-Frame Pipelining**（60 FPS 相鄰幀間隔僅 16.7 ms，場景亮度高度連續；鏡頭大幅切換／開鏡首幀再補算 1 次 `2×2` 縮圖或平滑權重即可），既**省掉整幀縮圖**、**徹底消除 4 Tile 十字接縫**，又能讓大氣光估計 100% 聚焦在鏡內目標區！

---

## 五、雙實作路線選型與 4-Tile 消融實測（Option B 預設免 `g_ctx` vs Option A 保留復現版）

經過完整的 4-Tile（`2×2` ROI, `overlap=8` LR）與 12-Tile DIV2K 消融實測，本專案同時保留兩套完全共享 `128×128×12` Subpixel 框架與 **`448 KB` BFS Peak TCM** 的 Stage 2 實作：

1. **Option B（預設實機部署版 — `UniColor-NoGlobal-Lite`，`2,873` params / INT4 `1.40 KB`，零跨 Tile 狀態）**：
   - 實作於 [`src/train_unicolor_noglobal_lite.py`](src/train_unicolor_noglobal_lite.py)，權重：`runs/unicolor_noglobal_lite/best_unicolor_noglobal_lite.pt`（另保留 24ch 版 `best_unicolor_noglobal_24ch.pt`）。
   - **完全移除 `GlobalAvgPool / g_ctx`**，100% Tile 獨立，不需任何跨 Tile 共享或 1-Frame Pipelining；以 `ch_loc=8, ch_ctx=12` + `AvgPool 5×5` Guardrail 取代舊版 `Old v5-MS`（比舊版 `3,532` params 還小 `-18.7%`！）。
   - **關鍵修復（Serial `m1 → PostNet-v4 117p`）**：原本若將凍結的無 `g_ctx` 去霧特徵 `f` 直接餵給 `local_mid`，會在夜戰中亮區（如 Sniper Elite 5 地板）造成過曝反藍；改為在去霧之後，把去霧後的 `m1 = clamp(a1·m_128 + b1, 0, 1)`（`48 KB`，本來就要給 Gamma 用）**串列**送入經驗證的 `117-param` `PostNet v4` `LocalGainHead`（`Conv3×3(3→4)+ReLU → Conv1×1(4→1) → AvgPool5×5`，執行時 `f` 已釋放，Peak 僅 `368 KB << 448 KB`），**100% 消除地板過曝與暗牆糊化**，與舊版 `Old v5-MS + PostNet v4` 暗場風格完全一致！

2. **Option A（高畫質對照保留版 — `UniColor-MS v2 + Shared g_ctx`，`8,309` params / INT4 `4.06 KB`）**：
   - 完整保留於 [`src/train_unicolor_ms_v2.py`](src/train_unicolor_ms_v2.py)（訓練）與 [`src/eval_gctx_ablation.py`](src/eval_gctx_ablation.py)（4-Tile / 12-Tile 推論與消融驗證），權重：`runs/unicolor_ms_v2/best_unicolor_ms_v2.pt`。
   - **核心優勢**：加上 24-Byte 跨 Tile 共用 `g_ctx`（可用 1-Frame Pipelining 零縮圖開銷傳遞）後，剪影白光暈幾乎完全消失（黃昏獵豹 `19.5 → 36.7 dB`）、無霧晴天保底飆升至 **`60.67 dB`**（不會誤傷無霧白色物體）。
   - **復現指令**：
     ```bash
     # 復現 Option A (Shared g_ctx) 訓練
     python src/train_unicolor_ms_v2.py
     # 復現 Option A (Shared vs Per-Tile NO-Share vs No-Global) 4-Tile / 12-Tile 消融比較
     PYTHONPATH=src python src/eval_gctx_ablation.py
     # 復現 Option B (NoGlobal-Lite 2.8K) 訓練與四方總對比
     PYTHONPATH=src python src/train_unicolor_noglobal_lite.py
     PYTHONPATH=src python src/eval_noglobal_final.py
     ```

### 4-Tile (`2×2` ROI, `overlap=8` LR) 全面對比總表（100 張 `Defog_Synth/val` + CPU-1T 延遲）

| 模型版本 | 參數量 (INT4) | BFS Peak TCM | 需跨 Tile `g_ctx`？ | `DAY_FOG` | `NIGHT_MIST` | `BATTLE_SMOKE` | `CLEAR` 保底 | 4-Tile `seam_mae` | CPU-1T 延遲 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 舊版 3 套並聯 *(Old v5-MS + PostNet v4)* | `3,532` (`1.72 KB`) | `~920 KB` ❌ | ❌ 不需要 | `18.70 dB` | `22.37 dB` | `20.37 dB` | `30.68 dB` | `3.82` | `7.20 ms` |
| **Option B 預設：`NoGlobal-Lite (12ch+m1)` ✅** | **`2,873` (`1.40 KB`)** | **`448 KB` ✅** | ❌ **不需要** | **`18.73 dB`** | `22.39 dB` | `20.28 dB` | `35.88 dB` | `3.93` | `4.78 ms` (`-33.6%`) |
| Option B 加寬：`NoGlobal-24ch (24ch+m1)` | `7,745` (`3.78 KB`) | `448 KB` ✅ | ❌ 不需要 | `18.59 dB` | `22.58 dB` | `20.57 dB` | `33.58 dB` | `4.26` | `4.34 ms` (`-39.7%`) |
| Option A 錯誤示範：`v2 Per-Tile NO-Share` | `8,309` (`4.06 KB`) | `448 KB` ✅ | ❌*(未共用)* | `18.15 dB` | `23.59 dB` | `21.31 dB` | `48.28 dB` | **`10.90` ❌** | `4.25 ms` |
| **Option A 保留：`v2 Shared g_ctx` 🏆** | `8,309` (`4.06 KB`) | **`448 KB` ✅** | ✅ `24 Bytes` | `17.16 dB` | **`24.00 dB`** | **`21.64 dB`** | **`60.67 dB`** | **`3.23` ✅** | **`4.25 ms` (`-41.0%`)** |

---

## 六、演進歷程與視覺驗證索引

### 1. 架構演進對照（Full `512×512` 100 張 `Defog_Synth/val`）

| 版本 | 參數量 (INT4) | BFS Peak TCM | `256²` 讀寫 | `NIGHT_MIST` | `BATTLE_SMOKE` | `CLEAR` 保底 | `DAY_FOG` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 舊版 3 套並聯 *(v5-MS + GlobalTone + v4)* | `3,532` (`1.72 KB`) | `~920 KB` ❌ | 6 次 | `22.37 dB` | `20.38 dB` | `30.64 dB` | `18.74 dB` |
| `UniColor v1` *(32² 單鏈加法)* | `4,080` (`2.0 KB`) | `288 KB` ✅ | 0 次 | `22.61 dB` | `18.88 dB` | `29.32 dB` | `17.10 dB` |
| `UniColor v2` *(64² 乘法+5旋鈕)* | `5,323` (`2.6 KB`) | `288 KB` ✅ | 0 次 | `21.81 dB` | `20.01 dB` | `28.69 dB` | `17.57 dB` |
| `UniColor v3` *(+198p 1×1 去光暈)* | `5,521` (`2.7 KB`) | `336 KB` ✅ | 0 次 | `21.97 dB` | `19.98 dB` | `28.15 dB` | `17.60 dB` |
| `UniColor-MS v1` *(串列 128²/32² 混訓)* | `2,243` (`1.1 KB`) | `448 KB` ✅ | 0 次 | `21.51 dB` | `20.49 dB` | `28.83 dB` | `18.27 dB` |
| **Option B：`NoGlobal-Lite (2.8K, 免 g_ctx)` ✅** | **`2,873` (`1.40 KB`)** | **`448 KB` ✅** | **0 次** | `22.40 dB` | `20.28 dB` | `37.27 dB` | **`18.76 dB`** |
| **Option A：`UniColor-MS v2 (8.3K, Shared g_ctx)` 🏆** | `8,309` (`4.06 KB`) | **`448 KB` ✅** | **0 次** | **`24.05 dB`** | **`21.83 dB`** | **`61.06 dB`** | `17.43 dB` |

### 2. 視覺對照與 5×5 旋鈕表
- **Option B（`NoGlobal-Lite 2.8K`）修復地板過曝後 vs 舊版 `Old v5-MS+PostNet` vs Option A（4-Tile 實測）**：
  - Sniper Elite 5 實機 5 旋鈕全開：[`final_4tile_sniper_fixed_5knob.png`](comparisons/old_vs_noglobal/final_4tile_sniper_fixed_5knob.png)
  - Tarkov 夜戰 5 旋鈕全開：[`final_4tile_tarkov_fixed_5knob.png`](comparisons/old_vs_noglobal/final_4tile_tarkov_fixed_5knob.png)
  - 濃霧企鵝：[`final_4tile_0000_day_fog.png`](comparisons/old_vs_noglobal/final_4tile_0000_day_fog.png) ｜ 黃昏獵豹：[`final_4tile_0062_night_mist.png`](comparisons/old_vs_noglobal/final_4tile_0062_night_mist.png)
- **Option A `g_ctx` 消融（Shared vs Per-Tile NO-Share vs No-Global）**：
  - 黃昏獵豹 4-Tile：[`4tile_ablation_0062_night_mist.png`](comparisons/gctx_ablation/4tile_ablation_0062_night_mist.png) ｜ 海灘棕櫚樹：[`4tile_ablation_0005_day_fog.png`](comparisons/gctx_ablation/4tile_ablation_0005_day_fog.png) ｜ DIV2K 12-Tile：[`multitile_div2k_0801_defog1.png`](comparisons/gctx_ablation/multitile_div2k_0801_defog1.png)
- **5×5 單旋鈕控制變因表（白晝濃霧 / 塔科夫夜戰）**：
  - [`unicolor_ms_v2_5knob_grid_day_fog.png`](comparisons/unicolor_head/unicolor_ms_v2_5knob_grid_day_fog.png) ｜ [`unicolor_ms_v2_5knob_grid_tarkov.png`](comparisons/unicolor_head/unicolor_ms_v2_5knob_grid_tarkov.png)
- **端到端 DIV2K（`L8 SR W4A8 + UniColor-MS v2`，Frame-Global 無縫驗證）**：
  - [`e2e_div2k_0801.png`](comparisons/e2e_div2k/e2e_div2k_0801.png) ｜ [`e2e_div2k_0808.png`](comparisons/e2e_div2k/e2e_div2k_0808.png) ｜ [`e2e_div2k_0812.png`](comparisons/e2e_div2k/e2e_div2k_0812.png) ｜ [`e2e_div2k_0816.png`](comparisons/e2e_div2k/e2e_div2k_0816.png)
