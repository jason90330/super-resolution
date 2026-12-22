# Stage 2 統一色彩後處理架構規格書（Option A `UniColor-MS v2` ＋ Option B `UniColor-NoGlobal-Lite`）

本文件為本專案 **Stage 2 統一色彩後處理**（整合 **Defoggy 去霧 ＋ Gamma Correction ＋ Local Enhance 局部增強 ＋ Saturation 飽和度 ＋ Contrast 對比度**）的**唯一架構規格來源（Single Source of Truth）**。

> [!IMPORTANT]
> ### 最終架構選型定案（經 SOTA 全圖/Tile 實測、真實行車濃霧與 `Option B v2` 去光暈消融後拍板）
> 1. **🏆 畫質與抗偽影最優解 — Option A（`UniColor-MS v2 + 24-Byte 1-Frame Pipelining g_ctx`，`8,309` params / INT4 `4.06 KB`、`3.25 ms`、`448 KB` Peak）**：
>    - 經 `Option B v2` 消融（[`postnet_defoggy_survey.md` §6.5](postnet_defoggy_survey.md#5-option-b-物體邊緣亮白光暈halo--ringing根因剖析與消融實驗option-b-v2)）證實：深色物體剪影外圈 24–32 px 白光暈源於**純局部感受野地平線效應**，無法靠 Guided Filter 或局部 Loss 突破（且 `k=11` Guided Filter 讓延遲暴增 5.7×）。
>    - **只要硬體允許跨 Tile 傳遞 `24 Bytes` 的 `g_ctx`（60 FPS 影片用 1-Frame Pipelining 零縮圖開銷）**，Option A 是**唯一同時達成「剪影零光暈（獵豹 `36.7 vs 19.5 dB`）＋ 行車天空零紫偏 ＋ Tile-Based 總平均 `26.41 dB` 反超所有 Edge SOTA ＋ 全場最低接縫 `3.23` ＋ 比 Option B 還快（`3.25 ms`）」**的最優架構！
> 2. **純零跨 Tile 狀態妥協版 — Option B v1（`UniColor-NoGlobal-Lite`，`2,873` params / INT4 `1.40 KB`、`3.49 ms`、`448 KB` Peak）**：
>    - 僅在硬體**完全無法跨 Tile 保留任何 24-Byte 狀態**時採用；**保留 `v1`（不採用慢 5.7× 的 `v2` Guided Filter）**。實機行車場景建議將 `defog` 旋鈕設在 **`0.50 ~ 0.65`** 以大幅收斂紫偏，並接受純局部感受野的剪影外圈光暈物理上限。

- **Option B v1（零跨 Tile 狀態版）**：[`src/train_unicolor_noglobal_lite.py`](src/train_unicolor_noglobal_lite.py)（權重：`runs/unicolor_noglobal_lite/best_unicolor_noglobal_lite.pt`）
- **Option A（24-Byte Shared `g_ctx` 最優畫質版）**：[`src/train_unicolor_ms_v2.py`](src/train_unicolor_ms_v2.py)（權重：`runs/unicolor_ms_v2/best_unicolor_ms_v2.pt`）

> **與其他文件的分工**：
> - 去霧文獻調研、`Defog_Synth` 合成方法、早期 `PostNet v5 / v5-MS`、真實行車濃霧實測（`Foggy Driving` + 1080p 行車片）與色偏／光暈消融請見 [`postnet_defoggy_survey.md`](postnet_defoggy_survey.md)。
> - 早期獨立版 `PostNet v3 / v4` 與 `256²` Global Tone 演進歷史請見 [`postnet_survey_expr.md`](postnet_survey_expr.md)。

---

## 一、設計動機與硬體約束

在邊緣 NPU（`128×128` Tile、INT8/W4A8、**Strict Peak TCM `< 768 KB`**、**Compiler 預設 BFS 廣度優先排程**）上，舊版把 `SR`、`PostNet v5-MS`、`GlobalToneChain`、`PostNet v4` 四路並聯接在 `LR` 上，導致：
1. **BFS Peak TCM 爆表（`~920 KB > 768 KB`）**：未匯合的並聯分支同時常駐 SRAM。
2. **`256×256×3` 高解析度反覆讀寫 6 次**：記憶體頻寬與延遲浪費嚴重（CPU-1T `7.20 ms`）。

**核心破局思想**：把所有 5 項後處理（Defog / Gamma / Local / Saturation / Contrast）以**數學等價**搬到 `PixelShuffle(2)` **之前的 `128×128×12` Subpixel 空間**，串列接在 Stage 1 SR 之後執行——等 Stage 1 SR Buffer 全數釋放才啟動 Stage 2，達成 **零 `256²` 算子、BFS Peak 鎖死 `448 KB`、延遲砍半、`(0,1,1,1,0)` 位元級直通**。

---

## 二、預設版架構圖（Option B：`UniColor-NoGlobal-Lite`，`2,873` params，免 `g_ctx`）

下圖將 **Defog / Gamma / Local / Saturation / Contrast** 五大後處理拆成清楚的 **5 個積木步驟（Step 1 ~ Step 5）**，一眼看懂每個功能在哪一塊執行：

```mermaid
flowchart TD
    YSUB["輸入：Stage 1 SR 輸出 y_sub<br/>128×128×12 (192 KB)<br/>※ 此刻 Stage 1 所有 SR Buffer 已全部釋放"]
    M128["Step 0：Subpixel 平均<br/>m_128 = mean(4 subpixels)<br/>128×128×3 (48 KB)"]

    subgraph S1["Step 1：Defoggy 去霧模組 (2,756 params, BFS Peak = 448 KB)"]
        direction TB
        DC["Dark Channel (0 params)<br/>min_c + MinPool 5×5 → dark (128²×1, 16 KB)"]
        LOC["local_in: Conv 3×3 (4→8)+ReLU<br/>f_loc: 128×128×8 (128 KB)"]
        CTX["32×32 Context 分支 (無 GlobalAvgPool！)<br/>AvgPool4 → ctx1 Conv3×3(8→12)+ReLU<br/>→ ctx2 Conv3×3(12→12)+ReLU → ctx_proj 1×1(12→8)<br/>→ Bilinear 4× → f_ctx_up: 128×128×8 (128 KB)"]
        FUSE["Concat(f_loc, f_ctx_up) → fuse 1×1(16→8)+ReLU<br/>head_defog 1×1(8→4) + AvgPool 5×5<br/>輸出 a1 (1ch), b1 (3ch)"]
        M1["計算去霧後縮圖 m1 = clamp(a1·m_128 + b1, 0, 1)<br/>128×128×3 (48 KB)<br/>※ 此刻 f_loc / f_ctx_up / f 全部釋放！"]
        DC --> LOC
        LOC --> CTX
        LOC --> FUSE
        CTX --> FUSE
        FUSE --> M1
    end

    subgraph S2["Step 2：Gamma Correction 全域伽瑪校正 (0 params)"]
        direction TB
        GAM["輸入 m1 (128²×3)<br/>Zero-DCE 迭代 2 次：m_g ← m_g + 1.5(1-γ)·m_g(1-m_g)<br/>等效縮放增益：g_gamma = clamp(m_g / m1, 0.50, 2.40)<br/>輸出 g_gamma: 128×128×3 (48 KB)"]
    end

    subgraph S3["Step 3：Local Enhance 局部暗部增強 (PostNet v4, 117 params)"]
        direction TB
        LH["輸入 m1 (128²×3) ※ 直接看真實亮度，絕不誤爆亮地板！<br/>local_s: Conv 3×3(3→4)+ReLU (64 KB)<br/>→ local_g: Conv 1×1(4→1) → clamp(1+local·h, 0.75, 2.20)<br/>→ AvgPool 5×5 Guardrail → g_loc: 128×128×1 (16 KB)"]
    end

    subgraph S4["Step 4：Subpixel 乘法複合 (Defog + Gamma + Local 一次摺疊，0 params)"]
        direction TB
        MUL["g_total = g_loc · g_gamma<br/>A_128 = clamp(g_total · a1),  B_128 = clamp(g_total · b1)<br/>原地套用於 y_sub (128×128×12)：<br/>y1 = clamp(A_sub · y_sub + B_sub, 0, 1)"]
    end

    subgraph S5["Step 5：Saturation 飽和度 ＋ Contrast 對比度 (0 params, 逐像素精確)"]
        direction TB
        SC["將 y1 視為 (3, 4, 128, 128)，逐像素算 Rec.601 亮度：<br/>Y = 0.114·B + 0.587·G + 0.299·R<br/>單次線性摺疊同時完成 Sat + Contrast：<br/>y_enh = clamp((c·s)·y1 + c(1-s)·Y + 0.5(1-c), 0, 1)"]
    end

    PS["最後輸出：PixelShuffle (r=2) — 全圖唯一 256² 算子<br/>Final Output: 256×256×3 (192 KB)"]

    YSUB --> M128
    YSUB -->|"唯一跨段殘差 (192 KB)"| MUL
    M128 --> DC
    M128 --> LOC
    M128 --> M1
    M1 --> GAM
    M1 --> LH
    FUSE -->|"a1, b1"| MUL
    GAM -->|"g_gamma"| MUL
    LH -->|"g_loc"| MUL
    MUL --> SC
    SC --> PS
```

---

## 三、五大後處理功能速查表（各自在哪裡、做什麼、怎麼歸零直通）

呼叫介面：`forward_subpixel(y_sub, defog=0.0, gamma=1.0, sat=1.0, contrast=1.0, local=0.0)`

| 後處理功能 | 位於架構哪一塊 | 參數量 | 旋鈕直通值 | 建議範圍 | 核心運算與輸入 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Defoggy（去霧）** | **Step 1** (`local_in ~ head_defog`) | `2,756` | `defog = 0.0` | `[0.0, 1.0]` | 輸入 `m_128 + DarkChannel`，預測 ASM 物理係數 `a1 (1ch)`、`b1 (3ch)`：$a_1 = 1 + \text{defog}\cdot\Delta a,\; b_1 = \text{defog}\cdot\Delta b_{\text{BGR}}$ |
| **2. Gamma Correction** | **Step 2**（純數學公式） | **`0`** | `gamma = 1.0` | `[0.7, 1.3]` | 輸入去霧後 `m1`，跑 2 次 Zero-DCE 曲線換算等效增益 $g_\gamma = m_g / m_1$ |
| **3. Local Enhance（局部增亮）** | **Step 3** (`local_s + local_g`) | **`117`** | `local = 0.0` | `[0.0, 1.0]` | 輸入去霧後 `m1`（直接看真實亮度），用 `PostNet v4` 預測雙向增益 $g_{\text{loc}} \in [0.75, 2.20]$ |
| **4. Saturation（飽和度）** | **Step 5**（Rec.601 摺疊） | **`0`** | `sat = 1.0` | `[0.0, 2.0]` | 在 `128×128×12` 重塑 `(B,3,4,H,W)` 算**逐像素**亮度 $Y = 0.114B+0.587G+0.299R$，零邊界溢色 |
| **5. Contrast（對比度）** | **Step 5**（與 Sat 同層摺疊） | **`0`** | `contrast = 1.0` | `[0.7, 1.4]` | 與 `sat` 摺疊成單次線性式：$y_{\text{enh}} = \text{clamp}((c\cdot s)y_1 + c(1-s)Y + 0.5(1-c), 0, 1)$ |

- **位元級 Identity 驗證**：當 `(defog=0, gamma=1, sat=1, contrast=1, local=0)` 時，直接回傳 `y_sub`，實測 **`max_diff = 0.00000000`**。
- **乘法複合原理（Step 4）**：去霧 $f_1(y) = a_1 y + b_1$ 串接色調縮放 $f_2(z) = (g_{\text{loc}} g_\gamma)\cdot z$ 的嚴格數學複合為 $f_2(f_1(y)) = (g_{\text{total}} a_1)\,y + (g_{\text{total}} b_1)$，合併為單次 `Mul + Add` 並徹底杜絕舊版加法造成的暗部泛綠。
- **場景預設值建議**：
  - **日間／一般清晰畫面**：`(defog=0.0, gamma=1.00, sat=1.12, contrast=1.02, local=0.00)`（亮景勿同時開 `gamma<1` 與 `local>0`）。
  - **夜戰／暗場遊戲**（Sniper Elite 5 / Tarkov）：`(defog=0.5~0.7, gamma=0.88, sat=1.18, contrast=1.05, local=0.5)`。

### `PixelShuffle` 搬到最後面：訓練方式與算子原理

1. **Stage 1 SR 與 Stage 2 訓練完全獨立、不需改動（既有權重免重訓）**：
   - **訓練 Stage 1 SR（`EdgeSRNet`）**：照常保留結尾的 `self.pixel_shuffle(near + deep)` 輸出 `256×256×3` 與 HR Ground Truth 算 Loss，已訓好＆量化的 `L8 W4A8` checkpoint 完全不用重訓。
   - **訓練 Stage 2（`UniColor`）**：獨立輸入 `256×256×3`，開頭先以 `pixel_unshuffle(2)` 折成 `128×128×12` 進入 `forward_subpixel()`，結尾再以 `pixel_shuffle(2)` 轉回 `256×256×3` 算 Loss。
   - **合併部署／匯出 ONNX 時對消**：Stage 1 結尾的 `PixelShuffle(2)` 與 Stage 2 開頭的 `PixelUnshuffle(2)` 互為反運算（`PixelUnshuffle(PixelShuffle(y_sub)) === y_sub`），部署時直接對消移除，**位元級 0 誤差**，只保留最尾端那唯一一次 `PixelShuffle(2)`。
2. **`PixelShuffle` 是什麼 Component？**
   - 它**沒有權重、也沒有任何加減乘除（`0 Params`、`0 MACs`）**，在 ONNX 中對應標準算子 **`DepthToSpace`（`blocksize = 2`）**，純粹是**資料排布重組（Reshape + Transpose）**。
   - 在 `y_sub (128×128×12)` 中，每個 `(y, x)` 的 `12` 個通道即為目標 `256×256` 中對應的 `2×2` 子像素 × 3 色（PyTorch 預設 `CRD` 順序：`0..3 = B`, `4..7 = G`, `8..11 = R`）；`PixelShuffle(2)` 透過硬體 DMA／Data-Mover 直接把深度維度攤平排回空間的 `2×2` 格子（`128×128×12 → 256×256×3`），不消耗 MAC 陣列算力。

---

## 四、Option B（預設版）逐層 Dimension、參數量與 BFS Live TCM 精算表

輸入為 Stage 1 SR 匯合輸出的 `y_sub (128×128×12, INT8 = 192 KB)`：

| 所屬步驟 | 層名稱 / 算子規格 | Output Dim (`H×W×C`) | 參數量 | 該層 Buffer | **BFS 同時存活總 TCM** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Input** | Stage 1 SR 輸出 `y_sub` | `128×128×12` | `0` | `192 KB` | `192 KB` |
| **Step 0** | `m_128` + `DarkChannel (min_c + MinPool 5×5)` | `128×128×4` | `0` | `64 KB` | `256 KB` |
| **Step 1 (Defog)** | `local_in`: `Conv 3×3 (4→8) + ReLU` | `128×128×8` | `296` | `128 KB` | `384 KB` *(含 `m_128`)* |
| **Step 1 (Defog)** | `AvgPool(4)` → `ctx1: Conv 3×3 (8→12) + ReLU` | `32×32×12` | `876` | `12 KB` | `380 KB` |
| **Step 1 (Defog)** | `ctx2: Conv 3×3 (12→12)` → `ctx_proj 1×1 (12→8)` | `32×32×8` | `1,412` | `8 KB` | `376 KB` |
| **Step 1 (Defog)** | `Bilinear 4×` (`f_ctx_up`) | `128×128×8` | `0` | `128 KB` | **`448 KB`（全圖峰值！）** |
| **Step 1 (Defog)** | `fuse 1×1 (16→8)` → `head_defog 1×1 (8→4)` + `AvgPool 5×5` | `128×128×4` | `172` | `64 KB` | `384 KB` |
| **Step 1→2** | `m1 = clamp(a1·m_128 + b1)` *(釋放 `f_loc/f_ctx_up/f`)* | `128×128×3` | `0` | `48 KB` | `304 KB` |
| **Step 2 (Gamma)** | Zero-DCE 2-iter → `g_gamma` | `128×128×3` | `0` | `48 KB` | `352 KB` |
| **Step 3 (Local)** | `local_s: Conv 3×3 (3→4)+ReLU` → `local_g 1×1 (4→1)` + `AvgPool 5×5` | `128×128×1` | `117` | `64→16 KB` | `416→368 KB` |
| **Step 4+5+Out** | Subpixel 乘法複合 → Rec.601 Sat/Contrast → `PixelShuffle(2)` | **`256×256×3`** | `0` | `192 KB` | `384 KB` |
| **總計** | **100% Tile 獨立，零 `g_ctx`，零 `256²` 算子** | **`256×256×3`** | **`2,873`**<br>*(INT4 `1.40 KB`)* | — | **Peak = `448 KB << 768 KB`** |

> **為什麼 Step 3（Local Enhance）要串列接在 `m1` 上，而不是接在 Step 1 的 `f` 上？**
> 1. **根除夜戰地板過曝**：`f` 是為了去霧學出的特徵；當沒有 `g_ctx` 時，直接用 `f` 預測局部增益會誤判夜戰中亮地板（如 Sniper Elite 5 地板過曝反藍）。改接 `m1` 並直接載入經驗證的 `PostNet v4`（117p，於真實暗場資料訓練），中亮區完全不誤爆、暗牆層次與舊版完全一致。
> 2. **Peak SRAM 更低**：執行 Step 3 時 Step 1 的 `f_loc/f_ctx_up/f` 均已釋放，Live TCM 僅 `368~416 KB < 448 KB`。

---

## 五、高畫質保留版（Option A：`UniColor-MS v2 + Shared g_ctx`，`8,309` params）與雙路線復現

若未來硬體願意在多 Tile 之間傳遞 **`24 Bytes` 的共用向量 `g_ctx`**，即可啟用 **Option A**，把剪影白光暈壓到接近零（黃昏獵豹 `19.5 → 36.7 dB`）且無霧晴天保底從 `35.9 dB` 飆升至 **`60.7 dB`**。

### Option A 相對於 Option B 僅改動 3 處（BFS Peak 一樣維持 `448 KB`）
1. **`32×32` 通道擴寬為 `24ch`**（`ctx1: 8→24`, `ctx2: 24→24`, `ctx_proj: 24→8`，僅多佔 `12 KB` 於 `32²` 層，不影響 `128²` 的 `448 KB` 峰值）。
2. **`32×32` 內加入 `GlobalAvgPool + ctx_glob 1×1 (24→24)`（`600` params，輸出 `1×1×24 = 24 Bytes`）**：以殘差 `c1 + g_ctx` 注入 `ctx2`，提供全圖大氣光 $A$ 判斷力。
3. **`head_defog` 改用較緊緻的 `AvgPool 3×3`**，並採兩階段解耦訓練（Stage 1 6K iter 單訓去霧，Stage 2 2K iter 凍結主幹單訓 `local_mid + head_local`）。

### Option A 多 Tile 部署必備規範（為何一定要共用 `g_ctx`）
> [!IMPORTANT]
> **有 `GlobalAvgPool` 的模型（Option A）絕不可讓各 Tile 各自獨立算 `g_ctx`**——否則天空 Tile 與地面 Tile 算出的 `g_ctx` 會在 Tile 邊界階梯式跳變，導致嚴重十字格狀方塊（4-Tile `seam_mae` 由 `3.23` 暴衝 3.4× 至 **`10.90`**）！
> - **局部多 Tile ROI（例如狙擊鏡 `2×2 = 4 tiles`）**：不需縮放整張 1080p（避免黑色狙擊鏡外框拉偏亮度），直接使用 **1-Frame Pipelining**——跑第 $t$ 幀 4 個 Tile 時把各 Tile 的 `mean(c1)` 累加除以 4 再過 `ctx_glob`（576 MACs），直接給第 $t+1$ 幀的 4 個 Tile 共用；首幀則對 `256×256` ROI 做 `2×2` 縮圖算一次。
> - **全畫面多 Tile（1080p）**：每幀開頭用整張 LR 縮成單張 `128×128` 算一次 `g_ctx`（`~0.01 ms`）或同樣採用 **1-Frame Pipelining**，所有 Tile 共用。
> - **單一 Tile ROI（`128×128` LR）**：無拼貼接縫，直接原地跑即可。

### 完整復現指令（Option B 與 Option A 皆已保留）

```bash
# 1. 復現 Option B（預設免 g_ctx 版：NoGlobal-Lite 2.8K + NoGlobal-24ch 7.7K）
PYTHONPATH=src python src/train_unicolor_noglobal_lite.py
PYTHONPATH=src python src/eval_noglobal_final.py

# 2. 復現 Option A（高畫質保留版：Shared g_ctx 8.3K）與 4-Tile / 12-Tile 消融對照
python src/train_unicolor_ms_v2.py
PYTHONPATH=src python src/eval_gctx_ablation.py
```

---

## 六、4-Tile 實測總表與視覺驗證索引

### 1. 4-Tile (`2×2` ROI, `overlap=8` LR) 全面對比（100 張 `Defog_Synth/val` + CPU-1T 延遲）

| 模型版本 | 參數量 (INT4) | BFS Peak TCM | 需跨 Tile `g_ctx`？ | `DAY_FOG` | `NIGHT_MIST` | `BATTLE_SMOKE` | `CLEAR` 保底 | 4-Tile `seam_mae` | CPU-1T 延遲 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 舊版 3 套並聯 *(Old v5-MS + GlobalTone + v4)* | `3,532` (`1.72 KB`) | `~920 KB` ❌ | ❌ 不需要 | `18.70 dB` | `22.37 dB` | `20.37 dB` | `30.68 dB` | `3.82` | `7.20 ms` |
| **Option B 預設：`NoGlobal-Lite (2.8K)` ✅** | **`2,873` (`1.40 KB`)** | **`448 KB` ✅** | ❌ **不需要** | **`18.73 dB`** | `22.39 dB` | `20.28 dB` | `35.88 dB` | `3.93` | `4.78 ms` (`-33.6%`) |
| Option B 加寬：`NoGlobal-24ch (7.7K)` | `7,745` (`3.78 KB`) | `448 KB` ✅ | ❌ 不需要 | `18.59 dB` | `22.58 dB` | `20.57 dB` | `33.58 dB` | `4.26` | `4.34 ms` (`-39.7%`) |
| Option A 錯誤示範：`v2 Per-Tile NO-Share` | `8,309` (`4.06 KB`) | `448 KB` ✅ | ❌*(未共用)* | `18.15 dB` | `23.59 dB` | `21.31 dB` | `48.28 dB` | **`10.90` ❌** | `4.25 ms` |
| **Option A 保留：`v2 Shared g_ctx (8.3K)` 🏆** | `8,309` (`4.06 KB`) | **`448 KB` ✅** | ✅ `24 Bytes` | `17.16 dB` | **`24.00 dB`** | **`21.64 dB`** | **`60.67 dB`** | **`3.23` ✅** | **`4.25 ms` (`-41.0%`)** |

### 2. 視覺驗證連結
- **Option B（`NoGlobal-Lite 2.8K`）vs 舊版 `Old v5-MS+PostNet` vs Option A（4-Tile 實測）**：
  - Sniper Elite 5 實機 5 旋鈕全開（地板零過曝）：[`final_4tile_sniper_fixed_5knob.png`](comparisons/old_vs_noglobal/final_4tile_sniper_fixed_5knob.png)
  - Tarkov 夜戰 5 旋鈕全開（暗牆細節完整）：[`final_4tile_tarkov_fixed_5knob.png`](comparisons/old_vs_noglobal/final_4tile_tarkov_fixed_5knob.png)
  - 濃霧企鵝：[`final_4tile_0000_day_fog.png`](comparisons/old_vs_noglobal/final_4tile_0000_day_fog.png) ｜ 黃昏獵豹：[`final_4tile_0062_night_mist.png`](comparisons/old_vs_noglobal/final_4tile_0062_night_mist.png)
- **Option A `g_ctx` 消融（Shared vs Per-Tile NO-Share vs No-Global）**：
  - 黃昏獵豹 4-Tile：[`4tile_ablation_0062_night_mist.png`](comparisons/gctx_ablation/4tile_ablation_0062_night_mist.png) ｜ 海灘棕櫚樹：[`4tile_ablation_0005_day_fog.png`](comparisons/gctx_ablation/4tile_ablation_0005_day_fog.png) ｜ DIV2K 12-Tile：[`multitile_div2k_0801_defog1.png`](comparisons/gctx_ablation/multitile_div2k_0801_defog1.png)
- **5×5 單旋鈕控制變因表（白晝濃霧 / 塔科夫夜戰）**：
  - [`unicolor_ms_v2_5knob_grid_day_fog.png`](comparisons/unicolor_head/unicolor_ms_v2_5knob_grid_day_fog.png) ｜ [`unicolor_ms_v2_5knob_grid_tarkov.png`](comparisons/unicolor_head/unicolor_ms_v2_5knob_grid_tarkov.png)
- **端到端 DIV2K（`L8 SR W4A8 + Stage 2`，無縫驗證）**：
  - [`e2e_div2k_0801.png`](comparisons/e2e_div2k/e2e_div2k_0801.png) ｜ [`e2e_div2k_0808.png`](comparisons/e2e_div2k/e2e_div2k_0808.png) ｜ [`e2e_div2k_0812.png`](comparisons/e2e_div2k/e2e_div2k_0812.png) ｜ [`e2e_div2k_0816.png`](comparisons/e2e_div2k/e2e_div2k_0816.png)

---

## 七、Edge-Based SOTA 去霧演算法對決（Whole-Image vs Tile-Based）

為客觀定位本專案 **Option B（`2.8K`）** 與 **Option A（`8.3K`）** 在業界 Edge-Based 去霧 SOTA 中的位置，我們下載並於相同 `Defog_Synth` 訓練集與 Loss 上公平訓練 4 套經典／最新 Edge SOTA 官方模型（`AOD-Net`、`gUNet-T`、`DehazeFormer-T`、`MixDehazeNet-T`，見 [`src/sota_defog/`](src/sota_defog/) 與 [`src/train_sota_defog_baselines.py`](src/train_sota_defog_baselines.py)），並將**全部 7 種方法同時跑在 Whole-Image (`512×512`) 與 Tile-Based (`2×2` Tiles, `overlap=8` LR)** 雙模式下（評測腳本：[`src/eval_sota_defog_benchmark.py`](src/eval_sota_defog_benchmark.py)）。

### 1. 硬體開銷與 100 張 `Defog_Synth/val` 全圖 vs Tile-Based 總對決

| 演算法 | 參數量 | MACs (`256²` Tile) | 單層最低 INT8 I/O SRAM | CPU-1T 延遲 (`256²`) | **Whole-Image PSNR / SSIM** | **Tile-Based (`2×2`) PSNR / SSIM** | Tile 退化 (`ΔPSNR`) | **Tile 接縫誤差 (`seam_mae`/255) ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DCP** *(CVPR 09, 物理法)* | `0` | — | `~768 KB` | `315.35 ms` | `21.01` / `0.8898` | `20.63` / `0.8866` | `-0.38` | `7.58` ❌ |
| **AOD-Net** *(ICCV 17, 輕量 CNN)* | `1,761` | `114.4 M` | `960 KB` ❌ | `13.88 ms` | `18.90` / `0.8133` | `18.90` / `0.8133` | `0.00` | `3.64` *(但畫質極差)* |
| **gUNet-T** *(IDKiro, Edge CNN)* | `844,899` *(294×)* | `2,758 M` *(286×)* | `3,072 KB` ❌ | `177.43 ms` *(50×)* | `24.75` / `0.9146` | `24.03` / `0.9134` | `-0.72` | **`10.18` ❌** *(day_fog `15.11`)* |
| **DehazeFormer-T** *(TIP 23, Swin)* | `687,404` *(239×)* | `6,201 M` *(643×)* | `4,608 KB` ❌ | `442.31 ms` *(124×)* | **`27.36`** / **`0.9292`** | `26.20` / `0.9243` | **`-1.16`** | **`8.46` ❌** *(day_fog `11.98`)* |
| **MixDehazeNet-T** *(IJCNN 24)* | `1,622,950` *(565×)* | `14,564 M` *(1509×)* | `10,752 KB` ❌ | `604.50 ms` *(170×)* | `25.44` / `0.9230` | `24.54` / `0.9199` | `-0.90` | **`9.81` ❌** *(day_fog `14.53`)* |
| **Ours Option B (`NoGlobal-Lite`)** ✅ | **`2,873`** | **`9.65 M` (1×)** | **`384 KB` ✅** *(Peak `448 KB`)* | **`3.56 ms` (1×)** | `22.64` / `0.8745` | `22.63` / `0.8742` | **`-0.01` ✅** | **`3.93` ✅** |
| **Ours Option A (`Shared g_ctx`)** 🏆 | **`8,309`** | **`14.62 M` (1.5×)** | **`384 KB` ✅** *(Peak `448 KB`)* | **`3.25 ms`** | `26.56` / `0.8777` | **`26.41`** / `0.8760` | **`-0.15` ✅** | **`3.23` ✅（全場最低！）** |

> **四項關鍵工程結論**：
> 1. **現代 Edge SOTA（`gUNet-T` / `DehazeFormer-T` / `MixDehazeNet-T`）全部無法直接部署於 Tile-Based Edge NPU**：
>    - 記憶體上，光是單層 INT8 I/O 就高達 **`3.0 ~ 10.8 MB`**（超越 768 KB 上限 **4× ~ 14×**），MACs 更達我方的 **286× ~ 1,509×**、CPU-1T 延遲慢 **50× ~ 170×**。
>    - 演算法上，三者內部大量依賴 `AdaptiveAvgPool2d(1)`（`SKFusion` / `CA`）與全圖 `RLN`，**一進 Tile-Based 模式就全數崩潰成嚴重馬賽克方塊**（`Defog_Synth` `seam_mae = 8.46~10.18`，真實道路霧 `Foggy Driving` 更飆破 **`17.25~22.23`**；黃昏獵豹 `gUNet-T` 從 `37.9 dB` 暴跌至 `24.0 dB`！）。
> 2. **在真實 Tile-Based 條件下，我方 Option A（`8.3K`）總平均 PSNR（`26.41 dB`）直接反超所有 SOTA（勝 `DehazeFormer-T 26.20`、`MixDehazeNet-T 24.54`、`gUNet-T 24.03`）**，同時接縫誤差 `3.23` 全場最低、MACs 僅 `DehazeFormer-T` 的 **`1/424`**！
> 3. **在同級超輕量純局部組對決（`< 10K` params、免 `g_ctx`）**：我方 **Option B（`2,873` params）** 以僅 **`1/12` 的 MACs（`9.65M vs 114.4M`）**與 **`3.9×` 更快速度（`3.56 vs 13.88 ms`）**，大勝經典 `AOD-Net`（`22.63 vs 18.90 dB`，**`+3.73 dB`**），且在 Tile 模式下幾乎零退化（`-0.01 dB`）。
> 4. **跨領域真實行車濃霧驗證（ETH Zurich `Foggy Driving` + 1080p 實拍行車影片）**：詳見 [`postnet_defoggy_survey.md` 第六節](postnet_defoggy_survey.md#六真實行車紀錄器道路去霧資料集-survey-與跨領域實測)——我方在真實道路霧上零方塊接縫，Option B 霧殘留去除最徹底（`0.430 → 0.207`），Option A 1-Frame Pipelining 時間閃爍僅 `1.823`（貼近原片 `1.773`）。*(註：Option B 的真實行車偏紫／偏暖診斷與剪影 28px Halo / Ringing 根因剖析及 `Option B v2` 消融實驗，皆已完整記錄於該節第 4、5 點，證實 `Option A` 的 24-Byte 共用 `g_ctx` 是同時根除光暈與色偏的最優解。)*

### 2. Whole-Image（上排）vs Tile-Based（下排）SOTA 視覺對照圖
- 黃昏獵豹（`gUNet-T`/`DehazeFormer-T`/`MixDehazeNet-T` Tile 全部爆格，Option A `36.7 dB` 零接縫零光暈）：[`sota_2row_0062_night_mist.png`](comparisons/sota_defog_benchmark/sota_2row_0062_night_mist.png)
- 極濃白霧人像：[`sota_2row_0012_day_fog.png`](comparisons/sota_defog_benchmark/sota_2row_0012_day_fog.png) ｜ 企鵝濃霧：[`sota_2row_0000_day_fog.png`](comparisons/sota_defog_benchmark/sota_2row_0000_day_fog.png)
- 戰場煙霧：[`sota_2row_0080_battle_smoke.png`](comparisons/sota_defog_benchmark/sota_2row_0080_battle_smoke.png) ｜ 無霧金剛鸚鵡：[`sota_2row_0085_clear.png`](comparisons/sota_defog_benchmark/sota_2row_0085_clear.png)
- 真實遊戲 4-Tile ROI（Sniper Elite 5 / Tarkov）：[`sota_2row_sniper_roi.png`](comparisons/sota_defog_benchmark/sota_2row_sniper_roi.png) ｜ [`sota_2row_tarkov_roi.png`](comparisons/sota_defog_benchmark/sota_2row_tarkov_roi.png)
- 完整量化 JSON：[`metrics_sota_defog_benchmark.json`](comparisons/sota_defog_benchmark/metrics_sota_defog_benchmark.json)
