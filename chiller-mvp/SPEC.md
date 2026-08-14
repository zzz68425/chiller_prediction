# 冰水主機資料分析系統 — 現行規格

> 本檔是專案唯一有效規格。舊的前處理、P3 清洗與原始 P4 文件只保留歷史參考價值，
> 不得再作為程式行為的依據。

## 1. 最終目的

專案以真實 BMS 匯出資料建立一條可重複執行、可稽核的流程：

```text
讀取真實資料 → 時間對齊與必要清洗 → value 相關性分析 → Streamlit 動態呈現
```

本專案不交付預測模型、異常偵測或最佳化。原因是目前缺少 HPC 排程、冷卻水塔頻率、
濕球溫度等重要控制變數，將現有資料包裝成預測結果會誇大資料可支持的結論。

多元線性回歸定位為**解釋型統計**，用來動態探索一個目標量測與多個候選變數的條件關係；
它不是預測模型，也不能直接宣稱因果。模型必須揭露資料母體、控制變數、共線性、時間相依
與跨機台／月份穩定性，不得用單一係數取代物理解讀。

## 2. 現行流程

| 階段 | 入口 | 輸入 | 輸出 |
|---|---|---|---|
| P1 點位盤點 | `scripts.p1_discover_load` | `raw/**/*.csv` | 點位、檔案與資料品質 log |
| P2 時間對齊 | `scripts.p2_align` | `raw/**/*.csv` | `data/raw_1min.parquet`、`artifacts/alignment_report.json` |
| 分析資料準備 | `scripts.prepare_analysis` | `data/raw_1min.parquet` | `data/analysis_1min.parquet`、`artifacts/analysis_quality.json` |
| P4 相關性分析 | `scripts.p4_correlation` | `data/analysis_1min.parquet` | CSV、PNG、`outputs/CORRELATION_REPORT.md`、`outputs/TARGET_DRIVER_REPORT.md` |
| 動態呈現 | `dashboard/app.py` | `data/analysis_1min.parquet` | Streamlit 互動介面 |

```mermaid
flowchart LR
    CSV["raw/**/*.csv<br/>真實 BMS 匯出"]
    P1["P1 點位盤點<br/>discover + load validation"]
    P2["P2 時間對齊<br/>nearest to inferred grid"]
    RAW["data/raw_1min.parquet<br/>21 欄寬表"]
    ALIGN["artifacts/alignment_report.json"]
    PREP["分析資料準備<br/>finite elec_kw > 0<br/>不內插、不套物理門檻"]
    ANALYSIS["data/analysis_1min.parquet<br/>machine + 10 variables"]
    QUALITY["artifacts/analysis_quality.json"]
    P4["P4 批次分析<br/>correlation / lag / MI / VIF<br/>verdict / target model + HAC"]
    TABLES["outputs/tables + figures<br/>correlation + target reports"]
    UI["Streamlit Dashboard<br/>單變數 OLS / 相關矩陣"]

    CSV --> P1
    CSV --> P2
    P2 --> RAW
    P2 --> ALIGN
    RAW --> PREP
    PREP --> ANALYSIS
    PREP --> QUALITY
    ANALYSIS --> P4
    P4 --> TABLES
    ANALYSIS --> UI
    QUALITY -. 品質說明 .-> UI
    TABLES -. 預先計算 verdict .-> UI
```

P3 值層清洗已取消。現行流程不產生或讀取舊 P3 的 clean、flags、steady、transient、
analysis-ready 或 imputation 產物。

## 3. 資料契約

### 3.1 原始 CSV

- 一個點位可由多個 CSV part 組成。
- 欄位為 `DateTime`、`Value`、`TagName`。
- 點位與機台名稱由 TagName／目錄結構推導，不在程式中列舉機台。
- 重複時間戳依設定保留最後一筆；無法解析的時間或數值必須記錄。
- 原始 CSV 永不覆寫。

### 3.2 `raw_1min.parquet`

- `DatetimeIndex` 名稱為 `timestamp`，單調遞增且唯一。
- 欄名維持 `<machine>.<role>`；全場點位維持原角色名稱。
- 只做最近鄰時間網格對齊，不內插、不改寫量測值。
- 取樣間隔由時間差眾數推導；檔名中的 `1min` 由實際結果產生。

### 3.3 `analysis_1min.parquet`

- 一列代表某一分鐘正在運轉的單一機台。
- 欄位為 `machine` 加 10 個原始量測：
  `elec_kw, thermal_kw, flow, chst, chrt, cwst, cwrt, h_p, l_p, oa_t`。
- 機台由 `raw_1min.parquet` 欄名推導。
- 運轉唯一判定為 `elec_kw > 0`；`elec_kw == 0` 為停機並整台排除。
- NaN、正負無限與明顯型別溢位哨兵不能參與統計，轉成缺值後採 pairwise dropna。
- 不做內插，不使用 COP、溫度、壓力、流量或穩態門檻篩除資料。
- 同一分鐘若多台機器同時運轉，必須中止，不能任意選一台。
- 跨欄位物理一致性只統計與記錄，不修改值、不篩除列。
- Tagname v3 threshold 只可作 OLS 圖表虛線，不得改變清洗、降頻、模型樣本或係數。
- 固定圖示值為 `thermal_kw=703`、`elec_kw=118`、`cwrt=32`、`cwst=37`、`h_p=9.8`、
  `l_p=2.7`；沒有設定的變數不自行補 0。
- H_P 原文 `7.8–9.8`、L_P 原文 `1.7–2.7` 代表浮動上限，現階段依使用者指定分別固定
  9.8 與 2.7，只取上限畫線，不當成上下區間。
- H_P／L_P 單位欄仍為 `kg/m³`，threshold 文字為 `kg/cm²`；保留來源單位，不自行換算，
  數值線只依使用者指定位置繪製。

## 4. 時間處理

BMS 寫入時間會逐步漂移，禁止直接用 `resample(...).first()` 對齊原始點位。
正確方法是：

1. 每個點位由相鄰時間差眾數推導取樣間隔。
2. 所有點位建立共同等間隔網格。
3. 使用 nearest reindex，容差為一個完整取樣間隔。
4. 所有欄位同時缺值的連續列記為通訊中斷，但不補值。

## 5. 降頻與分析母體

- 分析頻率：`1min, 5min, 15min, 30min, 1h, 6h`。
- 主頻率：15 分鐘。
- 降頻單位必須是 `(時間桶, machine)`；不可混合機台切換前後的值。
- 每桶保留 `n_samples` 與 `completeness`。
- `completeness < 0.5` 的桶不參與該頻率統計。這是時間代表性條件，不是量測值門檻。
- 所有方法都必須揭露實際有效樣本數。

## 6. 分析方法

10 個變數共有 45 個無序配對。COP 不進主要矩陣，因為它是功率與冷凍能力的代數衍生量，
且現有 BMS COP 點位包含明顯品質問題。

### 6.1 基礎相關

- Pearson 與 Spearman 矩陣。
- pairwise dropna，不補值。
- 同時輸出每一配對的有效樣本數。
- 以 Spearman 作主要方向描述；Pearson 與 Spearman 差異過大時要標示。

### 6.2 落後相關

- 使用一分鐘資料掃描 0–60 分鐘。
- 配對只能在同一機台、時間連續的區段內形成。
- 同時計算 pooled-centered、pooled-raw 與各機台母體。
- 主要母體預設為運轉資料最多的機台，由資料推導。
- `lag_optimal.csv`、`lag_curves.csv` 與 lag 圖必須使用同一個主要母體。
- 兩方向強度差距過小時標示為方向不可辨識，不宣稱誰領先。

### 6.3 偏相關與分箱驗證

- 預設控制 `cwrt` 與 `machine` dummy。
- 配對本身包含共變量時，自動移除同名控制欄並記錄實際控制欄。
- 另以 `cwrt × machine` 分箱相關交叉驗證。
- 變數與控制欄近乎共線時必須標記；此時偏相關不可解讀為沒有關係。

### 6.4 非線性與共線性

- Mutual Information 用來補捉非單調／非線性依賴，僅作相對排序。
- VIF 與條件數只作診斷，不用單一 VIF 門檻自動刪除變數。
- VIF 過高、矩陣近奇異或係數不穩定，都必須在報告中說明。

### 6.5 分層與不確定性

- 分機台。
- 分月份且與機台交叉，避免季節與機台混為同一效果。
- 依 `cwrt` 區間且與機台交叉。
- 以 lag-1 自相關估計有效樣本數。
- 以 stationary block bootstrap 計算 Pearson／Spearman 95% 信賴區間；區塊不得跨機台。

### 6.6 Verdict

Verdict 是分析結果的最後彙整，不是清洗步驟。每一配對依序判定：

1. `lag_hidden`
2. `negligible`
3. `sign_unstable`
4. `indirect`
5. `nonlinear`
6. `scale_dependent`
7. `robust`
8. `inconclusive`

另保留 `n_eff_low`、`direction_identifiable`、`collinear_with_covar`、
`ci_crosses_zero` 等並列旗標。只有 `robust` 可直接描述為穩健正／反相關；其他類別必須
附帶限制，所有結果都不得直接寫成因果。

### 6.7 單變數 OLS 回歸

Dashboard 可把目前選定的 Y 對 X 擬合成 OLS 直線，但不得混入清洗或改寫正式 verdict：

- 現行介面只啟用 OLS；Huber 與 LOWESS 後端保留但不顯示、不執行。
- 預設按 machine 分別擬合；pooled 僅供探索，必須提示可能混入機台、季節與負載差異。
- 模型使用目前日期、機台與頻率下的全部有效 X/Y 配對；10,000 點上限只適用於畫圖。
- OLS 必須回報 `Y = a × X + b`、截距與斜率，並把程式欄名換成實際中文量測名稱與單位。
- OLS 回報 n、樣本內 R²、MAE、RMSE、殘差平均、標準差與連續區段 lag-1。
- 顯示 fitted-vs-residual 與 residual-vs-time，協助辨識非線性、異方差與時間相依。
- 不顯示傳統 p-value 或 naive 信賴帶；結果是樣本內線性描述，不是未來預測、控制效果
  或因果估計。

## 7. Dashboard

Streamlit 必須直接呼叫 `src/analysis/` 的函式，不另寫一套統計邏輯。現行介面只提供：

- 日期區間、機台、頻率、X／Y 變數選擇。
- 單變數 OLS 的散點、直線、實際中文算式、模型摘要與殘差診斷。
- Pearson／Spearman 相關矩陣，以及目前 X/Y 的有效樣本數與相關係數。
- 圖表可抽樣，但必須另提供未抽樣的完整降頻配對表；大量資料以分頁呈現，並揭露
  timestamp 為時間桶起點、桶內樣本數與完整率。
- 有 threshold 的 X 畫垂直紅色虛線，Y 畫水平紅色虛線並附名稱、數值與單位；虛線即使
  位於觀察資料範圍外也要納入圖軸，但 OLS 線段仍只畫在實際 X 最小值至最大值。
- Threshold 不改變散點、OLS 係數、相關矩陣或完整資料表，也不把任何點標成無效。
- Huber、LOWESS、Lag、Partial、分箱、MI、Verdict、資料品質與多元目標分析先隱藏；
  批次 P4、分析模組及既有輸出保留。
- 清楚提示資料範圍、唯一運轉規則 `elec_kw > 0` 與「相關不等於因果」。
- 大型計算使用快取；篩選條件改變時重新計算。

## 8. 動態目標多元分析契約

目標驅動分析實作於獨立的 `src/analysis/target.py`，不得混入資料清洗或正式 verdict。

- 使用者必須明確指定一個目標 Y、至少一個候選 X；控制變數、分組方式與 HAC 時數可調整。
- 預設目標為 `thermal_kw`，預設候選為 `oa_t, cwrt`，預設分機台建模。
- 同一模型的所有統計使用 Y、全部候選 X、實際控制欄的共同完整列，不為各係數另選樣本。
- 分機台模式在各 machine 內擬合；合併模式應控制 machine dummy，未控制時必須警告。
- 同時回報原始係數、標準化係數、HAC 標準誤與 95% 信賴區間；HAC 時數依分析頻率
  換算成 lag 數，且不得超過有效樣本數。
- Spearman、Mutual Information 與每個 X 的 partial correlation 使用相同模型母體；partial
  必須控制其他已選 X 與控制變數。
- 回報 R²、調整後 R²、MAE、RMSE、殘差 lag-1、VIF、條件數與矩陣秩，但不以單一診斷值
  自動刪除變數。
- 係數穩定性至少比較 machine 與 machine × month；方向不一致、信賴區間跨 0 或高共線性
  都必須明示。
- 若 `flow, chst, chrt` 被選入模型，畫面必須提醒 `thermal_kw` 的來源公式未知，不能預設它
  與這些欄位之間是獨立量測關係。
- Tagname threshold 只供 OLS 圖表虛線，任何模型都不得拿它們篩資料或估計係數。
- 批次 P4 仍輸出預設模型的係數、診斷、穩定性 CSV 及 `TARGET_DRIVER_REPORT.md`；
  Dashboard 目前不建立多元模型分頁，也不觸發互動式多元計算。
- 所有結果只描述本批樣本內條件關係，不宣稱預測表現、控制效果或因果。

## 9. 可稽核性與測試

- 每個執行入口將 stdout 寫入固定名稱的 UTF-8 log。
- `artifacts/*.json` 保存資料契約、筆數與品質統計。
- `outputs/IMPLEMENTATION_LOG.md` 記錄每次重整的做法、理由、偏離與驗證結果。
- 程式不得寫死機台名稱、日期或本批筆數。
- 測試至少涵蓋點位發現、時間對齊、停機排除、多機同跑中止、分桶不混機、lag 不跨段、
  相關矩陣、偏相關、MI、VIF、bootstrap、verdict schema、動態目標模型的共同完整列、HAC、
  動態控制欄、共線性保留、參考值不篩資料與 Dashboard import／執行。

## 10. 驗收條件

1. 從真實 CSV 可重建 `raw_1min.parquet` 與 `analysis_1min.parquet`。
2. `analysis_1min.parquet` 不含停機列，且沒有內插值。
3. P4 不讀取任何已取消 P3 產物，也不需要掃描 `raw/` 才能得知機台。
4. 所有 CSV／圖表使用一致的分析母體與頻率標記。
5. P4 產生 45 列 verdict、信賴區間、相關性主報告、預設目標模型報告及完整執行 log。
6. Streamlit 可啟動且只有 OLS 與相關矩陣兩個分頁；OLS 顯示實際中文 `Y = a × X + b`。
7. 測試全部通過；跳過項目必須有仍有效的理由。
8. 文件、設定、程式與實際輸出一致。
