# 專案重整實作紀錄

## 0. 本文件用途

這份紀錄只描述目前有效的真實資料流程，並記下實作時做過的判斷、刪除、驗證與限制。
現行需求與資料契約以根目錄 `SPEC.md` 為準；本檔不是第二份規格。

## 1. 最終目的確認

匯入的對話包含早期模擬資料、P3 值層清洗與預測模型等舊方向。重整前再次確認，
目前最終成果是：

```text
讀取真實 BMS 資料 → 時間對齊與必要清洗 → 分析 value 相關性 → Streamlit 動態呈現
```

不做預測模型。現行多元線性回歸定位為帶 VIF 與 HAC 標準誤的解釋型分析，供使用者
動態指定目標、候選變數及控制條件；不把樣本內模型解讀為未來預測或因果。

## 2. 修改前基準

- Git 原本位於 `main`，沒有任何 commit，所有檔案都是 untracked。
- 建立基準 commit：`72e3f21 chore: preserve imported chiller project baseline`。
- 重整分支：`codex/rebuild-analysis-dashboard`。
- `raw/`、`data/`、`artifacts/`、執行 log、CSV 表格與 PNG 圖表不進版控。
- 規格、設定、程式、測試、自動報告與本紀錄進版控。

## 3. 規格與設定統一

### 做了什麼

- 將 `SPEC.md` 改寫成唯一有效規格。
- 重寫 `README.md`，執行順序改為 P1、P2、analysis preparation、P4、Dashboard。
- `config/preprocess.yaml` 只保留點位發現、CSV 格式與時間對齊設定。
- `config/analysis.yaml` 集中分析資料契約、降頻、統計方法、bootstrap 與 Dashboard 設定。
- 移除未啟用且容易讓人誤以為已有物理 threshold 的 `config/ranges.yaml`。

### 想法

舊專案最大的風險不是單一計算錯誤，而是文件宣告 P3 已取消，README、YAML、測試與程式
卻仍把 P3 當現行流程。先統一規格與設定，再改程式，才能判斷每項修改是否對得上需求。

## 4. P2 輕量化

### 做了什麼

- 以 `scripts/p2_align.py` 取代 `scripts/p2_align_params.py`。
- 保留：載入、排序、去重、取樣間隔推導、nearest 網格對齊、通訊中斷統計。
- 移除：運轉門檻、穩態百分位、暫態窗、內插上限等只供舊 P3 使用的推導。
- 新增原子寫檔，驗證完成前不覆蓋上一版 parquet／JSON。
- 產出 `artifacts/alignment_report.json`，保存來源檔數、網格、缺值及中斷段落。

### 想法

`raw_1min.parquet` 的責任是忠實時間對齊，不應偷偷混入值層清洗。讓 P2 保持單一責任，
換資料批次時才能分辨「CSV／時間問題」與「分析篩選問題」。

### 真實資料重跑結果

- `raw/` 目前只有 CH4、CH5、外氣溫度三個來源群組，已無 `raw/CH4/CH4/` 重複巢狀。
- 自動發現 21 個點位、105 份 CSV，共載入 6,409,137 列；必要點位齊全。
- 由資料推導取樣間隔 60 秒，對齊成 305,277 × 21。
- 全欄通訊中斷 75 分鐘、2 段；局部缺值 2 列，均保留為 NaN，未補值。
- P1、P2 都是 `0 FAIL / 0 WARN`。

## 5. 新的分析清洗檔

### 做了什麼

- 新增 `scripts/prepare_analysis.py`。
- 從 `raw_1min.parquet` 欄名的 `<machine>.elec_kw` 自動推導機台，不再掃描 `raw/`。
- 唯一運轉規則：有限且非哨兵的 `elec_kw > 0`。
- 同一分鐘多機同跑時直接中止，避免任意選一台造成看似合理但錯誤的資料。
- 其他分析值只把 NaN、inf 與 `|value| >= 1e12` 型別溢位視為結構缺值。
- 不內插、不使用 COP／溫度／壓力／流量／穩態門檻。
- 跨欄位一致性只記錄，不刪列、不改值。

### 真實資料結果

| 項目 | 結果 |
|---|---:|
| 對齊資料 | 305,277 × 21 |
| 分析資料 | 305,195 × 11 |
| CH4 運轉列 | 251,915 |
| CH5 運轉列 | 53,280 |
| 無機台運轉／缺值列 | 82 |
| 多機同時運轉 | 0 |
| 分析變數結構哨兵 | 0 |
| `thermal_kw` 缺值 | 1 |
| `oa_t` 缺值 | 1 |
| `cwst <= cwrt` 觀察 | 3；只記錄，未刪除 |

正式的清洗後分析檔是：

```text
data/analysis_1min.parquet
```

`data/raw_1min.parquet` 仍是只做時間對齊的來源檔。

## 6. P4 重建

### 修正既有問題

- 移除執行碼寫死 CH4 的選擇。
- lag 主要母體由運轉資料量推導；本批自動選到 CH4。
- `lag_optimal.csv`、`lag_curves.csv` 與 `lag_correlation.png` 現在使用相同母體。
- lag 區段除了機台切換，也會在時間戳缺口中斷；不會跨通訊中斷形成配對。
- clustermap 現在真正使用 `1 - |r|` 的階層分群距離。
- 時間尺度圖明確使用設定中的 primary frequency，不再以陣列中間位置猜測。

### 新增分析

- Mutual Information：雙向估計後取平均，先移除各機台平均差，只做相對排名。
- VIF 與設計矩陣條件數：只診斷，不自動刪欄。
- 分層：machine、machine × month、machine × cwrt bin。
- 有效樣本數：依同機台連續區段的 lag-1 自相關估計。
- Stationary block bootstrap：1,000 次、24 小時區塊，區塊不跨機台或時間缺口。
- Verdict：45 個配對依固定順序彙整，另保留共線性、有效樣本及 CI 旗標。
- 自動產生 `outputs/CORRELATION_REPORT.md`。

### 本批完整重跑結果

- P4：`0 FAIL / 0 WARN`。
- 45 列 verdict：
  - `robust` 6
  - `lag_hidden` 2
  - `indirect` 2
  - `scale_dependent` 6
  - `sign_unstable` 15
  - `inconclusive` 11
  - `negligible` 3
- 設計矩陣條件數：263.70。
- 高 VIF 顯示：4/10；`cwst` 與 `cwrt` 超過 5,000，證實未來不可直接把全部欄位塞入多元迴歸。
- bootstrap Spearman CI 跨 0：2/45。
- 目前產出 21 份 P4 CSV、9 張圖與兩份中文報告；其中 3 份 CSV 與第二份報告是後續新增的
  動態目標模型輸出。

Verdict 是統計結果的摘要，不是因果結論。只有 `robust` 可寫成「在本批資料中穩健正／反相關」。

## 7. Dashboard

### 做了什麼

- 新增 `dashboard/app.py`。
- 日期、機台、頻率及 X／Y 變數都可互動選擇。
- 顯示 Pearson、Spearman、partial、`cwrt × machine` 分箱交叉驗證、MI、散點圖、相關矩陣、lag 曲線、完整 verdict 與品質紀錄。
- 畫圖最多等距抽樣 10,000 點，但上方統計使用完整篩選資料。
- lag 計算使用 Streamlit cache；資料檔修改時間進入 cache key，換資料後不會沿用舊結果。
- Dashboard 呼叫 `src/analysis/`，沒有複製另一套統計公式。

### 驗證

本階段當時可渲染 6 個分頁；後續依需求簡化為 2 個分頁，詳見第 15 節。

## 8. 移除的 P3 遺留

### 程式與設定

- `scripts/p3_state_clean.py`
- `src/preprocess/clean.py`
- `src/preprocess/params.py`
- `src/preprocess/state.py`
- `src/preprocess/invariants.py`
- `src/preprocess/direction.py`
- `config/ranges.yaml`

### 舊資料與產物

- `data/flags_1min.parquet`
- `data/p3/clean_1min.parquet` 與空的 `data/p3/`
- `artifacts/derived_params.json`
- `artifacts/quality_report.json`
- 舊 P2/P3 執行 log

這些舊 parquet／JSON 位於 gitignore 中，刪除後不能由 Git 還原，但可由基準版本程式重新產生；
它們不再是現行流程的一部分。

## 9. 測試

舊測試主要驗證 P3 補值、穩態及門檻，已改成 36 項現行測試：

- 點位與任意機台名稱自動發現。
- 必要／選配點位。
- 時間漂移對齊、間隔推導、真實中斷。
- `elec_kw > 0`、不內插、哨兵轉缺值、一致性只記錄。
- 多機同跑中止、分桶不混機。
- lag 不跨時間缺口、主要母體由資料推導。
- Pearson／Spearman、partial、MI、VIF、分層、bootstrap、verdict schema。
- OLS 分機台斜率、Huber 離群值穩健性與 LOWESS 非線性契約。
- 動態目標模型的共同完整列、HAC lag 換算、動態 partial 控制欄、分機台係數、
  高 VIF 只警示不刪欄，以及 Tagname 參考值不篩資料。
- Plot-only threshold 固定值、無設定不補值、X/Y 規則圖層與座標軸邊界。
- Dashboard 安全 import。

目前結果：**36/36 通過，0 skipped**。

## 10. 尚未做與限制

- 沒有自訂物理值域 threshold；這是已確認的政策，不是遺漏。
- 尚未串接即時 BMS／資料庫；Dashboard 互動的是目前 parquet 批次資料。
- 缺少 HPC 排程、冷卻水塔頻率、濕球溫度與完整輔機功率，不能宣稱因果或預測能力。
- 動態目標模型沒有時間切分、外部驗證或自動變數選擇；目前只作樣本內解釋。

## 11. Streamlit CLI 匯入路徑修正

- 實際以 `uv run streamlit run dashboard/app.py` 啟動時，Streamlit 將 `dashboard/`
  放在腳本搜尋路徑，導致同層的 `src/` 無法匯入。
- `dashboard/app.py` 現在會先依自身檔案位置加入專案根目錄，不再依賴呼叫端的
  `PYTHONPATH`；`uv run streamlit run` 與 `uv run python -m streamlit run` 都適用。
- 新增隔離回歸測試，模擬只有 `dashboard/` 位於腳本搜尋起點的情況。
- 使用實際 CLI 啟動並由瀏覽器載入完整頁面驗證：標題、篩選器、10 個指標與散點圖
  均完成渲染，沒有 `ModuleNotFoundError` 或瀏覽器 console error。

## 12. 第一階段配對回歸曲線

### 做了什麼

- 新增 `src/analysis/regression.py`，與資料清洗及正式 P4 verdict 分離。
- 加入 OLS 基準直線、Huber robust 直線與 LOWESS 非參數平滑。
- 預設依 machine 分開擬合；另提供 pooled 探索模式並顯示混合偏誤警告。
- OLS／Huber 回報原始單位公式、截距與斜率；LOWESS 明確不提供單一線性係數。
- 三種方法都輸出 n、樣本內 R²、MAE、RMSE、殘差平均、標準差與 lag-1。
- 回歸模型使用目前篩選後的完整有效配對；10,000 點上限只用於散點與殘差畫圖。
- Dashboard 以 Altair 疊加散點與曲線，並新增 fitted-vs-residual、residual-vs-time。
- 快取鍵包含 parquet 修改時間、日期、機台、頻率、X/Y、方法與分組；相同條件不重算。
- `altair`、`statsmodels` 改列為直接依賴，並同步 `uv.lock`、`requirements.txt`。

### 想法與限制

- X/Y 回歸具有方向性，Y 對 X 與 X 對 Y 是不同模型；畫面已明確提示。
- Huber 的 epsilon 是損失函式設定，不會刪除或改寫資料，不是清洗 threshold。
- LOWESS 用來探索彎曲與飽和形狀；其 R² 只表示本批樣本內貼合度。
- 第一階段不輸出傳統 p-value 或 naive 信賴帶；時間序列正式推論仍需 HAC 或
  stationary block bootstrap。
- 本功能不改變 `analysis_1min.parquet`，也不加入多元迴歸、預測或因果宣稱。

### 真實資料效能與範例

完整日期、15 分鐘、`elec_kw → thermal_kw`、分機台模式：

| 方法 | 計算時間 | CH4 slope | CH5 slope |
|---|---:|---:|---:|
| OLS | 約 0.18 秒 | 0.371 | 2.125 |
| Huber | 約 0.31 秒 | 0.381 | 2.299 |
| LOWESS | 約 0.32 秒 | 不適用 | 不適用 |

上述數字只證明功能與效能，不代表兩台機台存在可直接比較的因果效率差異。

## 13. 完整降頻資料顯示

- Altair 的 `Show data` 只會顯示散點圖最多 10,000 筆的等距抽樣，容易被誤認為
  15 分鐘資料缺少時間桶；實測完整 CH4 15min 資料有 16,795 列且時間均落在 15 分鐘邊界。
- 在回歸圖下方新增「完整降頻資料（未抽樣）」區塊，內容直接來自回歸與相關性共用的
  降頻 `view`，不另做抽樣或重新計算另一份資料。
- 表格顯示時間桶起點、機台、目前 X/Y、桶內樣本數與完整率，並明示 timestamp 語意。
- 支援每頁 100、500、1,000 或 5,000 列；頁碼可遍歷全部有效配對，避免 1min 約 30 萬列
  一次傳進瀏覽器造成卡頓。
- 分頁 widget key 包含日期、機台、頻率及 X/Y；更換篩選後會回到有效頁面，不沿用舊頁碼。
- 新增分頁不遺漏測試：23 列拆為 5 頁再合併後與原始資料完全相同。

## 14. Tagname 說明與動態目標分析

### Tagname 說明的採用方式

- 讀取 `tagname 說明_v2.xlsx` 的 11 個點位說明，將 Item、名稱、單位、設備意義與參考值整理進
  `config/analysis.yaml`；Excel 原檔未修改，也不成為程式執行時的必要輸入。
- `RF_CH4_kW = 703 kW`、`kW = 118 kW`、`CWRT = 32°C`、`CWST = 37°C` 及壓力區間
  不參與清洗、篩選、分桶或模型選樣；目前也不在 Dashboard 顯示或標記。
- 原說明的 H_P／L_P 單位欄是 `kg/m³`，臨界值文字卻是 `kg/cm²`。依使用者指示忠實保留，
  顯示單位衝突警告；未取得來源確認前不自行換算。
  （2026-08-20 已由第 25 節取代：單位確認為 `kg/cm²` 錶壓，`kg/m³` 為來源筆誤。）
- 實測若把所有參考值當硬門檻，H_P 會讓 CH4 與 CH5 皆有 100% 資料落在區間外，L_P
  也會分別影響約 90.23% 與 85.47%；任一旗標合併後兩台皆為 100%。因此硬套門檻會使
  分析母體消失，且極可能把單位／語意問題誤當資料品質問題。

### 動態目標模型

- 新增 `src/analysis/target.py`，使用者可選目標 Y、多個候選 X、額外控制變數、分機台或
  合併模式，以及 4／12／24 小時 HAC 視窗。
- 每個模型先建立 Y、全部 X、實際控制欄的共同完整列；OLS、Spearman、MI、partial、VIF
  與診斷都使用同一分析母體。partial 會控制其他已選 X，不再固定只控制 `cwrt`。
- 同時估計原始尺度與標準化 OLS；標準化係數使用 HAC covariance 輸出 95% 信賴區間。
- VIF、條件數與矩陣秩只提示共線性，不自動移除使用者選定的欄位。
- 穩定性表按 machine 與 machine × month 比較標準化係數的方向和幅度。
- Dashboard 新增「目標驅動分析」分頁。模型只在按下「執行目標分析」後計算；選項改變後
  需再次執行，避免每次 widget rerun 都重算完整 HAC 模型。
- Forest plot 顯示標準化係數及 HAC 95% 信賴區間；另可下載係數證據表與穩定性表。
- P4 批次入口依 YAML 預設值輸出 `target_model_coefficients.csv`、
  `target_model_diagnostics.csv`、`target_model_stability.csv` 與
  `outputs/TARGET_DRIVER_REPORT.md`。

### 真實資料驗證

以完整日期、15 分鐘、分機台、`thermal_kw ~ oa_t + cwrt`、24 小時 HAC 為預設模型：

| 機台 | 完整列 | 調整後 R² | OA_T 標準化係數 | CWRT 標準化係數 | 最大 VIF |
|---|---:|---:|---:|---:|---:|
| CH4 | 16,795 | 0.133 | 0.586 | -0.295 | 3.88 |
| CH5 | 3,553 | 0.069 | 0.191 | 0.098 | 1.63 |

這兩台的 CWRT 係數方向不同，正是需要分機台與穩定性檢查的例子；不能只看合併係數。
AppTest 已實際按下執行按鈕並完成模型，顯示 20,348 筆完整列、2 個模型群組，沒有例外。

## 15. Dashboard 簡化為 OLS 與相關矩陣

### 決策

- Tagname 臨界值暫時完全不作用：不清洗、不篩選、不畫參考線、不標示超限點，也不顯示
  超限警告。資料的唯一運轉規則仍為有限的 `elec_kw > 0`。
- Dashboard 只保留「OLS 線性回歸」與「相關矩陣」兩個分頁。
- Huber、LOWESS、Lag、Partial、CWRT 分箱、MI、Verdict、資料品質及多元目標分析的後端
  與批次輸出保留；原 Dashboard 區塊暫停，不會建立分頁或執行計算。
- Streamlit 會把函式內獨立的多行字串透過 magic 自動渲染；停用區塊因此改為指派給未使用
  變數，保留原 UI 程式但不顯示「暫停顯示」等內部註解文字。

### OLS 算式

- OLS 使用目前日期、機台、分析頻率下的全部有效 X/Y 配對，以最小平方法估計斜率 a 與
  截距 b；散點最多 10,000 點只影響繪圖，不影響係數。
- 算式固定使用 `Y = a × X + b` 順序，程式欄名由 YAML metadata 換成 Tagname 中文名稱
  與原始單位。例如：`冰水主機製冷量 (kW) = a × 冰水主機電功率 (kW) + b kW`。
- 分機台模式為每台主機各自估計一條線；合併模式仍保留，但會提示可能混入機台差異。

### 真實資料介面驗證

完整日期、15 分鐘、X 為主機功率、Y 為製冷量、分機台模式時，AppTest 實際顯示：

```text
CH4：冰水主機製冷量 (kW) = 0.370851 × 冰水主機電功率 (kW) + 418.593 kW
CH5：冰水主機製冷量 (kW) = 2.12548 × 冰水主機電功率 (kW) + 327.297 kW
```

- 介面分頁：`OLS 線性回歸`、`相關矩陣`，共 2 個。
- 有效配對 20,348；Pearson `+0.438`、Spearman `+0.536`。
- AppTest `0 exceptions`；完整測試 **35/35 通過，0 skipped**。

## 16. Tagname v3 threshold 圖示

- 讀取 `tagname 說明_v3.xlsx` 的 `工作表1!A1:E12`；原 Excel 未修改。
- 新版固定圖示值：製冷量 703 kW、主機功率 118 kW、CWRT 32°C、CWST 37°C、
  H_P 9.8、L_P 2.7。Flow、CHRT、CHST、OA_T 與 COP 沒有 threshold，不自行設為 0。
- H_P 的 `7.8–9.8` 與 L_P 的 `1.7–2.7` 依使用者說明不是固定有效區間，而是浮動上限；
  現階段只取指定上限 9.8 與 2.7 畫線。
  （2026-08-20 已由第 25 節取代：正確語意為「觀測最大值應落入該區間」，非浮動上限。
  畫線行為本次未變更。）
- OLS 圖若 X 有 threshold，畫紅色垂直虛線；若 Y 有 threshold，畫紅色水平虛線。兩者都
  顯示中文名稱、數值與來源單位，並透過 tooltip 補充說明。
- Threshold 圖層會讓圖軸包含該位置，但不延長 OLS 線段；OLS 仍只在實際 X 最小值到
  最大值間畫 200 點。座標軸在資料與 threshold 合併範圍外另留 5% 邊界，避免標籤貼邊。
- Threshold 不參與 `analysis_1min.parquet`、降頻、缺值排除、OLS、相關矩陣或資料有效性。
- 瀏覽器實際驗證 X=118 垂直虛線、Y=703 水平虛線與兩個橫排標籤皆可見，console 0 error；
  完整測試 **36/36 通過，0 skipped**。

## 17. Timestamp 趨勢查詢

- Dashboard 新增「Timestamp 趨勢查詢」分頁，共用側邊欄的日期區間、機台與分析頻率，
  不另外建立一套清洗或降頻邏輯。
- 可選一個左側 Y 軸變數，以及選配的一個右側 Y 軸變數；雙變數使用獨立尺度，顏色區分
  變數、線型區分機台，滑鼠 tooltip 顯示 timestamp、機台、變數與數值。
- timestamp 沿用既有語意，代表所選分析頻率的時間桶起點。趨勢線不進行內插，缺值仍在
  完整表中保留。
- 圖表超過 `dashboard.timeseries_max_points` 時，依機台與變數平均分配額度後等距抽樣；
  這只限制送往瀏覽器的點數，不影響 OLS、相關矩陣或完整 Timestamp 表。
- 完整 Timestamp 表採既有分頁元件，顯示桶內樣本數與完整率，所有頁合併後不遺漏資料。
- 每條線依機台、變數及時間連續性建立區段；遇到缺值或缺少時間桶後另起線段，圖上不會
  把停機／通訊缺口前後的點直接連起來。
- 本機瀏覽器實際驗證三個分頁、預設 `elec_kw + cwrt` 雙軸圖、完整 Timestamp 表均可顯示，
  console 0 error；完整測試 **38/38 通過，0 skipped**。

## 18. Timestamp 複數變數與尺度處理

- 變數選擇改為 multiselect，最多可同時選 6 個；預設仍為 `elec_kw, cwrt`，顏色固定表示
  變數，線型表示機台。
- 新增「標準化趨勢」並設為預設模式。Z-score 在目前日期範圍內按 `machine × variable`
  分別計算，公式為 `(value - mean) / population_std`，不把 CH4、CH5 或不同變數混在一起。
- 標準化只建立繪圖欄位；tooltip 同時顯示原始值、單位及 Z-score，完整 Timestamp 表只保存
  原始值，不影響 OLS、相關矩陣、threshold 或資料清洗。
- 新增「原始值分圖」，每個變數一個獨立 Y 軸小圖並共用 timestamp，適合查看實際數值；
  「雙軸原始值」保留既有功能，但超過兩個變數時明確要求改選，不自行忽略任何變數。
- 本機瀏覽器實際驗證標準化、原始值分圖、雙軸三種模式；加入第三個變數後雙軸會顯示限制
  訊息，切回標準化可正常顯示 61,044 個完整數值點並抽樣 20,000 點。OLS 與相關矩陣仍可
  切換，console 0 error；完整測試 **40/40 通過，0 skipped**。

## 19. BMS COP 加入 Timestamp

- `raw_1min.parquet` 已有 `CH4.cop` 與 `CH5.cop`，來源是 BMS 點位，不是程式手算。
- COP 加入 `analysis_1min.parquet` 的 Timestamp 專用欄位與 Dashboard 複選清單；預設趨勢變數
  改為 `elec_kw, cop, cwrt`。完整表格、tooltip 與分圖均顯示 BMS 原始值，單位為 `#`。
- COP 不加入 `variables.primary`，因此 OLS X/Y 與 10 變數相關矩陣維持不變；程式也不使用
  `thermal_kw / elec_kw` 重算、補值或替換 BMS COP。
- 實測運轉資料：CH4 COP 有 642 筆零值、2 筆負值，範圍 -251.728～411.696；CH5 有
  360 筆零值，範圍 0～3806.027。CH5 BMS COP 與 `thermal_kw / elec_kw` 的 Pearson 僅
  約 0.049，來源公式未確認前不應把兩者視為相同定義。
- 重建後 `analysis_1min.parquet` 為 305,195 列、12 欄；CH4、CH5 的 COP 均與
  `raw_1min.parquet` 逐筆完全一致。瀏覽器確認 Timestamp 預設選到 COP，OLS X 清單仍為
  10 個主要變數且不含 COP，console 0 error；完整測試 **41/41 通過，0 skipped**。

## 20. DuckDB SQL-like 資料檢視表

- 新增 DuckDB 1.5.5 相依性，並同步更新 `pyproject.toml`、`uv.lock` 與 `requirements.txt`。
- 新增 `src/query/duckdb_view.py`，以記憶體 DuckDB 直接查詢 `analysis_1min.parquet`；Parquet
  路徑、時間、機台及數值條件都用 `execute(sql, parameters)` 傳入。
- 查詢欄名、排序欄、運算子及頻率皆使用程式白名單；測試會拒絕偽造欄名與運算子。服務只
  產生 `WITH ... SELECT`，沒有建立資料庫檔，也沒有 INSERT／UPDATE／DELETE／DROP 入口。
- Streamlit 新增「資料檢視表」分頁，可選欄位、平均值條件、排序、1,000～50,000 列上限、
  100／500／1,000 列分頁、CSV 下載，並顯示實際參數化 SQL 與參數清單。
- 本機瀏覽器實際執行完整日期、CH4＋CH5、15 分鐘查詢：可回傳 5,000 列、每頁 500 列，
  第 2 頁正確顯示第 501～1,000 列；啟用 `Chiller kW >= 50` 後 SQL 與結果正常更新。
  頁面無 Streamlit 執行錯誤；完整測試 **44/44 通過，0 skipped**。

## 21. COP 擴充至所有目前顯示的分析

- 更正第 19 節的暫行限制：`cop` 從 `timeseries_extra` 移入 `variables.primary`，目前 11 個
  分析變數形成 55 個無序配對。
- DuckDB 資料檢視表原本已包含 COP；本次確認其仍在預設 SELECT 欄位與條件／排序白名單。
- OLS 的 X／Y 選單與 Pearson／Spearman 相關矩陣均納入 COP，且沿用相同日期、機台、頻率、
  `elec_kw > 0` 與 pairwise dropna 規則。
- COP 仍是 BMS 原始點位，不以 `thermal_kw / elec_kw` 重算。來源公式未確認，零值、負值與
  極端值不另行排除；選作 OLS 變數及矩陣說明中會顯示此限制。
- 重建 `analysis_1min.parquet` 後仍為 305,195 列，COP 缺值為 0，資料準備為 0 FAIL／0 WARN。
  瀏覽器實際選擇 COP 作為 X，分機台 OLS 成功產生實際名稱算式；DuckDB 預設 SELECT 與
  Spearman 矩陣皆可見 COP。完整測試 **44/44 通過，0 skipped**。
- 重跑完整 P4 批次後為 11 變數／55 配對，21 個表格、9 張圖、相關性報告與目標報告均已
  重建，結果 **0 FAIL／0 WARN**；`verdict.csv` 與 `CORRELATION_REPORT.md` 均包含 COP 配對。

## 22. 冷媒飽和溫度與 Lift 納入完整流程

- 新增 CH4、CH5 的 BMS `C_T`、`E_T` 點位辨識，分別保存為 `cond_sat_t`（冷媒冷凝飽和
  溫度）與 `evap_sat_t`（冷媒蒸發飽和溫度）；兩台機器各 5 份 CSV，並設為必要點位。
- P1 實際發現 25 個點位、125 份 CSV、7,629,903 筆來源列，所有 TagName 均匹配且必要點位
  齊全；P2 重建 `raw_1min.parquet` 為 305,277 列 × 25 欄，仍有原本 75 列全欄通訊中斷。
- 分析準備依同一機台、同一分鐘計算
  `refrigerant_lift = cond_sat_t - evap_sat_t`。此欄不是原始 BMS 點位，不回寫 raw；任一來源
  缺值時保留缺值，不做內插或溫度臨界值篩選。
- 重建 `analysis_1min.parquet` 為 305,195 列 × 15 欄（`machine` + 14 個分析變數）。新增三欄
  各有 12 筆缺值；305,183 筆可比較資料均符合 `cond_sat_t > evap_sat_t`，一致性檢查只記錄、
  不刪列。運轉規則仍只有有限數值的 `elec_kw > 0`。
- Timestamp、DuckDB 資料檢視表、單變數 OLS 與相關矩陣均由 `variables.primary` 取得三個
  新欄位；資料檢視表新增短欄名與 °C 單位。
- P4 擴充為 14 變數／91 配對，21 個表格、9 張圖與兩份報告均已重建，結果
  **0 FAIL／0 WARN**。設計矩陣 rank 13/14 是因為 Lift 為兩個來源溫度的精確線性組合；
  這是預期共線性，未來多元迴歸不得同時選三者。
- 實際 DuckDB 15 分鐘查詢可回傳三個新欄位，單變數 OLS 可產生實際名稱算式；Streamlit
  AppTest 為 **0 exceptions**，完整測試 **49/49 通過**。

## 23. 六項設備衍生變數

- 依使用者公式保存六項衍生變數：`chw_delta_t = chrt - chst`、
  `cw_delta_t = cwst - cwrt`、`load_ratio = elec_kw / 118`、
  `refrigerant_compression_ratio = h_p / l_p`、`refrigerant_pressure_delta = h_p - l_p`，以及
  已存在且公式一致的 `refrigerant_lift = cond_sat_t - evap_sat_t`。
- 衍生計算只允許程式白名單的相減、兩欄相除及除以固定常數，不執行設定中的任意公式字串。
  所有公式使用同機台、同分鐘來源；來源缺值、非有限或型別溢位時衍生值為缺值。
- 負載率保存比例值，`1.0 = 100%`；118 kW 是使用者指定的固定分母，不是清洗門檻。
  冷媒壓縮比遇到 `L_P = 0` 時單獨成為缺值，高低壓差仍可保留，整列不刪除。
- 重建 `analysis_1min.parquet` 為 305,195 列 × 20 欄（`machine` + 19 變數）。六項公式逐筆
  與來源重算的最大絕對誤差均為 0；前五個新欄位無缺值，冷媒 Lift 沿用來源的 12 筆缺值。
- 真實資料範圍顯示負載率可略高於 1（CH4 最大 1.0246、CH5 最大 1.0178），依目前免值域
  threshold 契約原樣保留。冷卻水溫差最小 -0.1°C，對應既有 3 筆一致性違反，只記錄不刪除。
- Timestamp、DuckDB 資料檢視表、OLS 與相關矩陣均納入六項變數；DuckDB 實查成功，
  `verdict.csv` 中每項各有 18 組配對。負載率反推功率的 OLS 斜率為 118，符合定義。
- P4 重建為 19 變數／171 配對，21 個表格、9 張圖與兩份報告均完成，結果
  **0 FAIL／0 WARN**。新增的固定比例與差值恆等式使設計矩陣 rank 為 14/19，屬預期
  共線性；多元迴歸不得把同一恆等式的原始欄與衍生欄全部同時放入。
- 完全相關配對使 percentile bootstrap 點估計可能因浮點誤差略超出 CI 端點；信賴區間圖改為
  直接畫 `[low, high]` 線段與獨立點估計，保留原統計值且避免 Matplotlib 負 `xerr`。
  Streamlit AppTest 為 **0 exceptions**，完整測試 **53/53 通過**。

## 24. MLR／XGBoost 時間外模型驗證

### 目的與定位

- 專案在既有「讀取 → 對齊／必要清洗 → 相關性 → Streamlit」流程後加入模型驗證，
  但不建立線上預測、自動控制或最佳化服務。
- 多元 OLS（畫面簡稱 MLR）負責係數解釋；XGBoost 是非線性 challenger，用來檢查
  線性形式是否有可泛化的缺口。兩者都不作因果證明。
- Dashboard 直接選擇「分析目標」，沒有「驗證問題」欄位。現階段目標為主機功率
  `elec_kw` 與 BMS 原始 COP。

### 後端與資料契約

- 新增 `src/analysis/model_validation.py`，不改寫 `analysis_1min.parquet`，也不新增清洗門檻；
  資料仍只依既有 `elec_kw > 0` 運轉規則與降頻完整率契約產生。
- 每台機台各自使用 target、`thermal_kw` 與全部已選 X 的共同完整列，再依 timestamp
  切成 60% train、20% validation、20% test。MLR 與 XGBoost 共用完全相同的資料列與切分。
- MLR 只在 train 估計原始係數、標準化 β 與 HAC 95% CI；XGBoost 只用 train 擬合並以
  validation early stopping。MAE、RMSE、R² 最後在未參與訓練的 test 比較。
- 功率目標自動排除 `load_ratio`、COP；COP 目標自動排除 `elec_kw`、`load_ratio`。
  `thermal_kw` 固定作為負載控制，不出現在可選 X 清單。
- 冰水溫差、冷卻水溫差、冷媒壓差與冷媒飽和溫度 Lift 的三欄恆等式禁止三欄全選；
  其他高 VIF 只警告，不依單一門檻自動刪除。
- XGBoost 解釋採測試集 permutation importance；占比不是因果比例，高相關欄位可能分攤
  importance。新增並鎖定 `xgboost==3.4.1`，同步更新 `pyproject.toml`、`uv.lock` 與
  `requirements.txt`。

### 固定製冷量情境

- 可調參數目前只允許 `chst, flow, cwrt`；冷媒壓力、壓縮比、壓差與 Lift 保留為診斷量。
- baseline 與 scenario 送入兩個模型時，`thermal_kw` 都設為使用者輸入的完全相同值。
- 「目前製冷量 ±5%」與「相同負載十分位」只用來尋找歷史基準值與顯示支持範圍；
  兩者都不代表負載已固定，也不改變模型輸入中的固定製冷量。
- 情境 slider／輸入值只呼叫已快取模型預測，不會重新訓練；資料版本、日期、機台、頻率、
  目標、特徵或 HAC 設定改變後才需重新按下「執行模型驗證」。

### 真實資料驗證

- 完整日期、15 分鐘、預設 X=`cwrt, chst, flow, oa_t, refrigerant_lift`、24 小時 HAC 時，
  模型母體共 20,348 列：CH4 16,795 列（10,077／3,359／3,359），CH5 3,553 列
  （2,131／711／711）。
- 功率目標 Test 結果：CH4 MLR RMSE 1.8659、R² 0.8662；XGBoost RMSE 4.8512、
  R² 0.0953，因此判為 MLR 較好。CH5 MLR RMSE 1.4292、R² 0.7899；XGBoost
  RMSE 1.3989、R² 0.7988，兩者接近，優先使用較易解釋的 MLR。
- CH4 的 `cwrt` 與 `refrigerant_lift` VIF 分別約 54.70、38.85，畫面會警告不可把個別
  係數當成可獨立拆分的效果；資料仍保留，沒有自動刪欄。
- COP 目標的 CH4、CH5 Test R² 皆小於 0；兩種模型都無法通過時間外驗證。這與 COP
  來源公式未知、歷史值異常範圍及缺少重要控制變數一致，介面不會將其包裝成可靠模型。

### 驗收

- Streamlit AppTest 初始與實際按下「執行模型驗證」後均為 **0 exceptions**；可顯示兩台
  實際多元中文算式、HAC／VIF 表、模型比較、permutation importance 與固定製冷量情境。
- 新增洩漏防線、恆等式拒絕、時間切分、線性係數、可重複非線性與固定負載情境測試；
  完整測試 **59/59 通過，0 skipped**。


## 25. Tagname 臨界值語意更正與 H_P／L_P 單位確認

更新日期：2026-08-20。本節取代第 16 節「浮動上限」的說明，以及第 264-271 行對單位衝突的
暫時處置。程式行為本次未變更。

### 臨界值語意

- 使用者更正：`tagname 說明_20260817.xlsx` 臨界值欄的波浪號不是高低操作區間，而是
  「觀測最大值應落入此區間」。單值欄位（703、118、32、37）同樣解讀為「最大值不得超過」。
- 原記載（第 16 節）把 `7.8~9.8`、`1.7~2.7` 當成浮動上限並只取上限畫線，語意不正確。
- 依新語意重新判定各機台的實測最大值：

  | 變數 | 臨界值 | CH4 最大 | CH5 最大 | 判定 |
  |---|---|---|---|---|
  | H_P | 7.8~9.8 kg/cm² | 9.10 | 8.70 | 落在區間內 |
  | L_P | 1.7~2.7 kg/cm² | 4.50 | 3.80 | 高於區間 |
  | CWRT | 32 °C | 32.70 | 32.40 | 超出，佔 0.06%／0.15%，最長連續 67／72 分鐘 |
  | kW | 118 kW | 120.90 | 120.10 | 超出，僅 4／3 分鐘 |
  | CWST | 37 °C | 35.70 | 35.40 | 未達 |
  | RF_CH4_kW | 703 kW | 674.16 | 642.91 | 未達 |

- 新語意下 H_P 兩台皆落在區間內，與舊語意「中位數 6.9 長期低於下限」的矛盾一併解消。

### 單位確認

- 以 R134a 飽和曲線由 `C_T`／`E_T` 反推壓力，與 `H_P`／`L_P` 實測比較（CH4）：

  | 對應 | 中位差 | MAE | 相關 |
  |---|---|---|---|
  | C_T → H_P | −0.003 kg/cm² | 0.014 | 0.9996 |
  | E_T → L_P | −0.001 kg/cm² | 0.008 | 0.9791 |

- 結論：冷媒為 R134a，`H_P`／`L_P` 為 kg/cm² 錶壓；原說明單位欄的 `kg/m³` 為筆誤（密度單位）。
  `config/analysis.yaml` 的 `unit` 已由 `kg/m³` 更正為 `kg/cm²`。此欄只用於顯示，不參與計算。
- 此比對同時交叉驗證了 `C_T`／`E_T` 與 `H_P`／`L_P` 四個點位彼此一致，可作為資料品質證據。

### L_P 高於區間的原因

- 臨界區間換算回飽和溫度：H_P 區間對應冷凝 34.1–41.6 °C，L_P 區間對應蒸發 −2.5 至 6.3 °C。
- L_P 區間對應約 7 °C 冰水出水的設計點；本機實際運轉於 12.7 °C 蒸發飽和溫度
  （冰水出水中位 14.1 °C）。因此 L_P 全時段高於 2.7 是運轉點與設計點不同，不是資料異常。
- 相對於設計出水溫，現況已把蒸發飽和溫度提高約 7 °C，這是實測 Lift 中位僅 16.7 °C、
  COP 中位 9.3 的主要原因。此點同時說明為何 `chst` 在資料期間沒有變異可供識別。

### 本次變更範圍

- 已改：`config/analysis.yaml` 的 `h_p`／`l_p` 之 `unit` 與 `reference_note`；`SPEC.md`
  第 3 章 threshold 段落；本節。
- 未改：`threshold` 結構仍為單一 `value`，`dashboard/app.py` 的
  `_threshold_annotation`、`_threshold_domain`、`_regression_chart` 與相關測試皆未變更。
- 因此資料產出、相關性、OLS、MLR、XGBoost 與滾動驗證結果全部不變，不需重跑 p1／p2／
  prepare_analysis。

### 待決定

- 判定要用瞬時值或平均窗（15 分鐘／1 小時）。CWRT 與 kW 的超出都是短暫瞬態，
  基準不同會得到不同結論。
- 區間型 threshold 的繪製方式，以及是否標記觀測最大值。
- `_threshold_domain` 對區間的處理：L_P 區間 1.7–2.7 遠低於實測 3.2–4.5，
  若一併納入座標軸會壓縮散點，建議標示為不適用而不繪製。

## 26. 參數看板與後台穩健性檢驗

更新日期：2026-08-20。

### 目的與定位

- 使用者需求改為「只要看得到係數怎麼跑、趨勢怎麼走、參數建議」，因此新增
  「參數看板」分頁並排在第一位；規格曲線、自助法、外插比例等診斷全部移到後台，
  畫面不呈現，也不對使用者陳述模型準或不準。
- 後台檢驗的唯一用途是決定：哪個參數可以出現在建議卡，以及信心標籤是高／中／低。
- 本分頁不評估預測準度，沒有任何欄位使用 R² 或 RMSE。既有「模型驗證」分頁不受影響。

### 為什麼需要這道閘門

- 偏好規格估出的 `chst` 係數為 `+24.76 kW/°C`，換算後是「出水溫每升 1 °C，功率
  上升約 53%」，物理上不可能，且與理論方向表的 ↓ 相反。若直接把係數轉成建議，
  看板會叫人往錯的方向調。
- 因此建議卡必須通過三道後台閘門才給數字：實際變異足夠、方向與理論一致、
  不同分析設定下結論一致。任何一道沒過就只顯示一句話原因，不顯示數值。

### downstream：本次最關鍵的建模決定

- `robustness.downstream` 明列每個變數的下游（運轉結果）欄位；估計該變數效果時，
  這些欄位不得作為控制變數，否則會把它的作用路徑堵住。
- 實測同號率（規格曲線，CH4＋CH5、1h＋6h、含／不含季節諧波）：

  | 焦點變數 | 未排除下游 | 排除下游後 | 排除後中位 β |
  |---|---:|---:|---:|
  | `cwrt` | 50% | **100%** | +0.872 |
  | `oa_t` | 64% | **100%** | +0.540 |
  | `cond_sat_t` | 84% | 100% | +1.085 |
  | `refrigerant_lift` | 60% | 97% | +0.703 |
  | `chst` | 94% | 82% | +0.105 |
  | `flow` | 98% | 98% | +0.051 |
  | `refrigerant_pressure_delta` | 100% | 100% | +1.050 |

- 未排除下游時 `cwrt` 的方向等同擲硬幣，排除後穩定為正且與理論一致。此規則放在
  設定檔而非程式碼，便於稽核與調整。

### 理論方向表

- 依「資料分析後，整理出下列三個結論.docx」把 ↑↓∩± 表轉成 `theory_directions`，
  涵蓋 `elec_kw` 與 `cop` 兩個目標各 18 個欄位。
- `optimum`（∩）與 `ambiguous`（±）不能用符號比對判定，比對結果回傳 None，
  不會誤判為通過或不通過。標「*」者記為 `conditional`，代表只在相同冷量或
  相同負載條件下成立。
- 此表只用於比對估計符號，不參與清洗、篩選或模型估計。

### 後端

- 新增 `src/analysis/robustness.py`，不改寫 `analysis_1min.parquet`，不新增清洗門檻，
  也不使用 Tagname threshold 篩樣本。
- `run_spec_curve` 列舉「允許的控制變數子集 × 頻率 × 是否加季節諧波 × 機台」，
  回報每個候選變數的標準化係數分布、同號率與顯著且同號率。
- 季節控制使用年週期諧波而非月份虛擬變數：訓練期沒出現過的月份無法估計虛擬變數係數，
  諧波則可外推到未見日期。
- `fit_trend_block` 以 60 天窗、每 7 天推進計算滾動標準化係數與 HAC 95% CI。
- `relative_variation` 以 P1–P99 幅度除以中位數絕對值判斷「資料期間是否曾調整」，
  門檻 0.05。本資料 `chst` 為 0.032（14 °C 上下 0.45 °C，約 4 個感測器刻度）、
  `flow` 0.076、`cwrt` 0.479。

### Dashboard

- 分頁自帶頻率選單，只開放後台檢驗涵蓋的 1h 與 6h，不沿用側邊欄的 15min；
  否則畫面顯示的係數與後台檢驗會不是同一批資料。
- ① 係數：標準化 β 橫條圖 ＋ 沿用舊版呈現方式的原始單位 OLS 算式；
  每單位影響與信賴區間收在 expander。
- ② 趨勢：滾動窗的標準化係數折線，並自動指出變化最大的參數。
- ③ 參數建議：每張卡顯示「每調整一個步階 → 目標變化百分比區間 ＋ COP 區間」與
  信心標籤；未通過閘門時只顯示原因，數值欄位保持缺值。

### 真實資料驗證

- CH4、1h、X＝`cwrt, chst, flow, oa_t`，有效資料 4,199 筆，Adjusted R² 0.9798：

  `冰水主機電功率 = -459.49 + 0.0408527 × 冰水主機製冷量 + 4.02087 × 冷卻水回水溫度
  + 24.7632 × 冰水出水溫度 + 0.420298 × 冰水流量 − 0.140398 × 外氣溫度`

- 趨勢共 23 個滾動窗；`cwrt` 相對影響由 +1.109 降至 +0.651，同號率 100%。
- 建議卡結果：

  | 參數 | 步階 | 目標變化 | COP | 信心 |
  |---|---|---|---|---|
  | 降低冷卻水回水溫度 | −1 °C | −8.8% ~ −8.4% | 9.34 → 10.20 ~ 10.24 | 高 |
  | 降低冰水流量 | −5 m³/Hr | −6.4% ~ −2.6% | 9.34 → 9.59 ~ 9.98 | 高 |
  | 提高冰水出水溫度 | +1 °C | 不提供 | — | 資料期間未曾調整過 |

- 建議卡的效益區間由該係數的 HAC 95% CI 乘以步階換算，不是點估計。

### 限制

- 建議為「控制其他已選變數後的條件關聯」，不是因果效果，也不是控制策略。
- 冷卻水回水溫的建議未計入冷卻塔風扇耗電：資料中沒有塔側功率點位，
  因此該數字是主機側節能，不是全廠淨節能。
- `chst` 被擋下的原因是資料期間未曾調整，不代表該參數沒有調整空間。
- 規格曲線目前只涵蓋 `candidate_pool` 內的變數與 `max_controls: 3` 以內的組合。

### 驗收

- 新增 `tests/test_robustness.py` 共 21 個測試，涵蓋理論表轉錄、下游排除、
  係數還原（以已知係數生成的合成資料驗證）、滾動窗、變異門檻、三道閘門與端到端流程。
- `tests/test_dashboard.py` 新增 3 個測試，檢查三塊標題存在、後台名詞不出現在畫面文案、
  以及建議卡在缺值時不拋錯。
- Streamlit AppTest 初次載入與按下「更新分析」後均為 **0 exceptions**；
  完整測試 **83/83 通過，0 skipped**。
