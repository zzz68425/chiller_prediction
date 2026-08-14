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
- OLS 圖若 X 有 threshold，畫紅色垂直虛線；若 Y 有 threshold，畫紅色水平虛線。兩者都
  顯示中文名稱、數值與來源單位，並透過 tooltip 補充說明。
- Threshold 圖層會讓圖軸包含該位置，但不延長 OLS 線段；OLS 仍只在實際 X 最小值到
  最大值間畫 200 點。座標軸在資料與 threshold 合併範圍外另留 5% 邊界，避免標籤貼邊。
- Threshold 不參與 `analysis_1min.parquet`、降頻、缺值排除、OLS、相關矩陣或資料有效性。
- 瀏覽器實際驗證 X=118 垂直虛線、Y=703 水平虛線與兩個橫排標籤皆可見，console 0 error；
  完整測試 **36/36 通過，0 skipped**。
