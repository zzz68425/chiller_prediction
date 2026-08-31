# Chiller MVP — 真實 BMS 資料分析與模型驗證

本專案把冰水主機 BMS CSV 轉成可稽核的分析資料，完成相關性分析、解釋型多元回歸，
再以 XGBoost 檢查線性模型的時間外泛化缺口，並以 Streamlit 互動呈現。
唯一現行規格是 [SPEC.md](SPEC.md)。

```text
真實 CSV → 時間對齊 → 必要清洗 → 相關性分析 → MLR／XGBoost 時間外驗證 → Dashboard
```

## 核心規則

- 原始 CSV 永不覆寫。
- 運轉判定只有 `elec_kw > 0`；不使用舊 P3 的推導門檻。
- 不內插、不使用穩態旗標，也不讀取舊 P3 的 clean／flags 產物。
- NaN、inf 與型別溢位哨兵不參與統計，其餘量測值原樣保留。
- `C_T`、`E_T` 分別保存為冷媒冷凝／蒸發飽和溫度；另以同機台、同分鐘
  `refrigerant_lift = C_T - E_T` 建立衍生欄位，來源缺值時不補值。
- 分析資料另保存冰水／冷卻水溫差、118 kW 基準負載率、冷媒壓縮比與高低壓差；
  全部由同一機台、同一分鐘的原始量測計算，不作額外有效值門檻。
- 相關性、MLR、GAM 與 XGBoost 都不等於因果。
- 參數看板 ① 對每個參數分開擬合 `目標 ~ 參數 + 製冷量分箱固定效果 + 分箱內製冷量`。
  主規格使用 10 kW 分箱，5／20 kW 只作敏感度；使用者選擇的分析頻率會直接決定估計
  資料，增減其他參數不會改變既有參數的係數。各列仍是不同模型，不能拼成預測算式。
- P5 與參數看板都使用單參數條件式關聯比對 docx 理論方向；P5 另提供跨機台共同負載
  支撐與 GAM，參數看板則依目前選定機台、期間及頻率即時計算。
- MLR 用於係數解釋；XGBoost 用於單參數非線性趨勢、challenger 與時間外驗證，
  不交付線上預測、自動控制或最佳化系統。
- 兩種模型按機台分開，使用相同 complete-case 資料及時間順序切分；不得用隨機切分
  混入未來資料。
- Tagname v3 threshold 只在 OLS 圖以紅色虛線標示，不參與清洗、篩選或模型估計。

## 安裝

需要 Python 3.12 以上；目前以 Python 3.14.6 驗證。

```powershell
cd C:\path\to\chiller-mvp
uv sync
```

## 完整執行

```powershell
# 1. 盤點點位與原始 CSV
uv run python -m scripts.p1_discover_load

# 2. 對齊共同時間網格，產生 data/raw_1min.parquet
uv run python -m scripts.p2_align

# 3. 只保留運轉機台並做結構清洗，產生 data/analysis_1min.parquet
uv run python -m scripts.prepare_analysis

# 4. 完整相關性分析、圖表、verdict 與報告
uv run python -m scripts.p4_correlation

# 5. 跨機台條件式 MLR／GAM，與 docx 理論方向表逐列比對
uv run python -m scripts.p5_theory_check

# 6. 測試
uv run python -m unittest discover -s tests -v

# 7. 互動式 Dashboard
uv run streamlit run dashboard/app.py
```

每個批次入口的完整終端輸出會覆寫到 `outputs/logs/<入口名稱>.log`。

## 主要資料與輸出

| 路徑 | 說明 | 版控 |
|---|---|---|
| `raw/` | 真實 BMS CSV | 不進 Git |
| `data/raw_1min.parquet` | 只做時間對齊的寬表 | 不進 Git |
| `data/analysis_1min.parquet` | `machine` + 19 個分析變數（13 個量測角色、6 個衍生變數）；無內插 | 不進 Git |
| `artifacts/alignment_report.json` | 取樣間隔、網格與中斷統計 | 不進 Git |
| `artifacts/analysis_quality.json` | 篩選漏斗、缺值與一致性觀察 | 不進 Git |
| `outputs/tables/` | 各方法 CSV 與所有無序配對的 verdict | 可重建，不進 Git |
| `outputs/figures/` | heatmap、lag、partial 等圖 | 可重建，不進 Git |
| `artifacts/theory_check_support.json` | 跨機台共同負載支撐區間與各機台列數 | 不進 Git |
| `outputs/CORRELATION_REPORT.md` | 自動產生的中文主報告 | 進 Git |
| `outputs/TARGET_DRIVER_REPORT.md` | 預設目標模型的係數、診斷與限制 | 進 Git |
| `outputs/THEORY_CHECK_REPORT.md` | docx 理論方向表的逐列比對結果 | 進 Git |
| `outputs/IMPLEMENTATION_LOG.md` | 開發決策與驗收紀錄 | 進 Git |

## 批次分析內容

- Pearson／Spearman 與頻率敏感度
- Lag correlation
- Partial correlation 與 `cwrt × machine` 分箱驗證
- Mutual Information
- VIF 與條件數
- 分機台、月份 × 機台、`cwrt` 區間 × 機台
- 有效樣本數與 stationary block bootstrap 信賴區間
- 每個變數配對的 verdict
- 配對探索後端保留 OLS、Huber、LOWESS 曲線與殘差診斷
- 目標分析後端保留可指定目標、解釋變數、控制變數及分組方式的多元 OLS
- 標準化係數、HAC 95% 信賴區間、動態 partial correlation、VIF 與跨機台／月份穩定性
- Dashboard 模型驗證後端另以 `thermal_kw` 為固定負載控制，比較多元 OLS 與 XGBoost
  的 validation／test MAE、RMSE、R²，並提供測試集 permutation importance
- 理論方向檢驗（P5）：跨機台共同負載支撐內的單參數條件式 MLR、「機台×日期」群聚
  穩健標準誤、BH-FDR 多重比較校正，以及 `目標 ~ s(製冷量) + s(參數) + 機台` 的 GAM
  曲線判讀；結果逐列比對 `theory_directions`，判定符合／部分符合／不符合
- Tagname 單位、說明與參考值；參考值不改變任何資料列

## 目前 Dashboard

- 顯示「Timestamp 趨勢查詢」、「資料檢視表」、「OLS 線性回歸」、「相關矩陣」與
  「模型驗證」五個分頁。
- Timestamp 趨勢共用日期、機台與分析頻率篩選，一次可選最多 6 個變數，並提供標準化疊圖、
  原始值分圖及最多兩個變數的雙軸原始值模式。
- BMS 原始 COP 可用於 Timestamp、DuckDB 資料檢視表、OLS 與相關矩陣；不假設其來源公式，
  也不覆寫原始欄位。參數看板是唯一例外：為了讓 kW 與 COP 使用一致定義，它在選定頻率
  彙整後計算 `thermal_kw / elec_kw`；零值、負值與極端 BMS COP 仍原樣保留於其他分頁。
- 冷媒冷凝飽和溫度、蒸發飽和溫度與衍生 Lift 同樣可用於四個 Dashboard 分頁；Lift
  是精確線性組合，未來多元迴歸不可與兩個來源溫度同時當作解釋變數。
- 冰水溫差、冷卻水溫差、負載率、冷媒壓縮比與高低壓差也可用於前四個探索分頁。負載率保存
  `elec_kw / 118` 的比例值，`1.0` 代表 100%；`L_P = 0` 時壓縮比保留為缺值。
- 標準化模式在每個 `machine × variable` 內計算 Z-score，但 tooltip 與完整分頁表格保留原始
  數值及單位；只有瀏覽器繪圖超過 20,000 個數值點時等距抽樣。
- 「資料檢視表」使用 DuckDB 1.5.5 直接唯讀查詢 `analysis_1min.parquet`，可複選 SELECT
  欄位、設定一個平均值條件、ORDER BY、ASC／DESC、列數上限、分頁及 CSV 下載。
- DuckDB 查詢沿用日期、機台、頻率與完整率規則；欄名／運算子使用白名單，數值使用參數化
  `?` 傳入。第一版不接受任意 SQL 文字，也不建立可寫入的資料庫檔。
- OLS 為單一 X、單一 Y，依實際 Tagname 名稱顯示 `Y = a × X + b` 原始單位算式。
- 預設分機台估計；散點可抽樣，但斜率、截距與模型摘要使用全部有效配對。
- 「模型驗證」直接選擇功率或 BMS COP 作為分析目標，不顯示額外的「驗證問題」欄位。
  `thermal_kw` 固定作為負載控制；功率模型排除 `load_ratio` 與 COP，COP 模型排除
  `elec_kw`、`load_ratio` 與 `cw_delta_t`，確定性恆等式也不得三欄全選。
- 參數看板顯示 10 kW 製冷量分箱主估計、日期群聚穩健 95% CI、5／20 kW 分箱敏感度與
  理論方向比對；同製冷量內變動不足、CI 含 0 或敏感度方向翻轉時標為「不判定」。穩定但
  與理論相反的結果保留為診斷警示，不改寫係數，也不得產生調整建議。
- 「GAM + XGBoost 趨勢」分頁可將兩種模型疊在同一張圖，也可個別顯示；兩者使用
  同一台機台、同一目標、同一參數與相同固定製冷量。
  GAM 使用 15 分鐘資料擬合 `目標 ~ s(製冷量) + s(參數)`，並畫一條預測曲線與淡色
  95% CI；XGBoost 只以「製冷量 + 所選參數」預測電功率，COP 則固定以
  `製冷量 / XGBoost 預測電功率` 換算，確保兩個目標彼此一致。兩者固定使用者選擇的
  製冷量，而且只畫該負載附近實際出現的參數 P05–P95 支撐。比較模式以藍線與淡色
  95% CI 顯示 GAM、橘線顯示 XGBoost。XGBoost 另做滾動時間外驗證，未通過時在圖下方
  明確警示。分析參數另包含電功率負載率；因其定義為 `elec_kw / 118`，選取後自動改成
  紫色公式曲線：kW 使用 `118 × 負載率`，COP 使用
  `固定製冷量 / (118 × 負載率)`，不擬合 GAM／XGBoost，也不宣稱為參數效果。
  本版不加入其他參數或參數間交互作用。
- MLR 顯示實際名稱算式、原始係數、標準化 β、HAC 95% CI 與 VIF；XGBoost 使用同一時間
  切分，比較 validation／test 指標並顯示測試集 permutation importance。
- 固定製冷量情境的調整前後都使用完全相同的 `thermal_kw`；「目前製冷量 ±5%」與
  「相同負載十分位」只用於選擇歷史支持資料，不代表模型負載仍可浮動。
- Huber、LOWESS、Lag、Partial、MI、Verdict、資料品質及舊版樣本內多元目標 UI 目前不顯示。
- 有設定 threshold 的 X 會畫垂直虛線，Y 會畫水平虛線；運轉資料仍只以
  `elec_kw > 0` 篩選。

Dashboard 與批次分析共用 `src/analysis/`，不複製統計公式。
趨勢線與散點圖為效能可抽樣；完整資料區塊採分頁顯示全部資料與時間桶品質欄位。
