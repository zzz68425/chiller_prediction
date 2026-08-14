# Chiller MVP — 真實 BMS 資料相關性分析

本專案把冰水主機 BMS CSV 轉成可稽核的分析資料，完成相關性分析並以 Streamlit
互動呈現。唯一現行規格是 [SPEC.md](SPEC.md)。

```text
真實 CSV → 時間對齊 → 必要清洗 → 相關性分析 → Dashboard
```

## 核心規則

- 原始 CSV 永不覆寫。
- 運轉判定只有 `elec_kw > 0`；不使用舊 P3 的推導門檻。
- 不內插、不使用穩態旗標，也不讀取舊 P3 的 clean／flags 產物。
- NaN、inf 與型別溢位哨兵不參與統計，其餘量測值原樣保留。
- 相關性不等於因果；目前不交付預測模型。
- 動態多元線性模型只作目標驅動的解釋型分析；不宣稱預測能力或因果效果。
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

# 5. 測試
uv run python -m unittest discover -s tests -v

# 6. 互動式 Dashboard
uv run streamlit run dashboard/app.py
```

每個批次入口的完整終端輸出會覆寫到 `outputs/logs/<入口名稱>.log`。

## 主要資料與輸出

| 路徑 | 說明 | 版控 |
|---|---|---|
| `raw/` | 真實 BMS CSV | 不進 Git |
| `data/raw_1min.parquet` | 只做時間對齊的寬表 | 不進 Git |
| `data/analysis_1min.parquet` | `machine` + 10 個分析變數；無內插 | 不進 Git |
| `artifacts/alignment_report.json` | 取樣間隔、網格與中斷統計 | 不進 Git |
| `artifacts/analysis_quality.json` | 篩選漏斗、缺值與一致性觀察 | 不進 Git |
| `outputs/tables/` | 各方法 CSV 與 45 列 verdict | 可重建，不進 Git |
| `outputs/figures/` | heatmap、lag、partial 等圖 | 可重建，不進 Git |
| `outputs/CORRELATION_REPORT.md` | 自動產生的中文主報告 | 進 Git |
| `outputs/TARGET_DRIVER_REPORT.md` | 預設目標模型的係數、診斷與限制 | 進 Git |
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
- Tagname 單位、說明與參考值；參考值不改變任何資料列

## 目前 Dashboard

- 只顯示「OLS 線性回歸」與「相關矩陣」兩個分頁。
- OLS 為單一 X、單一 Y，依實際 Tagname 名稱顯示 `Y = a × X + b` 原始單位算式。
- 預設分機台估計；散點可抽樣，但斜率、截距與模型摘要使用全部有效配對。
- Huber、LOWESS、Lag、Partial、MI、Verdict、資料品質及多元目標分析目前不在介面顯示。
- 有設定 threshold 的 X 會畫垂直虛線，Y 會畫水平虛線；運轉資料仍只以
  `elec_kw > 0` 篩選。

Dashboard 與批次分析共用 `src/analysis/`，不複製統計公式。
散點圖為效能可抽樣；「完整降頻資料」區塊採分頁顯示全部有效配對與時間桶品質欄位。
