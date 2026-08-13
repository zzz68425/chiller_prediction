# 冰水主機 value 相關性分析報告

> 產生時間：2026-08-14T03:36:03
> 本報告描述統計關聯，不代表因果，也不提供預測模型。

## 1. 資料與清洗契約

- 分析資料：`data/analysis_1min.parquet`，305,195 列。
- 時間範圍：2026-01-01 00:00:00 ～ 2026-07-31 23:55:00。
- 機台列數：{'CH4': 251915, 'CH5': 53280}。
- 運轉判定只有 `elec_kw > 0`；停機列整台排除。
- 未內插，未套用溫度、壓力、COP、流量或穩態門檻。
- NaN／inf／型別溢位以缺值處理，各配對採 pairwise dropna。

## 2. 方法

主頻率為 **15min**，另掃描 1min～6h。分析包含 Pearson、Spearman、
lag、偏相關、cwrt×machine 分箱、Mutual Information、VIF、分層、有效樣本數與
stationary block bootstrap。Verdict 是上述結果的彙整，不參與清洗。

## 3. 主頻率的主要相關

| 配對 | n | Pearson | Spearman | 強度 |
|---|---|---|---|---|
| `cwst ~ cwrt` | 20,348 | +1.000 | +1.000 | strong |
| `cwst ~ h_p` | 20,348 | +0.993 | +0.994 | strong |
| `cwrt ~ h_p` | 20,348 | +0.992 | +0.992 | strong |
| `elec_kw ~ h_p` | 20,348 | +0.993 | +0.992 | strong |
| `elec_kw ~ cwst` | 20,348 | +0.983 | +0.985 | strong |
| `elec_kw ~ cwrt` | 20,348 | +0.981 | +0.983 | strong |
| `cwst ~ oa_t` | 20,348 | +0.875 | +0.884 | strong |
| `cwrt ~ oa_t` | 20,348 | +0.874 | +0.882 | strong |
| `elec_kw ~ oa_t` | 20,348 | +0.862 | +0.878 | strong |
| `h_p ~ oa_t` | 20,348 | +0.860 | +0.874 | strong |
| `elec_kw ~ l_p` | 20,348 | -0.764 | -0.720 | moderate |
| `h_p ~ l_p` | 20,348 | -0.760 | -0.715 | moderate |

## 4. Verdict 摘要

45 個配對的分類數量：`{'sign_unstable': 15, 'inconclusive': 11, 'robust': 6, 'scale_dependent': 6, 'negligible': 3, 'indirect': 2, 'lag_hidden': 2}`。只有 `robust` 可直接描述穩健正／反相關。

| 穩健配對 | 方向 | Spearman | 95% CI | Partial |
|---|---|---|---|---|
| `cwst ~ cwrt` | positive | +1.000 | [+1.000, +1.000] | +1.000 |
| `cwrt ~ h_p` | positive | +0.992 | [+0.989, +0.994] | +0.990 |
| `elec_kw ~ cwrt` | positive | +0.983 | [+0.975, +0.987] | +0.973 |
| `cwrt ~ oa_t` | positive | +0.882 | [+0.854, +0.903] | +0.841 |
| `flow ~ oa_t` | positive | +0.519 | [+0.469, +0.565] | +0.482 |
| `chst ~ chrt` | positive | +0.423 | [+0.347, +0.490] | +0.395 |

### 需要附帶限制的配對

| 配對 | Verdict | Spearman | Partial | 原因 |
|---|---|---|---|---|
| `elec_kw ~ thermal_kw` | lag_hidden | +0.536 | +0.262 | 同時刻關係弱，但落後修正後明顯增強 |
| `thermal_kw ~ chst` | lag_hidden | +0.142 | +0.103 | 同時刻關係弱，但落後修正後明顯增強 |
| `chrt ~ l_p` | indirect | +0.581 | +0.132 | 控制共變量後效果接近零 |
| `flow ~ l_p` | indirect | -0.166 | +0.022 | 控制共變量後效果接近零 |
| `thermal_kw ~ flow` | scale_dependent | +0.641 | +0.302 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ oa_t` | scale_dependent | +0.553 | +0.278 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ cwst` | scale_dependent | +0.510 | +0.348 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ cwrt` | scale_dependent | +0.505 | +0.187 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ h_p` | scale_dependent | +0.491 | +0.044 | 方向一致，但結果對時間尺度敏感 |
| `flow ~ chst` | scale_dependent | +0.371 | +0.280 | 方向一致，但結果對時間尺度敏感 |
| `flow ~ chrt` | sign_unstable | +0.071 | +0.339 | 分析方法或機台分層的方向不一致 |
| `elec_kw ~ chst` | sign_unstable | -0.236 | +0.410 | 分析方法或機台分層的方向不一致 |
| `chst ~ cwrt` | sign_unstable | -0.242 | -0.658 | 分析方法或機台分層的方向不一致 |
| `chst ~ cwst` | sign_unstable | -0.243 | +0.253 | 分析方法或機台分層的方向不一致 |
| `chst ~ h_p` | sign_unstable | -0.267 | +0.366 | 分析方法或機台分層的方向不一致 |
| `chrt ~ oa_t` | sign_unstable | -0.440 | +0.340 | 分析方法或機台分層的方向不一致 |
| `l_p ~ oa_t` | sign_unstable | -0.564 | +0.154 | 分析方法或機台分層的方向不一致 |
| `elec_kw ~ chrt` | sign_unstable | -0.585 | +0.459 | 分析方法或機台分層的方向不一致 |
| `chrt ~ cwst` | sign_unstable | -0.632 | +0.563 | 分析方法或機台分層的方向不一致 |
| `chrt ~ h_p` | sign_unstable | -0.638 | +0.130 | 分析方法或機台分層的方向不一致 |
| `chrt ~ cwrt` | sign_unstable | -0.639 | -0.570 | 分析方法或機台分層的方向不一致 |
| `cwrt ~ l_p` | sign_unstable | -0.671 | -0.677 | 分析方法或機台分層的方向不一致 |
| `cwst ~ l_p` | sign_unstable | -0.675 | -0.266 | 分析方法或機台分層的方向不一致 |
| `h_p ~ l_p` | sign_unstable | -0.715 | -0.656 | 分析方法或機台分層的方向不一致 |
| `elec_kw ~ l_p` | sign_unstable | -0.720 | -0.516 | 分析方法或機台分層的方向不一致 |

## 5. 共線性

標準化設計矩陣條件數為 **263.70**，
矩陣 rank 為 10/10。VIF 只作診斷，不自動刪欄。

| 變數 | VIF | 高 VIF 顯示 |
|---|---|---|
| `cwst` | 6,015.96 | 是 |
| `cwrt` | 5,172.80 | 是 |
| `h_p` | 380.36 | 是 |
| `elec_kw` | 157.74 | 是 |
| `oa_t` | 5.20 | 否 |
| `chrt` | 4.90 | 否 |
| `flow` | 4.67 | 否 |
| `l_p` | 4.03 | 否 |
| `chst` | 3.16 | 否 |
| `thermal_kw` | 2.00 | 否 |

高 VIF 代表同一批解釋變數可互相預測，若未來加入多元線性回歸，係數可能變號、
信賴區間膨脹或對樣本期間敏感；不能把高 VIF 直接當成刪除某個物理量的理由。

## 6. 資料限制

- 缺少 HPC 排程、冷卻水塔頻率、濕球溫度及完整系統輔機功率。
- 機台與季節可能重疊，因此合併結果必須搭配分機台／月份結果閱讀。
- 偏相關控制變數近乎共線時不具可辨識性，已由 `collinear_with_covar` 標示。
- Lag 峰值可能受到 BMS 塊狀寫入與量化影響，方向差距不足時不宣稱領先關係。
- 目前結果只適用於本批資料涵蓋的運轉區間。

## 7. 產出

- `outputs/tables/corr_pearson.csv`
- `outputs/tables/corr_spearman.csv`
- `outputs/tables/corr_pair_counts.csv`
- `outputs/tables/corr_pairs_by_freq.csv`
- `outputs/tables/corr_divergent.csv`
- `outputs/tables/lag_optimal.csv`
- `outputs/tables/lag_optimal_all_populations.csv`
- `outputs/tables/lag_curves.csv`
- `outputs/tables/partial_corr.csv`
- `outputs/tables/partial_matrix.csv`
- `outputs/tables/mutual_information.csv`
- `outputs/tables/vif.csv`
- `outputs/tables/collinearity_summary.csv`
- `outputs/tables/stratified_corr.csv`
- `outputs/tables/stratification_summary.csv`
- `outputs/tables/effective_sample_size.csv`
- `outputs/tables/bootstrap_ci.csv`
- `outputs/tables/verdict.csv`
- `outputs/tables/target_model_coefficients.csv`
- `outputs/tables/target_model_diagnostics.csv`
- `outputs/tables/target_model_stability.csv`
- `outputs/figures/heatmap_pearson.png`
- `outputs/figures/heatmap_spearman.png`
- `outputs/figures/clustermap.png`
- `outputs/figures/r_vs_timescale.png`
- `outputs/figures/lag_correlation.png`
- `outputs/figures/partial_vs_raw.png`
- `outputs/figures/mi_vs_linear.png`
- `outputs/figures/bootstrap_intervals.png`
- `outputs/figures/verdict_counts.png`

完整逐配對結果請看 `outputs/tables/verdict.csv`；互動篩選請啟動 Streamlit。
