# 冰水主機 value 相關性分析報告

> 產生時間：2026-08-18T14:18:33
> 本報告描述統計關聯，不代表因果，也不提供預測模型。

## 1. 資料與清洗契約

- 分析資料：`data/analysis_1min.parquet`，305,195 列。
- 時間範圍：2026-01-01 00:00:00 ～ 2026-07-31 23:55:00。
- 機台列數：{'CH4': 251915, 'CH5': 53280}。
- 運轉判定只有 `elec_kw > 0`；停機列整台排除。
- 未內插，未套用溫度、壓力、COP、流量或穩態門檻。
- NaN／inf／型別溢位以缺值處理，各配對採 pairwise dropna。
- 同機台、同分鐘衍生：`chw_delta_t = chrt - chst`、
  `cw_delta_t = cwst - cwrt`、`load_ratio = elec_kw / 118`（1.0 = 100%）。
- 冷媒衍生：`refrigerant_compression_ratio = h_p / l_p`、
  `refrigerant_pressure_delta = h_p - l_p`、
  `refrigerant_lift = cond_sat_t - evap_sat_t`；來源無效時不補值。

## 2. 方法

主頻率為 **15min**，另掃描 1min～6h。分析包含 Pearson、Spearman、
lag、偏相關、cwrt×machine 分箱、Mutual Information、VIF、分層、有效樣本數與
stationary block bootstrap。Verdict 是上述結果的彙整，不參與清洗。

## 3. 主頻率的主要相關

| 配對 | n | Pearson | Spearman | 強度 |
|---|---|---|---|---|
| `elec_kw ~ load_ratio` | 20,348 | +1.000 | +1.000 | strong |
| `h_p ~ cond_sat_t` | 20,348 | +0.999 | +1.000 | strong |
| `cwst ~ cwrt` | 20,348 | +1.000 | +1.000 | strong |
| `refrigerant_compression_ratio ~ refrigerant_lift` | 20,348 | +0.999 | +1.000 | strong |
| `refrigerant_pressure_delta ~ refrigerant_lift` | 20,348 | +0.999 | +0.999 | strong |
| `refrigerant_compression_ratio ~ refrigerant_pressure_delta` | 20,348 | +0.999 | +0.999 | strong |
| `h_p ~ refrigerant_pressure_delta` | 20,348 | +0.999 | +0.999 | strong |
| `refrigerant_pressure_delta ~ cond_sat_t` | 20,348 | +0.998 | +0.999 | strong |
| `cond_sat_t ~ refrigerant_lift` | 20,348 | +0.998 | +0.997 | strong |
| `h_p ~ refrigerant_lift` | 20,348 | +0.997 | +0.997 | strong |
| `h_p ~ refrigerant_compression_ratio` | 20,348 | +0.996 | +0.996 | strong |
| `refrigerant_compression_ratio ~ cond_sat_t` | 20,348 | +0.995 | +0.996 | strong |

## 4. Verdict 摘要

171 個配對的分類數量：`{'inconclusive': 69, 'sign_unstable': 43, 'scale_dependent': 20, 'robust': 15, 'indirect': 9, 'negligible': 9, 'lag_hidden': 6}`。只有 `robust` 可直接描述穩健正／反相關。

| 穩健配對 | 方向 | Spearman | 95% CI | Partial |
|---|---|---|---|---|
| `cwst ~ cwrt` | positive | +1.000 | [+1.000, +1.000] | +1.000 |
| `cwrt ~ cond_sat_t` | positive | +0.992 | [+0.989, +0.994] | +0.992 |
| `cwrt ~ h_p` | positive | +0.992 | [+0.989, +0.994] | +0.990 |
| `l_p ~ evap_sat_t` | positive | +0.990 | [+0.989, +0.991] | +0.984 |
| `cwrt ~ refrigerant_pressure_delta` | positive | +0.988 | [+0.983, +0.991] | +0.984 |
| `cwrt ~ refrigerant_lift` | positive | +0.985 | [+0.979, +0.988] | +0.983 |
| `cwrt ~ load_ratio` | positive | +0.983 | [+0.975, +0.987] | +0.973 |
| `elec_kw ~ cwrt` | positive | +0.983 | [+0.975, +0.987] | +0.973 |
| `cwrt ~ refrigerant_compression_ratio` | positive | +0.982 | [+0.975, +0.986] | +0.977 |
| `cwrt ~ cw_delta_t` | positive | +0.913 | [+0.890, +0.926] | +0.869 |
| `cwrt ~ oa_t` | positive | +0.882 | [+0.854, +0.903] | +0.841 |
| `flow ~ oa_t` | positive | +0.519 | [+0.469, +0.565] | +0.482 |
| `flow ~ cw_delta_t` | positive | +0.426 | [+0.355, +0.494] | +0.357 |
| `chst ~ chrt` | positive | +0.423 | [+0.347, +0.490] | +0.395 |
| `cop ~ cwrt` | negative | -0.949 | [-0.964, -0.927] | -0.656 |

### 需要附帶限制的配對

| 配對 | Verdict | Spearman | Partial | 原因 |
|---|---|---|---|---|
| `thermal_kw ~ load_ratio` | lag_hidden | +0.536 | +0.262 | 同時刻關係弱，但落後修正後明顯增強 |
| `elec_kw ~ thermal_kw` | lag_hidden | +0.536 | +0.262 | 同時刻關係弱，但落後修正後明顯增強 |
| `thermal_kw ~ chst` | lag_hidden | +0.142 | +0.103 | 同時刻關係弱，但落後修正後明顯增強 |
| `thermal_kw ~ chw_delta_t` | lag_hidden | +0.061 | +0.457 | 同時刻關係弱，但落後修正後明顯增強 |
| `chw_delta_t ~ load_ratio` | lag_hidden | -0.301 | +0.158 | 同時刻關係弱，但落後修正後明顯增強 |
| `elec_kw ~ chw_delta_t` | lag_hidden | -0.301 | +0.158 | 同時刻關係弱，但落後修正後明顯增強 |
| `cop ~ l_p` | indirect | +0.732 | +0.062 | 控制共變量後效果接近零 |
| `cop ~ evap_sat_t` | indirect | +0.731 | +0.063 | 控制共變量後效果接近零 |
| `chrt ~ evap_sat_t` | indirect | +0.582 | +0.133 | 控制共變量後效果接近零 |
| `chrt ~ l_p` | indirect | +0.581 | +0.132 | 控制共變量後效果接近零 |
| `flow ~ evap_sat_t` | indirect | -0.164 | +0.026 | 控制共變量後效果接近零 |
| `flow ~ l_p` | indirect | -0.166 | +0.022 | 控制共變量後效果接近零 |
| `chw_delta_t ~ cwrt` | indirect | -0.354 | -0.046 | 控制共變量後效果接近零 |
| `cop ~ oa_t` | indirect | -0.840 | -0.001 | 控制共變量後效果接近零 |
| `cop ~ cw_delta_t` | indirect | -0.907 | -0.082 | 控制共變量後效果接近零 |
| `thermal_kw ~ flow` | scale_dependent | +0.641 | +0.302 | 方向一致，但結果對時間尺度敏感 |
| `chrt ~ chw_delta_t` | scale_dependent | +0.577 | +0.720 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ cw_delta_t` | scale_dependent | +0.557 | +0.348 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ oa_t` | scale_dependent | +0.553 | +0.278 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ cwst` | scale_dependent | +0.510 | +0.348 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ cwrt` | scale_dependent | +0.505 | +0.187 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ cond_sat_t` | scale_dependent | +0.491 | +0.074 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ h_p` | scale_dependent | +0.491 | +0.044 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ refrigerant_pressure_delta` | scale_dependent | +0.484 | +0.010 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ refrigerant_lift` | scale_dependent | +0.480 | +0.012 | 方向一致，但結果對時間尺度敏感 |
| `thermal_kw ~ refrigerant_compression_ratio` | scale_dependent | +0.476 | -0.011 | 方向一致，但結果對時間尺度敏感 |
| `flow ~ chst` | scale_dependent | +0.371 | +0.280 | 方向一致，但結果對時間尺度敏感 |
| `chw_delta_t ~ l_p` | scale_dependent | +0.364 | +0.253 | 方向一致，但結果對時間尺度敏感 |
| `chw_delta_t ~ evap_sat_t` | scale_dependent | +0.363 | +0.253 | 方向一致，但結果對時間尺度敏感 |
| `chw_delta_t ~ cond_sat_t` | scale_dependent | -0.333 | -0.064 | 方向一致，但結果對時間尺度敏感 |
| `chw_delta_t ~ h_p` | scale_dependent | -0.333 | -0.144 | 方向一致，但結果對時間尺度敏感 |
| `chw_delta_t ~ refrigerant_pressure_delta` | scale_dependent | -0.335 | -0.192 | 方向一致，但結果對時間尺度敏感 |
| `chw_delta_t ~ refrigerant_lift` | scale_dependent | -0.335 | -0.158 | 方向一致，但結果對時間尺度敏感 |
| `chw_delta_t ~ cwst` | scale_dependent | -0.346 | +0.383 | 方向一致，但結果對時間尺度敏感 |
| `chst ~ chw_delta_t` | scale_dependent | -0.416 | -0.353 | 方向一致，但結果對時間尺度敏感 |
| `cop ~ chrt` | sign_unstable | +0.664 | -0.063 | 分析方法或機台分層的方向不一致 |
| `cop ~ chst` | sign_unstable | +0.361 | +0.004 | 分析方法或機台分層的方向不一致 |
| `flow ~ chrt` | sign_unstable | +0.071 | +0.339 | 分析方法或機台分層的方向不一致 |
| `flow ~ chw_delta_t` | sign_unstable | -0.165 | +0.134 | 分析方法或機台分層的方向不一致 |
| `chw_delta_t ~ oa_t` | sign_unstable | -0.178 | +0.313 | 分析方法或機台分層的方向不一致 |
| `chw_delta_t ~ cw_delta_t` | sign_unstable | -0.186 | +0.383 | 分析方法或機台分層的方向不一致 |
| `chst ~ cw_delta_t` | sign_unstable | -0.228 | +0.253 | 分析方法或機台分層的方向不一致 |
| `chst ~ load_ratio` | sign_unstable | -0.236 | +0.410 | 分析方法或機台分層的方向不一致 |
| `elec_kw ~ chst` | sign_unstable | -0.236 | +0.410 | 分析方法或機台分層的方向不一致 |
| `chst ~ cwrt` | sign_unstable | -0.242 | -0.658 | 分析方法或機台分層的方向不一致 |
| `chst ~ cwst` | sign_unstable | -0.243 | +0.253 | 分析方法或機台分層的方向不一致 |
| `chst ~ h_p` | sign_unstable | -0.267 | +0.366 | 分析方法或機台分層的方向不一致 |
| `chst ~ refrigerant_pressure_delta` | sign_unstable | -0.270 | +0.327 | 分析方法或機台分層的方向不一致 |
| `chst ~ refrigerant_compression_ratio` | sign_unstable | -0.275 | +0.309 | 分析方法或機台分層的方向不一致 |
| `chw_delta_t ~ refrigerant_compression_ratio` | sign_unstable | -0.334 | -0.223 | 分析方法或機台分層的方向不一致 |
| `thermal_kw ~ cop` | sign_unstable | -0.346 | +0.014 | 分析方法或機台分層的方向不一致 |
| `chrt ~ oa_t` | sign_unstable | -0.440 | +0.340 | 分析方法或機台分層的方向不一致 |
| `chrt ~ cw_delta_t` | sign_unstable | -0.465 | +0.563 | 分析方法或機台分層的方向不一致 |
| `evap_sat_t ~ oa_t` | sign_unstable | -0.564 | +0.155 | 分析方法或機台分層的方向不一致 |
| `l_p ~ oa_t` | sign_unstable | -0.564 | +0.154 | 分析方法或機台分層的方向不一致 |
| `chrt ~ load_ratio` | sign_unstable | -0.585 | +0.459 | 分析方法或機台分層的方向不一致 |
| `elec_kw ~ chrt` | sign_unstable | -0.585 | +0.459 | 分析方法或機台分層的方向不一致 |
| `chrt ~ cwst` | sign_unstable | -0.632 | +0.563 | 分析方法或機台分層的方向不一致 |
| `chrt ~ cond_sat_t` | sign_unstable | -0.638 | +0.132 | 分析方法或機台分層的方向不一致 |
| `chrt ~ h_p` | sign_unstable | -0.638 | +0.130 | 分析方法或機台分層的方向不一致 |
| `chrt ~ cwrt` | sign_unstable | -0.639 | -0.570 | 分析方法或機台分層的方向不一致 |
| `chrt ~ refrigerant_pressure_delta` | sign_unstable | -0.641 | +0.054 | 分析方法或機台分層的方向不一致 |
| `chrt ~ refrigerant_lift` | sign_unstable | -0.643 | +0.020 | 分析方法或機台分層的方向不一致 |
| `chrt ~ refrigerant_compression_ratio` | sign_unstable | -0.645 | +0.010 | 分析方法或機台分層的方向不一致 |
| `cwrt ~ evap_sat_t` | sign_unstable | -0.671 | -0.676 | 分析方法或機台分層的方向不一致 |
| `cwrt ~ l_p` | sign_unstable | -0.671 | -0.677 | 分析方法或機台分層的方向不一致 |
| `cwst ~ evap_sat_t` | sign_unstable | -0.675 | -0.265 | 分析方法或機台分層的方向不一致 |
| `cwst ~ l_p` | sign_unstable | -0.675 | -0.266 | 分析方法或機台分層的方向不一致 |
| `cw_delta_t ~ evap_sat_t` | sign_unstable | -0.700 | -0.265 | 分析方法或機台分層的方向不一致 |
| `cw_delta_t ~ l_p` | sign_unstable | -0.700 | -0.266 | 分析方法或機台分層的方向不一致 |
| `cond_sat_t ~ evap_sat_t` | sign_unstable | -0.715 | -0.671 | 分析方法或機台分層的方向不一致 |
| `h_p ~ evap_sat_t` | sign_unstable | -0.715 | -0.652 | 分析方法或機台分層的方向不一致 |
| `l_p ~ cond_sat_t` | sign_unstable | -0.715 | -0.675 | 分析方法或機台分層的方向不一致 |
| `h_p ~ l_p` | sign_unstable | -0.715 | -0.656 | 分析方法或機台分層的方向不一致 |
| `elec_kw ~ evap_sat_t` | sign_unstable | -0.719 | -0.513 | 分析方法或機台分層的方向不一致 |
| `evap_sat_t ~ load_ratio` | sign_unstable | -0.719 | -0.513 | 分析方法或機台分層的方向不一致 |
| `elec_kw ~ l_p` | sign_unstable | -0.720 | -0.516 | 分析方法或機台分層的方向不一致 |
| `l_p ~ load_ratio` | sign_unstable | -0.720 | -0.516 | 分析方法或機台分層的方向不一致 |

## 5. 共線性

標準化設計矩陣條件數為 **9,882,445,500,767,894.00**，
矩陣 rank 為 14/19。VIF 只作診斷，不自動刪欄。

| 變數 | VIF | 高 VIF 顯示 |
|---|---|---|
| `elec_kw` | ∞ | 是 |
| `chrt` | ∞ | 是 |
| `chst` | ∞ | 是 |
| `load_ratio` | ∞ | 是 |
| `refrigerant_pressure_delta` | ∞ | 是 |
| `chw_delta_t` | ∞ | 是 |
| `cwst` | ∞ | 是 |
| `cw_delta_t` | ∞ | 是 |
| `cwrt` | ∞ | 是 |
| `h_p` | ∞ | 是 |
| `l_p` | ∞ | 是 |
| `refrigerant_lift` | ∞ | 是 |
| `evap_sat_t` | ∞ | 是 |
| `cond_sat_t` | ∞ | 是 |
| `refrigerant_compression_ratio` | 8,870.72 | 是 |
| `oa_t` | 5.24 | 否 |
| `flow` | 4.82 | 否 |
| `thermal_kw` | 2.04 | 否 |
| `cop` | 1.97 | 否 |

高 VIF 代表同一批解釋變數可互相預測，若未來加入多元線性回歸，係數可能變號、
信賴區間膨脹或對樣本期間敏感；不能把高 VIF 直接當成刪除某個物理量的理由。

本資料包含多組精確恆等式：功率／負載率，以及原始兩欄／差值三元組。把同組的
全部成員放入設計矩陣時必然 rank deficient／VIF 無限大；這不代表資料毀損，
未來多元迴歸須依問題選擇原始量測或衍生量，不能把同一資訊重複放入模型。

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
