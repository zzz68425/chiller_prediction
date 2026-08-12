"""把各分析方法合併成一列一配對的方向穩健性判定表。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sign(value: float, epsilon: float) -> int:
    if not np.isfinite(value) or abs(value) < epsilon:
        return 0
    return 1 if value > 0 else -1


def frequency_summary(by_frequency: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    epsilon = float(cfg["verdict"]["sign_eps"])
    rows = []
    for (x, y), group in by_frequency.groupby(["var_x", "var_y"], observed=True):
        values = group["spearman_r"].replace([np.inf, -np.inf], np.nan).dropna()
        signs = {_sign(float(value), epsilon) for value in values}
        signs.discard(0)
        rows.append(
            {
                "var_x": x,
                "var_y": y,
                "scale_spearman_min": float(values.min()) if len(values) else np.nan,
                "scale_spearman_max": float(values.max()) if len(values) else np.nan,
                "scale_range": float(values.max() - values.min()) if len(values) else np.nan,
                "frequency_sign_stable": bool(signs) and len(signs) == 1,
                "frequency_nonzero_signs": len(signs),
            }
        )
    return pd.DataFrame(rows)


def _merge(
    base: pd.DataFrame,
    lag: pd.DataFrame,
    partial: pd.DataFrame,
    mutual_information: pd.DataFrame,
    uncertainty: pd.DataFrame,
    effective_n: pd.DataFrame,
    strata: pd.DataFrame,
    scales: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["var_x", "var_y"]
    out = base.copy()
    out = out.merge(
        lag[
            keys
            + [
                "r_lag0",
                "best_lag_min",
                "lagged_r",
                "gain_ratio",
                "leader",
                "population",
                "direction_identifiable",
            ]
        ],
        on=keys,
        how="left",
    )
    out = out.merge(
        partial[
            keys
            + [
                "partial_r",
                "binned_r",
                "covars_used",
                "collinear_with_covar",
                "agree",
            ]
        ],
        on=keys,
        how="left",
    )
    out = out.merge(
        mutual_information[keys + ["mi_mean", "mi_rank_pct"]], on=keys, how="left"
    )
    out = out.merge(
        uncertainty[
            keys
            + [
                "pearson_ci_low",
                "pearson_ci_high",
                "spearman_ci_low",
                "spearman_ci_high",
                "ci_crosses_zero",
            ]
        ],
        on=keys,
        how="left",
    )
    out = out.merge(effective_n, on=keys, how="left")
    out = out.merge(strata, on=keys, how="left")
    out = out.merge(scales, on=keys, how="left")
    return out


def verdict_table(
    base: pd.DataFrame,
    lag: pd.DataFrame,
    partial: pd.DataFrame,
    mutual_information: pd.DataFrame,
    uncertainty: pd.DataFrame,
    effective_n: pd.DataFrame,
    strata: pd.DataFrame,
    scales: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    """依 SPEC.md §6.6 的固定順序產生 verdict。"""
    data = _merge(
        base,
        lag,
        partial,
        mutual_information,
        uncertainty,
        effective_n,
        strata,
        scales,
    )
    settings = cfg["verdict"]
    negligible = float(settings["negligible_abs"])
    indirect_limit = float(settings["indirect_partial_abs"])
    lag_ratio = float(settings["lag_gain_ratio"])
    lag_minimum = float(settings["lag_hidden_min_abs"])
    scale_limit = float(settings["scale_range_threshold"])
    epsilon = float(settings["sign_eps"])

    verdicts: list[str] = []
    reasons: list[str] = []
    directions: list[str] = []
    method_signs: list[str] = []

    for row in data.itertuples(index=False):
        signed_values = {
            "pearson": row.pearson_r,
            "spearman": row.spearman_r,
            "lag": row.lagged_r,
            "partial": row.partial_r,
            "binned": row.binned_r,
        }
        # 偏相關與控制欄共線時，不讓它主導符號判定。
        sign_candidates = {
            name: value
            for name, value in signed_values.items()
            if not (row.collinear_with_covar and name in {"partial", "binned"})
        }
        signs = {name: _sign(float(value), epsilon) for name, value in sign_candidates.items()}
        nonzero = {value for value in signs.values() if value != 0}
        method_signs.append(
            ";".join(f"{name}:{'+' if value > 0 else '-' if value < 0 else '0'}" for name, value in signs.items())
        )

        magnitudes = [abs(float(value)) for value in signed_values.values() if np.isfinite(value)]
        lag_hidden = (
            np.isfinite(row.r_lag0)
            and np.isfinite(row.lagged_r)
            and abs(row.r_lag0) < negligible
            and row.gain_ratio >= lag_ratio
            and abs(row.lagged_r) >= lag_minimum
        )
        all_negligible = bool(magnitudes) and max(magnitudes) < negligible
        machine_conflict = (
            getattr(row, "machine_strata", 0) >= 2
            and getattr(row, "machine_nonzero_signs", 0) > 1
        )
        sign_unstable = len(nonzero) > 1 or machine_conflict
        indirect = (
            abs(row.pearson_r) >= negligible
            and np.isfinite(row.partial_r)
            and abs(row.partial_r) < indirect_limit
            and not row.collinear_with_covar
        )
        nonlinear = abs(row.pearson_r) < negligible and row.mi_rank_pct >= 0.5
        scale_dependent = (
            bool(row.frequency_sign_stable)
            and np.isfinite(row.scale_range)
            and row.scale_range > scale_limit
        )
        robust = (
            len(nonzero) == 1
            and np.isfinite(row.partial_r)
            and abs(row.partial_r) >= negligible
            and not row.ci_crosses_zero
            and not row.collinear_with_covar
            and (getattr(row, "machine_strata", 0) < 2 or bool(row.machine_sign_stable))
        )

        if lag_hidden:
            verdict, reason = "lag_hidden", "同時刻關係弱，但落後修正後明顯增強"
        elif all_negligible:
            verdict, reason = "negligible", "所有有方向的效果量皆低於敘述門檻"
        elif sign_unstable:
            verdict, reason = "sign_unstable", "分析方法或機台分層的方向不一致"
        elif indirect:
            verdict, reason = "indirect", "控制共變量後效果接近零"
        elif nonlinear:
            verdict, reason = "nonlinear", "線性相關弱，但 Mutual Information 排名較高"
        elif scale_dependent:
            verdict, reason = "scale_dependent", "方向一致，但結果對時間尺度敏感"
        elif robust:
            verdict, reason = "robust", "方法、機台分層與 bootstrap 方向一致"
        else:
            verdict, reason = "inconclusive", "目前證據不足以歸入其他穩健類別"

        if verdict == "robust":
            direction = "positive" if row.spearman_r > 0 else "negative"
        elif verdict == "negligible":
            direction = "neutral"
        else:
            direction = "uncertain"
        verdicts.append(verdict)
        reasons.append(reason)
        directions.append(direction)

    data["method_signs"] = method_signs
    data["verdict"] = verdicts
    data["direction"] = directions
    data["reason_zh"] = reasons
    priority = {
        "robust": 0,
        "lag_hidden": 1,
        "indirect": 2,
        "nonlinear": 3,
        "scale_dependent": 4,
        "sign_unstable": 5,
        "inconclusive": 6,
        "negligible": 7,
    }
    data["_priority"] = data["verdict"].map(priority)
    return (
        data.sort_values(["_priority", "spearman_r"], ascending=[True, False], key=None)
        .drop(columns="_priority")
        .reset_index(drop=True)
    )
