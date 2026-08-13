"""動態目標變數分析：多元 OLS、HAC、VIF、動態偏相關及分層穩定性。

本模組只讀取目前篩選、降頻後的資料，不做清洗、不套用 Tagname 參考值，也不宣稱
因果。每個模型群組內的所有係數都使用同一批 complete-case 資料列。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.preprocess.common import duration_seconds

from .collinear import collinearity_diagnostics
from .lag import segment_ids
from .nonlinear import pair_mutual_information
from .partial import partial_corr
from .prepare import MACHINE_COL

SUPPORTED_GROUPINGS = ("per_machine", "pooled")


@dataclass(frozen=True)
class TargetAnalysisResult:
    """Dashboard、批次輸出及未來 Grafana 共用的長表結果。"""

    coefficients: pd.DataFrame
    summaries: pd.DataFrame
    stability: pd.DataFrame
    warnings: tuple[str, ...]


def validate_target_selection(
    frame: pd.DataFrame,
    target: str,
    predictors: list[str],
    controls: list[str],
    grouping: str,
) -> None:
    """拒絕重複、角色衝突與不存在欄位，不替使用者猜測選項。"""
    if grouping not in SUPPORTED_GROUPINGS:
        raise ValueError(f"不支援的模型分組：{grouping}")
    if not predictors:
        raise ValueError("至少需要一個候選解釋變數")
    if len(predictors) != len(set(predictors)):
        raise ValueError("候選解釋變數不可重複")
    if len(controls) != len(set(controls)):
        raise ValueError("控制變數不可重複")
    if target in predictors or target in controls:
        raise ValueError("目標變數不可同時作為 X 或控制變數")
    overlap = sorted(set(predictors) & set(controls))
    if overlap:
        raise ValueError(f"X 與控制變數不可重複：{overlap}")
    requested = [MACHINE_COL, target, *predictors]
    requested.extend(control for control in controls if control != MACHINE_COL)
    missing = [column for column in requested if column not in frame.columns]
    if missing:
        raise ValueError(f"目標分析資料缺少欄位：{missing}")


def hac_maxlags(frequency: str, hours: int | float, n_rows: int) -> int:
    """把使用者選擇的時數轉成目前頻率的 lag 數，並限制在樣本內。"""
    if hours <= 0:
        raise ValueError("HAC 時間窗必須大於 0 小時")
    if n_rows < 2:
        return 0
    frequency_seconds = duration_seconds(frequency)
    requested = max(int(round(float(hours) * 3600.0 / frequency_seconds)), 1)
    return min(requested, n_rows - 1)


def reference_table(cfg: dict, variables: list[str]) -> pd.DataFrame:
    """回傳 Tagname 顯示資訊；沒有任何篩選或數值比較邏輯。"""
    metadata = cfg["variables"].get("metadata", {})
    rows = []
    for variable in variables:
        item = metadata.get(variable, {})
        rows.append(
            {
                "variable": variable,
                "source_item": item.get("source_item", "—"),
                "label": item.get("label", variable),
                "unit": item.get("unit", "—"),
                "category": item.get("category", "未分類"),
                "reference": item.get("reference", "—"),
                "reference_note": item.get("reference_note", ""),
                "mode": cfg["target_analysis"]["reference_limits_mode"],
            }
        )
    return pd.DataFrame(rows)


def _ordered_unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _residual_lag1(work: pd.DataFrame, residual: np.ndarray) -> float:
    if len(work) < 3:
        return float("nan")
    segments = segment_ids(work[[MACHINE_COL]])
    valid = (segments[:-1] >= 0) & (segments[:-1] == segments[1:])
    left, right = residual[:-1][valid], residual[1:][valid]
    if len(left) < 3 or left.std() == 0 or right.std() == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _complete_group(
    source: pd.DataFrame,
    target: str,
    predictors: list[str],
    controls: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    numeric_controls = [control for control in controls if control != MACHINE_COL]
    columns = _ordered_unique([MACHINE_COL, target, *predictors, *numeric_controls])
    work = source[columns].replace([np.inf, -np.inf], np.nan)
    work = work.dropna(subset=[target, *predictors, *numeric_controls])
    return work.sort_index(kind="stable"), numeric_controls


def _design_frames(
    work: pd.DataFrame,
    target: str,
    predictors: list[str],
    controls: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str], list[str]]:
    numeric_controls = [control for control in controls if control != MACHINE_COL]
    numeric_features = _ordered_unique([*predictors, *numeric_controls])
    raw = work[numeric_features].astype(float).copy()
    standardized = raw.copy()
    for name in numeric_features:
        scale = float(raw[name].std(ddof=0))
        standardized[name] = (
            (raw[name] - float(raw[name].mean())) / scale if scale > 0 else np.nan
        )

    dummy_names: list[str] = []
    if MACHINE_COL in controls and work[MACHINE_COL].nunique() > 1:
        dummies = pd.get_dummies(
            work[MACHINE_COL].astype("string"),
            prefix="mach",
            drop_first=True,
            dtype=float,
        )
        dummy_names = dummies.columns.tolist()
        raw = pd.concat([raw, dummies], axis=1)
        standardized = pd.concat([standardized, dummies], axis=1)

    target_values = work[target].astype(float)
    target_scale = float(target_values.std(ddof=0))
    standardized_target = (
        (target_values - float(target_values.mean())) / target_scale
        if target_scale > 0
        else pd.Series(np.nan, index=target_values.index)
    )
    return raw, standardized, standardized_target, numeric_controls, dummy_names


def _empty_summary(
    target: str,
    grouping: str,
    group: str,
    source_rows: int,
    n: int,
    predictors: list[str],
    controls: list[str],
    hac_hours: float,
    status: str,
) -> dict:
    return {
        "target": target,
        "grouping": grouping,
        "group": group,
        "source_rows": source_rows,
        "n": n,
        "dropped_missing": source_rows - n,
        "predictors": "+".join(predictors),
        "controls": "+".join(controls) if controls else "(none)",
        "hac_hours": hac_hours,
        "hac_maxlags": np.nan,
        "r_squared": np.nan,
        "adjusted_r_squared": np.nan,
        "mae": np.nan,
        "rmse": np.nan,
        "residual_lag1": np.nan,
        "condition_number": np.nan,
        "rank": np.nan,
        "feature_count": len(predictors) + len(controls),
        "status": status,
    }


def _fit_one_group(
    source: pd.DataFrame,
    target: str,
    predictors: list[str],
    controls: list[str],
    grouping: str,
    group: str,
    frequency: str,
    hac_hours: float,
    cfg: dict,
) -> tuple[list[dict], dict, list[str]]:
    warnings: list[str] = []
    effective_controls = list(controls)
    if grouping == "per_machine" and MACHINE_COL in effective_controls:
        effective_controls.remove(MACHINE_COL)

    work, _ = _complete_group(source, target, predictors, effective_controls)
    source_rows, n = len(source), len(work)
    minimum = int(cfg["target_analysis"]["minimum_rows"])
    required = max(minimum, len(predictors) + len(effective_controls) + 3)
    if n < required:
        status = "insufficient_rows"
        warnings.append(f"{group}: 共同完整列 {n} < {required}，未建立多元模型")
        return [], _empty_summary(
            target, grouping, group, source_rows, n, predictors,
            effective_controls, hac_hours, status
        ), warnings
    if work[target].nunique() < 2:
        status = "constant_target"
        warnings.append(f"{group}: 目標 {target} 沒有變異，未建立多元模型")
        return [], _empty_summary(
            target, grouping, group, source_rows, n, predictors,
            effective_controls, hac_hours, status
        ), warnings
    constant_predictors = [name for name in predictors if work[name].nunique() < 2]
    if constant_predictors:
        status = "constant_predictor"
        warnings.append(f"{group}: X 沒有變異 {constant_predictors}，未建立多元模型")
        return [], _empty_summary(
            target, grouping, group, source_rows, n, predictors,
            effective_controls, hac_hours, status
        ), warnings
    constant_controls = [
        name
        for name in effective_controls
        if name != MACHINE_COL and work[name].nunique() < 2
    ]
    if constant_controls:
        status = "constant_control"
        warnings.append(f"{group}: 控制變數沒有變異 {constant_controls}，未建立多元模型")
        return [], _empty_summary(
            target, grouping, group, source_rows, n, predictors,
            effective_controls, hac_hours, status
        ), warnings

    raw, standardized, standardized_target, numeric_controls, dummy_names = (
        _design_frames(work, target, predictors, effective_controls)
    )
    if not np.isfinite(standardized[predictors].to_numpy(float)).all():
        status = "constant_predictor"
        warnings.append(f"{group}: 標準化後存在無效 X，未建立多元模型")
        return [], _empty_summary(
            target, grouping, group, source_rows, n, predictors,
            effective_controls, hac_hours, status
        ), warnings

    raw_design = sm.add_constant(raw, has_constant="add")
    standard_design = sm.add_constant(standardized, has_constant="add")
    raw_fit = sm.OLS(work[target].astype(float), raw_design).fit()
    maxlags = hac_maxlags(frequency, hac_hours, n)
    standard_fit = sm.OLS(standardized_target, standard_design).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": maxlags, "use_correction": True},
    )

    collinearity = collinearity_diagnostics(raw, raw.columns.tolist(), cfg)
    vif_by_name = collinearity.table.set_index("variable")
    if collinearity.rank < len(raw.columns):
        warnings.append(
            f"{group}: 設計矩陣 rank {collinearity.rank}/{len(raw.columns)}，係數不可唯一辨識"
        )
    high_vif = vif_by_name[vif_by_name["display_high"]].index.tolist()
    if high_vif:
        warnings.append(f"{group}: 高 VIF 僅警告、不自動刪欄：{high_vif}")

    confidence = float(cfg["target_analysis"]["confidence"])
    alpha = 1.0 - confidence
    intervals = standard_fit.conf_int(alpha=alpha)
    partial_frame = pd.concat([work, raw[dummy_names]], axis=1)
    metadata = cfg["variables"].get("metadata", {})
    coefficient_rows: list[dict] = []
    for predictor in predictors:
        other_predictors = [name for name in predictors if name != predictor]
        actual_partial_controls = _ordered_unique(
            [*other_predictors, *numeric_controls, *dummy_names]
        )
        partial_r, partial_n, _ = partial_corr(
            partial_frame, predictor, target, actual_partial_controls
        )
        display_partial_controls = _ordered_unique(
            [*other_predictors, *numeric_controls]
            + ([MACHINE_COL] if dummy_names else [])
        )
        _, _, mutual_information, _ = pair_mutual_information(
            work, predictor, target, cfg
        )
        lower, upper = intervals.loc[predictor]
        item = metadata.get(predictor, {})
        vif = float(vif_by_name.loc[predictor, "vif"])
        coefficient_rows.append(
            {
                "target": target,
                "predictor": predictor,
                "label": item.get("label", predictor),
                "unit": item.get("unit", "—"),
                "category": item.get("category", "未分類"),
                "grouping": grouping,
                "group": group,
                "n": n,
                "raw_coefficient": float(raw_fit.params[predictor]),
                "standardized_coefficient": float(standard_fit.params[predictor]),
                "hac_standard_error": float(standard_fit.bse[predictor]),
                "hac_ci_low": float(lower),
                "hac_ci_high": float(upper),
                "hac_pvalue": float(standard_fit.pvalues[predictor]),
                "ci_crosses_zero": bool(lower <= 0 <= upper),
                "vif": vif,
                "vif_high": bool(vif_by_name.loc[predictor, "display_high"]),
                "spearman_r": float(work[predictor].corr(work[target], method="spearman")),
                "partial_r": partial_r,
                "partial_n": partial_n,
                "partial_controls": "+".join(display_partial_controls)
                if display_partial_controls
                else "(none)",
                "mutual_information": mutual_information,
                "reference": item.get("reference", "—"),
                "status": "ok",
            }
        )

    fitted = raw_fit.fittedvalues.to_numpy(float)
    actual = work[target].to_numpy(float)
    residual = actual - fitted
    summary = {
        "target": target,
        "grouping": grouping,
        "group": group,
        "source_rows": source_rows,
        "n": n,
        "dropped_missing": source_rows - n,
        "predictors": "+".join(predictors),
        "controls": "+".join(effective_controls) if effective_controls else "(none)",
        "hac_hours": hac_hours,
        "hac_maxlags": maxlags,
        "r_squared": float(raw_fit.rsquared),
        "adjusted_r_squared": float(raw_fit.rsquared_adj),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "residual_lag1": _residual_lag1(work, residual),
        "condition_number": float(collinearity.condition_number),
        "rank": int(collinearity.rank),
        "feature_count": len(raw.columns),
        "status": "ok",
    }
    return coefficient_rows, summary, warnings


def _standardized_stratum_rows(
    source: pd.DataFrame,
    target: str,
    predictors: list[str],
    controls: list[str],
    stratum_type: str,
    stratum: str,
    cfg: dict,
) -> list[dict]:
    effective_controls = [control for control in controls if control != MACHINE_COL]
    work, numeric_controls = _complete_group(
        source, target, predictors, effective_controls
    )
    minimum = int(cfg["target_analysis"]["minimum_rows"])
    features = _ordered_unique([*predictors, *numeric_controls])
    status = "ok"
    coefficients = {predictor: np.nan for predictor in predictors}
    if len(work) < max(minimum, len(features) + 3):
        status = "insufficient_rows"
    elif work[target].nunique() < 2 or any(
        work[predictor].nunique() < 2 for predictor in predictors
    ):
        status = "constant"
    else:
        x = work[features].astype(float)
        x = (x - x.mean()) / x.std(ddof=0)
        y = work[target].astype(float)
        y = (y - y.mean()) / y.std(ddof=0)
        design = np.column_stack([np.ones(len(x)), x.to_numpy(float)])
        beta, *_ = np.linalg.lstsq(design, y.to_numpy(float), rcond=None)
        coefficients = {
            predictor: float(beta[1 + features.index(predictor)])
            for predictor in predictors
        }
    epsilon = float(cfg["target_analysis"]["stability_sign_epsilon"])
    return [
        {
            "target": target,
            "predictor": predictor,
            "stratum_type": stratum_type,
            "stratum": stratum,
            "n": len(work),
            "standardized_coefficient": coefficients[predictor],
            "sign": 0
            if not np.isfinite(coefficients[predictor])
            or abs(coefficients[predictor]) < epsilon
            else (1 if coefficients[predictor] > 0 else -1),
            "status": status,
        }
        for predictor in predictors
    ]


def _stability_table(
    source: pd.DataFrame,
    target: str,
    predictors: list[str],
    controls: list[str],
    cfg: dict,
) -> pd.DataFrame:
    rows: list[dict] = []
    for machine, group in source.groupby(MACHINE_COL, observed=True, sort=True):
        rows.extend(
            _standardized_stratum_rows(
                group, target, predictors, controls, "machine", str(machine), cfg
            )
        )
        periods = pd.DatetimeIndex(group.index).to_period("M").astype(str)
        for month, month_group in group.groupby(periods, observed=True, sort=True):
            rows.extend(
                _standardized_stratum_rows(
                    month_group,
                    target,
                    predictors,
                    controls,
                    "machine_month",
                    f"{machine}|{month}",
                    cfg,
                )
            )
    return pd.DataFrame(rows)


def _stability_summary(stability: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    rows = []
    for predictor in predictors:
        subset = stability[stability["predictor"] == predictor]
        signs_by_type = {}
        for stratum_type in ("machine", "machine_month"):
            signs = set(
                subset.loc[
                    (subset["stratum_type"] == stratum_type)
                    & subset["status"].eq("ok")
                    & subset["sign"].ne(0),
                    "sign",
                ].astype(int)
            )
            signs_by_type[stratum_type] = signs
        all_signs = signs_by_type["machine"] | signs_by_type["machine_month"]
        if not all_signs:
            label = "接近零或資料不足"
        elif len(all_signs) > 1:
            label = "方向不穩定"
        else:
            label = "方向一致"
        rows.append(
            {
                "predictor": predictor,
                "machine_sign_stable": len(signs_by_type["machine"]) <= 1,
                "month_sign_stable": len(signs_by_type["machine_month"]) <= 1,
                "stability": label,
            }
        )
    return pd.DataFrame(rows)


def _selection_warnings(
    frame: pd.DataFrame,
    target: str,
    predictors: list[str],
    controls: list[str],
    grouping: str,
    cfg: dict,
) -> list[str]:
    warnings: list[str] = []
    if grouping == "pooled" and frame[MACHINE_COL].nunique() > 1:
        if MACHINE_COL not in controls:
            warnings.append("合併模型未控制 machine，可能混入機台基準與季節差異")
    possible = set(cfg["target_analysis"].get("possible_thermal_measurements", []))
    selected_possible = sorted(possible & set(predictors))
    if target == "thermal_kw" and selected_possible:
        warnings.append(
            "thermal_kw 來源公式未知；"
            f"{selected_possible} 可能與製冷量量測或計算定義相關，高關聯不可直接視為外部驅動"
        )
    metadata = cfg["variables"].get("metadata", {})
    conflicted = [
        variable
        for variable in [target, *predictors, *controls]
        if variable != MACHINE_COL and metadata.get(variable, {}).get("reference_note")
    ]
    if conflicted:
        warnings.append(
            f"{_ordered_unique(conflicted)} 的 Tagname 單位／參考值未驗證；"
            "只保留原文顯示，不作比較或篩選"
        )
    return warnings


def fit_target_analysis(
    frame: pd.DataFrame,
    target: str,
    predictors: list[str],
    controls: list[str],
    grouping: str,
    frequency: str,
    hac_hours: int | float,
    cfg: dict,
) -> TargetAnalysisResult:
    """依動態選項建立完整多元分析；所有點估計使用未抽樣資料。"""
    predictors = _ordered_unique(list(predictors))
    controls = _ordered_unique(list(controls))
    validate_target_selection(frame, target, predictors, controls, grouping)
    source = frame.sort_index(kind="stable")
    warnings = _selection_warnings(
        source, target, predictors, controls, grouping, cfg
    )
    groups = (
        list(source.groupby(MACHINE_COL, observed=True, sort=True))
        if grouping == "per_machine"
        else [("pooled", source)]
    )
    coefficient_rows: list[dict] = []
    summaries: list[dict] = []
    for group_name, group_frame in groups:
        rows, summary, group_warnings = _fit_one_group(
            group_frame,
            target,
            predictors,
            controls,
            grouping,
            str(group_name),
            frequency,
            float(hac_hours),
            cfg,
        )
        coefficient_rows.extend(rows)
        summaries.append(summary)
        warnings.extend(group_warnings)

    coefficients = pd.DataFrame(coefficient_rows)
    summary_table = pd.DataFrame(summaries)
    stability = _stability_table(source, target, predictors, controls, cfg)
    if not coefficients.empty:
        coefficients = coefficients.merge(
            _stability_summary(stability, predictors), on="predictor", how="left"
        ).sort_values(
            ["group", "standardized_coefficient"], ascending=[True, False]
        ).reset_index(drop=True)
    return TargetAnalysisResult(
        coefficients=coefficients,
        summaries=summary_table,
        stability=stability,
        warnings=tuple(dict.fromkeys(warnings)),
    )
