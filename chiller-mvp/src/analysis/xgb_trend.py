"""單機台、同製冷量的 XGBoost 條件趨勢模型。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from .gam_trend import GamTrendSupport, prepare_parameter_trend_work
from .model_validation import chronological_segments
from .theory_check import classify_curve


@dataclass(frozen=True)
class XgbTrendResult:
    """一條 XGBoost 條件趨勢曲線及其時間外驗證摘要。"""

    curve: pd.DataFrame
    machine: str
    target: str
    predictor: str
    frequency: str
    fixed_load_kw: float
    load_support_low: float
    load_support_high: float
    predictor_low: float
    predictor_high: float
    predictor_reference: float
    reference_prediction: float
    support_load_half_width_kw: float
    support_rows: int
    average_slope: float
    net_change: float
    trend: str
    turning_point: float
    n_rows: int
    train_rows: int
    validation_rows: int
    test_rows: int
    test_mae: float
    test_rmse: float
    test_r_squared: float
    test_extrapolation_share: float
    n_segments: int
    n_comparable_segments: int
    best_iteration: int
    validated: bool
    validation_message: str
    source_label: str


def _settings(cfg: dict) -> dict:
    settings = cfg.get("robustness", {}).get("xgb_trend", {})
    if not isinstance(settings, dict) or not settings:
        raise ValueError("analysis.yaml 缺少 robustness.xgb_trend 設定")
    return settings


def _fit_xgboost(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    validation_x: pd.DataFrame | None,
    validation_y: pd.Series | None,
    cfg: dict,
    n_estimators: int | None = None,
) -> Any:
    try:
        from xgboost import XGBRegressor
    except ImportError as error:  # pragma: no cover - dependency contract
        raise RuntimeError("缺少 xgboost，請先執行 uv sync") from error

    params = dict(cfg["model_validation"]["xgboost"])
    if n_estimators is not None:
        params["n_estimators"] = int(n_estimators)
        params.pop("early_stopping_rounds", None)
    model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        **params,
    )
    fit_kwargs: dict[str, object] = {"verbose": False}
    if validation_x is not None and validation_y is not None:
        fit_kwargs["eval_set"] = [(validation_x, validation_y)]
    model.fit(train_x, train_y, **fit_kwargs)
    return model


def _extrapolation_share(train_x: pd.DataFrame, test_x: pd.DataFrame) -> float:
    low, high = train_x.min(), train_x.max()
    outside = (test_x < low).any(axis=1) | (test_x > high).any(axis=1)
    return float(outside.mean()) if len(test_x) else np.nan


def _metric_values(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float, float]:
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    r_squared = (
        float(r2_score(actual, predicted))
        if len(actual) >= 2 and float(np.std(actual)) > 0
        else np.nan
    )
    return mae, rmse, r_squared


def parameter_xgb_support(
    frame: pd.DataFrame,
    target: str,
    predictor: str,
    machine: str,
    cfg: dict,
    frequency: str | None = None,
) -> GamTrendSupport:
    """確認時間切分可成立，並回傳最終全資料模型的固定負載範圍。"""
    settings = _settings(cfg)
    frequency = str(frequency or settings.get("frequency", "15min"))
    work, _, frequency = prepare_parameter_trend_work(
        frame, target, predictor, machine, cfg, frequency
    )
    minimum = int(settings["minimum_rows"])
    if len(work) < minimum:
        raise ValueError(f"有效資料只有 {len(work):,} 筆，XGBoost 至少需要 {minimum:,} 筆")
    segments, _ = chronological_segments(work, cfg)
    minimum_split = int(settings["minimum_rows_per_split"])
    if not any(
        all(len(split) >= minimum_split for split in (train, validation, test))
        for _, train, validation, test in segments
    ):
        raise ValueError(
            f"XGBoost 各時間切分至少需要 {minimum_split:,} 筆有效資料"
        )
    load = str(cfg["robustness"]["load_control"])
    low_q, high_q = [
        float(value) for value in cfg["theory_check"]["gam"]["curve_quantiles"]
    ]
    low, median, high = [
        float(value)
        for value in work[load].quantile([low_q, 0.5, high_q]).to_numpy()
    ]
    if not np.isfinite(low) or high <= low:
        raise ValueError("XGBoost 訓練期的製冷量範圍不足")
    return GamTrendSupport(
        frequency=frequency,
        load_low=low,
        load_high=high,
        load_median=median,
        n_rows=int(len(work)),
    )


def fit_parameter_xgb_trend(
    frame: pd.DataFrame,
    target: str,
    predictor: str,
    machine: str,
    fixed_load_kw: float,
    cfg: dict,
    frequency: str | None = None,
) -> XgbTrendResult:
    """建立 ``elec_kw = XGB(thermal_kw, predictor)`` 的固定負載曲線。

    畫 COP 時不直接訓練 COP，而以 ``fixed_load / predicted_elec_kw`` 換算，
    保證功率與 COP 的方向及定義一致。
    """
    settings = _settings(cfg)
    frequency = str(frequency or settings.get("frequency", "15min"))
    work, _, frequency = prepare_parameter_trend_work(
        frame, target, predictor, machine, cfg, frequency
    )
    minimum = int(settings["minimum_rows"])
    if len(work) < minimum:
        raise ValueError(f"有效資料只有 {len(work):,} 筆，XGBoost 至少需要 {minimum:,} 筆")
    load = str(cfg["robustness"]["load_control"])
    features = [load, predictor]
    low_q, high_q = [
        float(value) for value in cfg["theory_check"]["gam"]["curve_quantiles"]
    ]
    load_low, load_high = [
        float(value) for value in work[load].quantile([low_q, high_q]).to_numpy()
    ]
    fixed_load_kw = float(fixed_load_kw)
    if not np.isfinite(fixed_load_kw) or not load_low <= fixed_load_kw <= load_high:
        raise ValueError(
            f"固定製冷量必須位於 XGBoost 訓練支撐 {load_low:.1f}–{load_high:.1f} kW"
        )
    segments, applied_mode = chronological_segments(work, cfg)
    minimum_split = int(settings["minimum_rows_per_split"])
    segment_rows: list[dict[str, float | int | str | bool]] = []
    invalid_cop_prediction = False
    for segment_label, train, validation, test in segments:
        counts = [len(train), len(validation), len(test)]
        if any(count < minimum_split for count in counts):
            continue
        train_x = train[features].astype(float)
        validation_x = validation[features].astype(float)
        test_x = test[features].astype(float)
        train_y = train["elec_kw"].astype(float)
        validation_y = validation["elec_kw"].astype(float)
        if train_y.nunique() < 2 or any(
            train_x[name].nunique() < 2 for name in features
        ):
            continue
        selection_model = _fit_xgboost(
            train_x, train_y, validation_x, validation_y, cfg
        )
        test_power = np.asarray(selection_model.predict(test_x), dtype=float)
        if target == "cop":
            valid_test = np.isfinite(test_power) & (test_power > 0)
            invalid_cop_prediction |= not bool(valid_test.all())
            if not valid_test.any():
                continue
            actual = test.loc[valid_test, target].to_numpy(float)
            predicted = (
                test.loc[valid_test, load].to_numpy(float) / test_power[valid_test]
            )
        else:
            valid_test = np.isfinite(test_power)
            if not valid_test.any():
                continue
            actual = test.loc[valid_test, "elec_kw"].to_numpy(float)
            predicted = test_power[valid_test]
        mae, rmse, r_squared = _metric_values(actual, predicted)
        best = int(getattr(selection_model, "best_iteration", -1))
        segment_rows.append(
            {
                "segment": str(segment_label),
                "mae": mae,
                "rmse": rmse,
                "r_squared": r_squared,
                "extrapolation_share": _extrapolation_share(train_x, test_x),
                "best_iteration": best,
                "validation_rows": int(len(validation)),
                "test_rows": int(valid_test.sum()),
            }
        )
    if not segment_rows:
        raise ValueError("沒有任何 XGBoost 時間驗證段可以穩定建立模型")

    segment_metrics = pd.DataFrame(segment_rows)
    maximum_extrapolation = float(settings["maximum_test_extrapolation_share"])
    comparable = segment_metrics["extrapolation_share"].le(
        maximum_extrapolation
    ) & np.isfinite(segment_metrics["r_squared"])
    comparable_metrics = segment_metrics.loc[comparable]
    reported_metrics = (
        comparable_metrics if not comparable_metrics.empty else segment_metrics
    )
    test_mae = float(reported_metrics["mae"].median())
    test_rmse = float(reported_metrics["rmse"].median())
    test_r_squared = float(reported_metrics["r_squared"].median())
    extrapolation = float(segment_metrics["extrapolation_share"].median())
    reported_iterations = reported_metrics.loc[
        reported_metrics["best_iteration"].ge(0), "best_iteration"
    ]
    best_iteration = (
        int(reported_iterations.median())
        if not reported_iterations.empty
        else int(cfg["model_validation"]["xgboost"]["n_estimators"]) - 1
    )
    rounds = best_iteration + 1
    known = work
    known_x = known[features].astype(float)
    known_y = known["elec_kw"].astype(float)
    final_model = _fit_xgboost(
        known_x, known_y, None, None, cfg, n_estimators=max(rounds, 1)
    )

    gam_support = cfg["robustness"]["gam_trend"]
    support_view: pd.DataFrame | None = None
    support_half_width = np.nan
    minimum_support = int(gam_support.get("minimum_support_rows", 50))
    for candidate_half_width in gam_support.get(
        "support_load_half_widths_kw", [5.0, 10.0, 20.0]
    ):
        half_width = float(candidate_half_width)
        candidate = known[known[load].sub(fixed_load_kw).abs().le(half_width)]
        if len(candidate) >= minimum_support:
            support_view = candidate
            support_half_width = half_width
            break
    if support_view is None:
        raise ValueError(
            f"固定製冷量附近的 XGBoost 訓練資料不足（至少 {minimum_support:,} 筆）"
        )
    predictor_low, predictor_high = [
        float(value)
        for value in support_view[predictor].quantile([low_q, high_q]).to_numpy()
    ]
    predictor_low = max(predictor_low, float(known_x[predictor].min()))
    predictor_high = min(predictor_high, float(known_x[predictor].max()))
    if not np.isfinite(predictor_low) or predictor_high <= predictor_low:
        raise ValueError("所選負載附近的參數支撐不足，無法建立 XGBoost 曲線")

    points = int(cfg["theory_check"]["gam"]["grid_points"])
    grid = np.linspace(predictor_low, predictor_high, points)
    curve_x = pd.DataFrame(
        {load: np.full(points, fixed_load_kw, dtype=float), predictor: grid}
    )
    predicted_power = np.asarray(final_model.predict(curve_x), dtype=float)
    if not np.isfinite(predicted_power).all() or (predicted_power <= 0).any():
        raise ValueError("XGBoost 曲線出現非正或無效功率，已停止輸出")
    curve_prediction = (
        np.full(points, fixed_load_kw, dtype=float) / predicted_power
        if target == "cop"
        else predicted_power
    )
    reference = float(np.clip(support_view[predictor].median(), predictor_low, predictor_high))
    reference_prediction = float(np.interp(reference, grid, curve_prediction))
    curve = pd.DataFrame(
        {
            "parameter_value": grid,
            "predicted": curve_prediction,
            "predicted_power": predicted_power,
            "delta_from_reference": curve_prediction - reference_prediction,
        }
    )
    classification = classify_curve(
        grid, curve_prediction, float(work[target].std(ddof=0)), cfg
    )
    net_change = float(curve_prediction[-1] - curve_prediction[0])
    average_slope = net_change / float(predictor_high - predictor_low)

    reasons: list[str] = []
    minimum_r2 = float(settings["minimum_test_r_squared"])
    n_segments = int(len(segment_metrics))
    n_comparable = int(comparable.sum())
    minimum_comparable = min(
        int(settings["minimum_comparable_segments"]), n_segments
    )
    if n_comparable < minimum_comparable:
        reasons.append(
            f"可比較時間段只有 {n_comparable}/{n_segments}，至少需要 {minimum_comparable} 段"
        )
    if not np.isfinite(test_r_squared) or test_r_squared < minimum_r2:
        reasons.append(f"可比較段測試 R² 中位數 {test_r_squared:.3f} < {minimum_r2:.3f}")
    if target == "cop" and invalid_cop_prediction:
        reasons.append("部分測試列的預測功率非正，無法換算 COP")
    validated = not reasons
    validation_message = (
        f"時間外驗證通過（{applied_mode}，{n_comparable}/{n_segments} 段可比較，"
        f"R² 中位數 {test_r_squared:.3f}）"
        if validated
        else "；".join(reasons)
    )
    source_label = (
        "固定製冷量 / XGBoost 預測電功率"
        if target == "cop"
        else "XGBoost 預測電功率"
    )
    return XgbTrendResult(
        curve=curve,
        machine=str(machine),
        target=target,
        predictor=predictor,
        frequency=frequency,
        fixed_load_kw=fixed_load_kw,
        load_support_low=load_low,
        load_support_high=load_high,
        predictor_low=predictor_low,
        predictor_high=predictor_high,
        predictor_reference=reference,
        reference_prediction=reference_prediction,
        support_load_half_width_kw=float(support_half_width),
        support_rows=int(len(support_view)),
        average_slope=average_slope,
        net_change=net_change,
        trend=str(classification["trend"]),
        turning_point=float(classification.get("turning_point", np.nan)),
        n_rows=int(len(work)),
        train_rows=int(len(work)),
        validation_rows=int(segment_metrics["validation_rows"].sum()),
        test_rows=int(segment_metrics["test_rows"].sum()),
        test_mae=test_mae,
        test_rmse=test_rmse,
        test_r_squared=test_r_squared,
        test_extrapolation_share=extrapolation,
        n_segments=n_segments,
        n_comparable_segments=n_comparable,
        best_iteration=best_iteration,
        validated=validated,
        validation_message=validation_message,
        source_label=source_label,
    )
