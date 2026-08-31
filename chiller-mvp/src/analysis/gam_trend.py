"""參數看板用的單機台、同製冷量 GAM 趨勢曲線。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from .prepare import MACHINE_COL, downsample
from .robustness import candidate_pool, prepare_parameter_view
from .theory_check import classify_curve


@dataclass(frozen=True)
class GamTrendResult:
    """一條可直接呈現在看板上的固定製冷量 GAM 曲線。"""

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
    rows_fitted: int
    deviance_explained: float
    source_label: str


@dataclass(frozen=True)
class GamTrendSupport:
    """目前資料可安全選擇的固定製冷量範圍。"""

    frequency: str
    load_low: float
    load_high: float
    load_median: float
    n_rows: int


def _deviance_explained(result: object) -> float:
    null = float(getattr(result, "null_deviance", np.nan))
    deviance = float(getattr(result, "deviance", np.nan))
    if not np.isfinite(null) or null <= 0 or not np.isfinite(deviance):
        return np.nan
    return 1.0 - deviance / null


def _settings(cfg: dict) -> tuple[dict, dict]:
    panel = cfg.get("robustness", {}).get("gam_trend", {})
    gam = cfg.get("theory_check", {}).get("gam", {})
    if not isinstance(panel, dict) or not isinstance(gam, dict) or not gam:
        raise ValueError("analysis.yaml 缺少 robustness.gam_trend 或 theory_check.gam 設定")
    return panel, gam


def prepare_parameter_trend_work(
    frame: pd.DataFrame,
    target: str,
    predictor: str,
    machine: str,
    cfg: dict,
    frequency: str | None,
    allow_power_load_ratio_identity: bool = False,
) -> tuple[pd.DataFrame, dict[str, object], str]:
    """建立 GAM／XGBoost 共用的降頻、目標定義與 complete-case 資料。"""
    panel, _ = _settings(cfg)
    frequency = str(frequency or panel.get("frequency", "15min"))
    load = str(cfg["robustness"]["load_control"])
    identity_allowed = allow_power_load_ratio_identity and predictor == "load_ratio"
    if predictor not in candidate_pool(cfg, target) and not identity_allowed:
        raise ValueError("此參數不適合用來解釋目前目標")
    if MACHINE_COL not in frame.columns:
        raise ValueError("條件趨勢資料缺少 machine 欄位")
    subset = frame[frame[MACHINE_COL].astype(str).eq(str(machine))]
    if subset.empty:
        raise ValueError(f"目前資料沒有機台 {machine}")

    required = {target, predictor, load, "elec_kw"}
    missing = sorted(required - set(subset.columns))
    if missing:
        raise ValueError(f"條件趨勢資料缺少必要欄位：{missing}")
    raw_view = downsample(
        subset, frequency, sorted(required), [machine], cfg
    ).data
    view, quality = prepare_parameter_view(raw_view, target, cfg)
    model_columns = list(dict.fromkeys([target, load, predictor, "elec_kw"]))
    work = (
        view[model_columns]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .sort_index(kind="stable")
    )
    return work, quality, frequency


def parameter_gam_support(
    frame: pd.DataFrame,
    target: str,
    predictor: str,
    machine: str,
    cfg: dict,
    frequency: str | None = None,
) -> GamTrendSupport:
    """回傳與實際 GAM complete-case 完全一致的製冷量 P05–P95。"""
    _, gam = _settings(cfg)
    work, _, frequency = prepare_parameter_trend_work(
        frame, target, predictor, machine, cfg, frequency
    )
    if work.empty:
        raise ValueError("目前條件沒有可用的 GAM 資料")
    load = str(cfg["robustness"]["load_control"])
    low_q, high_q = [float(value) for value in gam["curve_quantiles"]]
    low, median, high = [
        float(value)
        for value in work[load].quantile([low_q, 0.5, high_q]).to_numpy()
    ]
    if not np.isfinite(low) or high <= low:
        raise ValueError("目前期間的製冷量範圍不足")
    return GamTrendSupport(
        frequency=frequency,
        load_low=low,
        load_high=high,
        load_median=median,
        n_rows=int(len(work)),
    )


def fit_parameter_gam_trend(
    frame: pd.DataFrame,
    target: str,
    predictor: str,
    machine: str,
    fixed_load_kw: float,
    cfg: dict,
    frequency: str | None = None,
) -> GamTrendResult:
    """估計 ``target ~ s(thermal_kw) + s(predictor)`` 並固定製冷量作圖。

    只使用單一機台；COP 與參數看板相同，於指定頻率彙整後才計算
    ``thermal_kw / elec_kw``。曲線只畫參數實際 P05–P95 支撐，不外推。
    """
    panel, gam = _settings(cfg)
    load = str(cfg["robustness"]["load_control"])
    work, quality, frequency = prepare_parameter_trend_work(
        frame, target, predictor, machine, cfg, frequency
    )
    minimum = int(panel.get("minimum_rows", cfg["theory_check"]["minimum_rows"]))
    if len(work) < minimum:
        raise ValueError(f"有效資料只有 {len(work):,} 筆，GAM 至少需要 {minimum:,} 筆")

    low_q, high_q = [float(value) for value in gam["curve_quantiles"]]
    load_low, load_high = [
        float(value) for value in work[load].quantile([low_q, high_q]).to_numpy()
    ]
    fixed_load_kw = float(fixed_load_kw)
    if not np.isfinite(fixed_load_kw) or not load_low <= fixed_load_kw <= load_high:
        raise ValueError(
            f"固定製冷量必須位於資料支撐 {load_low:.1f}–{load_high:.1f} kW"
        )
    support_view: pd.DataFrame | None = None
    support_half_width = np.nan
    minimum_support = int(panel.get("minimum_support_rows", 50))
    for candidate_half_width in panel.get(
        "support_load_half_widths_kw", [5.0, 10.0, 20.0]
    ):
        half_width = float(candidate_half_width)
        candidate = work[work[load].sub(fixed_load_kw).abs().le(half_width)]
        if len(candidate) >= minimum_support:
            support_view = candidate
            support_half_width = half_width
            break
    if support_view is None:
        raise ValueError(
            f"固定製冷量附近的資料不足（至少需要 {minimum_support:,} 筆）"
        )
    predictor_low, predictor_high = [
        float(value)
        for value in support_view[predictor].quantile([low_q, high_q]).to_numpy()
    ]
    if not np.isfinite(predictor_low) or predictor_high <= predictor_low:
        raise ValueError("此參數在目前期間沒有足夠變動，無法建立 GAM 曲線")

    maximum = int(gam["max_rows"])
    used = work
    if len(used) > maximum:
        used = used.sample(
            maximum, random_state=int(gam["random_state"])
        ).sort_index(kind="stable")
    degree = int(gam["spline_degree"])
    spline_df = [int(value) for value in gam["spline_df"]][:2]
    alpha = [float(value) for value in gam["alpha"]][:2]
    try:
        smoother = BSplines(
            used[[load, predictor]].to_numpy(float),
            df=spline_df,
            degree=[degree, degree],
        )
        exog = np.ones((len(used), 1), dtype=float)
        fitted = GLMGam(
            used[target].to_numpy(float),
            exog=exog,
            smoother=smoother,
            alpha=alpha,
        ).fit()

        points = int(gam["grid_points"])
        grid = np.linspace(predictor_low, predictor_high, points)
        exog_new = np.ones((points, 1), dtype=float)
        smooth_new = np.column_stack(
            [np.full(points, fixed_load_kw, dtype=float), grid]
        )
        prediction = fitted.get_prediction(
            exog=exog_new, exog_smooth=smooth_new
        ).summary_frame(alpha=0.05)
    except (PerfectSeparationError, ValueError, np.linalg.LinAlgError) as error:
        raise ValueError(
            "GAM 無法穩定估計；通常是參數變動太少或樣本組合過度共線"
        ) from error

    predicted = prediction["mean"].to_numpy(float)
    lower = prediction["mean_ci_lower"].to_numpy(float)
    upper = prediction["mean_ci_upper"].to_numpy(float)
    reference = float(support_view[predictor].median())
    reference = float(np.clip(reference, predictor_low, predictor_high))
    reference_prediction = float(np.interp(reference, grid, predicted))
    curve = pd.DataFrame(
        {
            "parameter_value": grid,
            "predicted": predicted,
            "ci95_low": lower,
            "ci95_high": upper,
            "delta_from_reference": predicted - reference_prediction,
        }
    )
    classification = classify_curve(
        grid, predicted, float(used[target].std(ddof=0)), cfg
    )
    net_change = float(predicted[-1] - predicted[0])
    average_slope = net_change / float(predictor_high - predictor_low)
    return GamTrendResult(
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
        rows_fitted=int(len(used)),
        deviance_explained=_deviance_explained(fitted),
        source_label=str(quality.get("source_label", target)),
    )
