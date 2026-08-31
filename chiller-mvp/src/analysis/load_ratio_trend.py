"""電功率負載率的定義式趨勢；此路徑刻意不擬合統計／機器學習模型。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .gam_trend import GamTrendSupport, prepare_parameter_trend_work
from .theory_check import classify_curve


@dataclass(frozen=True)
class PowerLoadRatioTrendResult:
    """由 ``load_ratio = elec_kw / reference_kw`` 直接換算的曲線。"""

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
    power_reference_kw: float
    formula: str
    source_label: str


def _power_reference_kw(cfg: dict) -> float:
    rule = cfg.get("preparation", {}).get("derived_features", {}).get(
        "load_ratio", {}
    )
    if rule.get("operation") != "divide_constant":
        raise ValueError("load_ratio 必須以 elec_kw 除以固定功率基準定義")
    reference = float(rule.get("constant", np.nan))
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("load_ratio 的固定功率基準必須大於 0")
    return reference


def _work(
    frame: pd.DataFrame,
    target: str,
    machine: str,
    cfg: dict,
    frequency: str | None,
) -> tuple[pd.DataFrame, str, float]:
    work, _, frequency = prepare_parameter_trend_work(
        frame,
        target,
        "load_ratio",
        machine,
        cfg,
        frequency,
        allow_power_load_ratio_identity=True,
    )
    reference = _power_reference_kw(cfg)
    work = work.copy()
    # 重新依彙整後功率計算，避免來源欄位或浮點誤差破壞確定性定義。
    work["load_ratio"] = work["elec_kw"] / reference
    work = work.replace([np.inf, -np.inf], np.nan).dropna()
    work = work[work["load_ratio"].gt(0)]
    return work, frequency, reference


def parameter_power_load_ratio_support(
    frame: pd.DataFrame,
    target: str,
    machine: str,
    cfg: dict,
    frequency: str | None = None,
) -> GamTrendSupport:
    """回傳公式曲線可選擇的製冷量 P05–P95。"""
    work, frequency, _ = _work(frame, target, machine, cfg, frequency)
    minimum = int(cfg["robustness"]["gam_trend"]["minimum_rows"])
    if len(work) < minimum:
        raise ValueError(
            f"有效資料只有 {len(work):,} 筆，負載率公式檢視至少需要 {minimum:,} 筆"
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
        raise ValueError("目前期間的製冷量範圍不足")
    return GamTrendSupport(
        frequency=frequency,
        load_low=low,
        load_high=high,
        load_median=median,
        n_rows=int(len(work)),
    )


def fit_power_load_ratio_trend(
    frame: pd.DataFrame,
    target: str,
    machine: str,
    fixed_load_kw: float,
    cfg: dict,
    frequency: str | None = None,
) -> PowerLoadRatioTrendResult:
    """依欄位定義直接換算 kW／COP，不建立 GAM 或 XGBoost。"""
    work, frequency, reference_kw = _work(
        frame, target, machine, cfg, frequency
    )
    minimum = int(cfg["robustness"]["gam_trend"]["minimum_rows"])
    if len(work) < minimum:
        raise ValueError(
            f"有效資料只有 {len(work):,} 筆，負載率公式檢視至少需要 {minimum:,} 筆"
        )
    load = str(cfg["robustness"]["load_control"])
    low_q, high_q = [
        float(value) for value in cfg["theory_check"]["gam"]["curve_quantiles"]
    ]
    load_low, load_high = [
        float(value) for value in work[load].quantile([low_q, high_q]).to_numpy()
    ]
    fixed_load_kw = float(fixed_load_kw)
    if not np.isfinite(fixed_load_kw) or not load_low <= fixed_load_kw <= load_high:
        raise ValueError(
            f"固定製冷量必須位於資料支撐 {load_low:.1f}–{load_high:.1f} kW"
        )

    panel = cfg["robustness"]["gam_trend"]
    support_view: pd.DataFrame | None = None
    support_half_width = np.nan
    minimum_support = int(panel.get("minimum_support_rows", 50))
    for candidate_width in panel.get(
        "support_load_half_widths_kw", [5.0, 10.0, 20.0]
    ):
        half_width = float(candidate_width)
        candidate = work[work[load].sub(fixed_load_kw).abs().le(half_width)]
        if len(candidate) >= minimum_support:
            support_view = candidate
            support_half_width = half_width
            break
    if support_view is None:
        raise ValueError(
            f"固定製冷量附近的負載率資料不足（至少 {minimum_support:,} 筆）"
        )

    predictor_low, predictor_high = [
        float(value)
        for value in support_view["load_ratio"]
        .quantile([low_q, high_q])
        .to_numpy()
    ]
    if (
        not np.isfinite(predictor_low)
        or predictor_low <= 0
        or predictor_high <= predictor_low
    ):
        raise ValueError("電功率負載率在目前條件下沒有足夠變動")

    points = int(cfg["theory_check"]["gam"]["grid_points"])
    grid = np.linspace(predictor_low, predictor_high, points)
    predicted_power = reference_kw * grid
    if target == "elec_kw":
        predicted = predicted_power
        formula = f"kW = {reference_kw:g} × 電功率負載率"
    elif target == "cop":
        predicted = fixed_load_kw / predicted_power
        formula = (
            f"COP = {fixed_load_kw:g} ÷ "
            f"({reference_kw:g} × 電功率負載率)"
        )
    else:
        raise ValueError(f"負載率公式檢視不支援目標 {target}")

    predictor_reference = float(
        np.clip(support_view["load_ratio"].median(), predictor_low, predictor_high)
    )
    reference_prediction = float(np.interp(predictor_reference, grid, predicted))
    curve = pd.DataFrame(
        {
            "parameter_value": grid,
            "predicted": predicted,
            "predicted_power": predicted_power,
            "delta_from_reference": predicted - reference_prediction,
        }
    )
    classification = classify_curve(
        grid, predicted, float(work[target].std(ddof=0)), cfg
    )
    net_change = float(predicted[-1] - predicted[0])
    average_slope = net_change / float(predictor_high - predictor_low)
    return PowerLoadRatioTrendResult(
        curve=curve,
        machine=str(machine),
        target=target,
        predictor="load_ratio",
        frequency=frequency,
        fixed_load_kw=fixed_load_kw,
        load_support_low=load_low,
        load_support_high=load_high,
        predictor_low=predictor_low,
        predictor_high=predictor_high,
        predictor_reference=predictor_reference,
        reference_prediction=reference_prediction,
        support_load_half_width_kw=float(support_half_width),
        support_rows=int(len(support_view)),
        average_slope=average_slope,
        net_change=net_change,
        trend=str(classification["trend"]),
        turning_point=float(classification.get("turning_point", np.nan)),
        n_rows=int(len(work)),
        power_reference_kw=reference_kw,
        formula=formula,
        source_label=f"elec_kw / {reference_kw:g}（公式定義，非模型）",
    )
