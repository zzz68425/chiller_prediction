"""係數穩健性檢驗與 Dashboard 三塊資料。

Dashboard 只顯示三塊：① 係數 ② 趨勢 ③ 參數建議。
規格曲線、滾動同號率與理論方向比對都在後台執行，結果不直接呈現，
只用來決定哪個參數可以出現在建議卡，以及信心標籤是高／中／低。

本模組不清洗資料、不使用 Tagname threshold 篩樣本，也不宣稱因果效果；
所有係數都只是「控制其他已選變數後的條件關聯」。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.preprocess.common import duration_seconds

from .prepare import MACHINE_COL, downsample

# 理論方向表允許的取值；optimum（∩）與 ambiguous（±）不能用符號比對判定。
DIRECTIONAL = ("up", "down")
NON_DIRECTIONAL = ("optimum", "ambiguous")

CONFIDENCE_HIGH = "high"
CONFIDENCE_MEDIUM = "medium"
CONFIDENCE_NONE = "none"


@dataclass(frozen=True)
class CoefficientBlock:
    """① 係數：偏好規格的原始單位係數、標準化 β 與實際算式。"""

    table: pd.DataFrame
    formula: str
    machine: str
    n_rows: int
    adjusted_r_squared: float
    target_mean: float
    load_mean: float


@dataclass(frozen=True)
class TrendBlock:
    """② 趨勢：滾動窗的標準化係數路徑與首末摘要。"""

    paths: pd.DataFrame
    summary: pd.DataFrame


@dataclass(frozen=True)
class SuggestionBlock:
    """③ 參數建議：只包含通過後台檢驗的參數，其餘標示原因但不給數字。"""

    cards: pd.DataFrame


@dataclass(frozen=True)
class RobustnessAudit:
    """後台檢驗明細；Dashboard 不顯示，供稽核與測試使用。"""

    spec_curve: pd.DataFrame
    rolling: pd.DataFrame
    variation: pd.DataFrame
    theory: pd.DataFrame
    target_quality: dict[str, object]


@dataclass(frozen=True)
class DashboardBlocks:
    coefficients: CoefficientBlock
    trend: TrendBlock
    suggestions: SuggestionBlock
    audit: RobustnessAudit
    warnings: tuple[str, ...]


def _settings(cfg: dict) -> dict:
    if "robustness" not in cfg:
        raise ValueError("analysis.yaml 缺少 robustness 設定")
    return cfg["robustness"]


def _label(cfg: dict, variable: str) -> str:
    item = cfg.get("variables", {}).get("metadata", {}).get(variable, {})
    return str(item.get("label", variable)).split("（")[0]


def _unit(cfg: dict, variable: str) -> str:
    item = cfg.get("variables", {}).get("metadata", {}).get(variable, {})
    unit = str(item.get("unit", "")).strip()
    return "" if unit in {"—", "#"} else unit


def theory_direction(cfg: dict, target: str, variable: str) -> dict | None:
    """回傳理論方向表的條目；沒有列出時回傳 None。"""
    entry = cfg.get("theory_directions", {}).get(target, {}).get(variable)
    return dict(entry) if isinstance(entry, dict) else None


def _theory_agrees(entry: dict | None, coefficient: float) -> bool | None:
    """符號一致回傳 True／False；∩ 與 ± 無法用符號判定，回傳 None。"""
    if entry is None:
        return None
    direction = str(entry.get("direction", ""))
    if direction not in DIRECTIONAL:
        return None
    if not np.isfinite(coefficient) or coefficient == 0.0:
        return None
    return (coefficient > 0) == (direction == "up")


def allowed_controls(cfg: dict, focal: str) -> list[str]:
    """候選池扣掉焦點變數本身與其下游欄位。"""
    settings = _settings(cfg)
    banned = set(settings.get("downstream", {}).get(focal, []))
    banned.add(focal)
    return [name for name in settings["candidate_pool"] if name not in banned]


def _seasonal_terms(index: pd.DatetimeIndex, harmonics: int) -> pd.DataFrame:
    """年週期諧波；可外推到訓練期沒看過的日期，不使用月份虛擬變數。"""
    day = np.asarray(index.dayofyear, dtype=float)
    columns = {}
    for order in range(1, harmonics + 1):
        angle = 2.0 * np.pi * order * day / 365.25
        columns[f"season_sin_{order}"] = np.sin(angle)
        columns[f"season_cos_{order}"] = np.cos(angle)
    return pd.DataFrame(columns, index=index)


def _design(frame: pd.DataFrame, columns: list[str], season: int) -> pd.DataFrame:
    design = frame[columns].astype(float)
    if season > 0:
        design = pd.concat([design, _seasonal_terms(frame.index, season)], axis=1)
    return design


def _hac_maxlags(frequency: str, hours: float, n_rows: int) -> int:
    requested = max(int(round(hours * 3600.0 / duration_seconds(frequency))), 1)
    return min(requested, max(n_rows - 1, 0))


def _fit(
    frame: pd.DataFrame,
    target: str,
    columns: list[str],
    season: int,
    frequency: str | None,
    hac_hours: float | None,
    confidence: float,
) -> tuple[dict[str, float], dict[str, tuple[float, float]], float, float, int]:
    """回傳原始係數、信賴區間、截距、adjusted R² 與列數。"""
    design = _design(frame, columns, season)
    response = frame[target].astype(float)
    fitted = sm.OLS(response, sm.add_constant(design, has_constant="add"))
    if frequency is not None and hac_hours:
        result = fitted.fit(
            cov_type="HAC",
            cov_kwds={
                "maxlags": _hac_maxlags(frequency, float(hac_hours), len(frame)),
                "use_correction": True,
            },
        )
    else:
        result = fitted.fit()
    intervals = result.conf_int(alpha=1.0 - confidence)
    params = {name: float(result.params[name]) for name in columns}
    bounds = {
        name: (float(intervals.loc[name][0]), float(intervals.loc[name][1]))
        for name in columns
    }
    return (
        params,
        bounds,
        float(result.params["const"]),
        float(result.rsquared_adj),
        int(result.nobs),
    )


def _scale(frame: pd.DataFrame, target: str, variable: str) -> float:
    spread = float(frame[target].std(ddof=0))
    if spread <= 0:
        return np.nan
    return float(frame[variable].std(ddof=0)) / spread


def _machine_views(
    frame: pd.DataFrame,
    variables: list[str],
    frequencies: list[str],
    cfg: dict,
) -> dict[tuple[str, str], pd.DataFrame]:
    """每台機台 × 每個頻率各降頻一次，供規格曲線重複使用。"""
    machines = sorted(frame[MACHINE_COL].astype(str).unique().tolist())
    views: dict[tuple[str, str], pd.DataFrame] = {}
    for machine in machines:
        subset = frame[frame[MACHINE_COL].astype(str) == machine]
        if subset.empty:
            continue
        for frequency in frequencies:
            data = downsample(subset, frequency, variables, [machine], cfg).data
            data = data[variables].replace([np.inf, -np.inf], np.nan).dropna()
            views[(machine, frequency)] = data
    return views


def run_spec_curve(
    frame: pd.DataFrame,
    target: str,
    cfg: dict,
) -> pd.DataFrame:
    """列舉所有合理規格，回報每個焦點變數的標準化係數分布與同號率。

    規格 ＝ 允許的控制變數子集 × 頻率 × 是否加季節諧波 × 機台。
    下游變數已由 :func:`allowed_controls` 排除，不進入控制組合。
    """
    settings = _settings(cfg)
    spec = settings["spec_curve"]
    load = str(settings["load_control"])
    pool = list(settings["candidate_pool"])
    variables = sorted({target, load, *pool})
    frequencies = [str(value) for value in spec["frequencies"]]
    seasons = [
        int(spec["season_harmonics"]) if bool(value) else 0
        for value in spec["season_options"]
    ]
    minimum = int(spec["minimum_rows"])
    maximum_controls = int(spec["max_controls"])
    confidence = float(settings["confidence"])
    hac_hours = float(settings["hac_hours"])

    views = _machine_views(frame, variables, frequencies, cfg)
    rows: list[dict[str, object]] = []
    for focal in pool:
        controls = allowed_controls(cfg, focal)
        subsets = [
            list(combo)
            for size in range(0, min(maximum_controls, len(controls)) + 1)
            for combo in itertools.combinations(controls, size)
        ]
        samples: list[float] = []
        raw_samples: list[float] = []
        significant: list[bool] = []
        for (machine, frequency), view in views.items():
            if len(view) < minimum or view[focal].std(ddof=0) <= 0:
                continue
            scale = _scale(view, target, focal)
            if not np.isfinite(scale):
                continue
            for subset in subsets:
                for season in seasons:
                    columns = [load, focal, *subset]
                    try:
                        params, bounds, _, _, _ = _fit(
                            view, target, columns, season, frequency, hac_hours, confidence
                        )
                    except (ValueError, np.linalg.LinAlgError):
                        continue
                    beta = params[focal] * scale
                    low, high = bounds[focal]
                    samples.append(beta)
                    # 原始單位一併保留：建議卡的效益區間必須含建模選擇造成的變異，
                    # 只用單一規格的信賴區間會低估不確定性。
                    raw_samples.append(params[focal])
                    significant.append(bool(np.sign(low) == np.sign(high)))
        if not samples:
            rows.append(
                {
                    "variable": focal,
                    "n_specs": 0,
                    "same_sign_share": np.nan,
                    "significant_same_sign_share": np.nan,
                    "median_beta": np.nan,
                    "p5_beta": np.nan,
                    "p95_beta": np.nan,
                    "median_raw": np.nan,
                    "p5_raw": np.nan,
                    "p95_raw": np.nan,
                }
            )
            continue
        values = np.asarray(samples, dtype=float)
        raw_values = np.asarray(raw_samples, dtype=float)
        flags = np.asarray(significant, dtype=bool)
        median = float(np.median(values))
        same = np.sign(values) == np.sign(median)
        rows.append(
            {
                "variable": focal,
                "n_specs": int(len(values)),
                "same_sign_share": float(np.mean(same)),
                "significant_same_sign_share": float(np.mean(same & flags)),
                "median_beta": median,
                "p5_beta": float(np.percentile(values, 5)),
                "p95_beta": float(np.percentile(values, 95)),
                "median_raw": float(np.median(raw_values)),
                "p5_raw": float(np.percentile(raw_values, 5)),
                "p95_raw": float(np.percentile(raw_values, 95)),
            }
        )
    return pd.DataFrame(rows)


def target_quality(frame: pd.DataFrame, target: str, cfg: dict) -> dict[str, object]:
    """統計目標欄的可疑值；只回報，不刪除任何資料列。"""
    limits = _settings(cfg).get("target_quality", {}).get(target)
    values = frame[target].replace([np.inf, -np.inf], np.nan).dropna()
    report: dict[str, object] = {
        "target": target,
        "n_rows": int(len(values)),
        "n_invalid": 0,
        "invalid_share": 0.0,
        "minimum": float(values.min()) if len(values) else np.nan,
        "maximum": float(values.max()) if len(values) else np.nan,
    }
    if not limits or values.empty:
        return report
    invalid = pd.Series(False, index=values.index)
    if "minimum_exclusive" in limits:
        invalid |= values <= float(limits["minimum_exclusive"])
    if "maximum" in limits:
        invalid |= values > float(limits["maximum"])
    report["n_invalid"] = int(invalid.sum())
    report["invalid_share"] = float(invalid.mean())
    return report


def fit_coefficient_block(
    view: pd.DataFrame,
    target: str,
    predictors: list[str],
    frequency: str,
    machine: str,
    cfg: dict,
) -> CoefficientBlock:
    """① 係數：單一偏好規格，輸出原始單位算式與標準化 β。"""
    settings = _settings(cfg)
    load = str(settings["load_control"])
    columns = list(dict.fromkeys([load, *predictors]))
    data = view[[target, *columns]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) <= len(columns) + 1:
        raise ValueError("有效列不足，無法估計係數")

    params, bounds, intercept, adjusted, n_rows = _fit(
        data,
        target,
        columns,
        0,
        frequency,
        float(settings["hac_hours"]),
        float(settings["confidence"]),
    )
    rows = []
    for name in columns:
        scale = _scale(data, target, name)
        low, high = bounds[name]
        rows.append(
            {
                "variable": name,
                "label": _label(cfg, name),
                "unit": _unit(cfg, name),
                "role": "load_control" if name == load else "predictor",
                "raw_coefficient": params[name],
                "standardized_coefficient": params[name] * scale,
                "ci_low": low,
                "ci_high": high,
                "ci_crosses_zero": bool(low <= 0 <= high),
            }
        )
    table = pd.DataFrame(rows)

    expression = f"{_label(cfg, target)} = {intercept:.6g}"
    for name in columns:
        value = params[name]
        sign = "+" if value >= 0 else "−"
        expression += f" {sign} {abs(value):.6g} × {_label(cfg, name)}"

    return CoefficientBlock(
        table=table,
        formula=expression,
        machine=machine,
        n_rows=n_rows,
        adjusted_r_squared=adjusted,
        target_mean=float(data[target].mean()),
        load_mean=float(data[load].mean()),
    )


def fit_trend_block(
    view: pd.DataFrame,
    target: str,
    predictors: list[str],
    frequency: str,
    cfg: dict,
) -> TrendBlock:
    """② 趨勢：滾動窗的標準化係數路徑。"""
    settings = _settings(cfg)
    rolling = settings["rolling"]
    load = str(settings["load_control"])
    columns = list(dict.fromkeys([load, *predictors]))
    data = view[[target, *columns]].replace([np.inf, -np.inf], np.nan).dropna()
    data = data.sort_index(kind="stable")
    if data.empty:
        raise ValueError("有效列不足，無法計算趨勢")

    window = pd.to_timedelta(int(rolling["window_days"]), unit="D")
    step = pd.to_timedelta(int(rolling["step_days"]), unit="D")
    minimum = int(rolling["minimum_rows"])
    confidence = float(settings["confidence"])
    hac_hours = float(settings["hac_hours"])

    records: list[dict[str, object]] = []
    start = data.index.min()
    last = data.index.max()
    while start + window <= last + step:
        stop = start + window
        chunk = data.loc[(data.index >= start) & (data.index < stop)]
        start = start + step
        if len(chunk) < minimum:
            continue
        constant = [name for name in columns if chunk[name].std(ddof=0) <= 0]
        if constant:
            continue
        try:
            params, bounds, _, _, _ = _fit(
                chunk, target, columns, 0, frequency, hac_hours, confidence
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
        for name in predictors:
            scale = _scale(chunk, target, name)
            low, high = bounds[name]
            records.append(
                {
                    "window_start": chunk.index.min(),
                    "window_end": chunk.index.max(),
                    "variable": name,
                    "label": _label(cfg, name),
                    "standardized_coefficient": params[name] * scale,
                    "ci_low": low * scale,
                    "ci_high": high * scale,
                    "n_rows": len(chunk),
                }
            )
    paths = pd.DataFrame(records)
    if paths.empty:
        return TrendBlock(paths=paths, summary=pd.DataFrame())

    summary_rows = []
    for name, group in paths.groupby("variable", sort=False):
        ordered = group.sort_values("window_start", kind="stable")
        values = ordered["standardized_coefficient"].to_numpy(float)
        median = float(np.median(values))
        summary_rows.append(
            {
                "variable": name,
                "label": _label(cfg, name),
                "n_windows": int(len(values)),
                "first": float(values[0]),
                "last": float(values[-1]),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "same_sign_share": float(np.mean(np.sign(values) == np.sign(median)))
                if median != 0
                else np.nan,
            }
        )
    return TrendBlock(paths=paths, summary=pd.DataFrame(summary_rows))


def relative_variation(view: pd.DataFrame, variable: str) -> float:
    """P1–P99 幅度除以中位數絕對值；用來判斷「資料期間有沒有調整過」。"""
    values = view[variable].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
    if len(values) < 10:
        return np.nan
    low, high = np.percentile(values, [1, 99])
    centre = abs(float(np.median(values)))
    if centre <= 0:
        return np.nan
    return float((high - low) / centre)


def _confidence(spec_share: float, rolling_share: float, cfg: dict) -> str:
    limits = _settings(cfg)["thresholds"]
    if not np.isfinite(spec_share) or not np.isfinite(rolling_share):
        return CONFIDENCE_NONE
    if spec_share >= float(limits["spec_high"]) and rolling_share >= float(
        limits["rolling_high"]
    ):
        return CONFIDENCE_HIGH
    if spec_share >= float(limits["spec_medium"]) and rolling_share >= float(
        limits["rolling_medium"]
    ):
        return CONFIDENCE_MEDIUM
    return CONFIDENCE_NONE


def build_suggestions(
    view: pd.DataFrame,
    target: str,
    coefficients: CoefficientBlock,
    spec_curve: pd.DataFrame,
    trend: TrendBlock,
    cfg: dict,
) -> tuple[SuggestionBlock, pd.DataFrame, pd.DataFrame]:
    """③ 參數建議：後台檢驗全部通過才給數字，否則只給一句話原因。"""
    settings = _settings(cfg)
    limits = settings["thresholds"]
    minimum_variation = float(limits["minimum_relative_variation"])
    target_rules = dict(settings.get("targets", {}).get(target, {}))
    target_confirmed = bool(target_rules.get("definition_confirmed", True))
    cop_conversion = bool(target_rules.get("cop_conversion", False))
    unconfirmed_reason = str(
        target_rules.get("unconfirmed_reason", "目標定義未確認，暫不提供建議")
    )
    spec_index = spec_curve.set_index("variable") if not spec_curve.empty else pd.DataFrame()
    trend_index = (
        trend.summary.set_index("variable") if not trend.summary.empty else pd.DataFrame()
    )
    coefficient_index = coefficients.table.set_index("variable")

    base_target = coefficients.target_mean
    base_load = coefficients.load_mean
    cards: list[dict[str, object]] = []
    variation_rows: list[dict[str, object]] = []
    theory_rows: list[dict[str, object]] = []

    for variable, entry in settings.get("suggestions", {}).items():
        step = float(entry["step"])
        share = float(spec_index.loc[variable, "same_sign_share"]) if variable in spec_index.index else np.nan
        rolling_share = (
            float(trend_index.loc[variable, "same_sign_share"])
            if variable in trend_index.index
            else np.nan
        )
        variation = relative_variation(view, variable) if variable in view.columns else np.nan
        variation_rows.append(
            {
                "variable": variable,
                "relative_variation": variation,
                "sufficient": bool(np.isfinite(variation) and variation >= minimum_variation),
            }
        )
        median_beta = (
            float(spec_index.loc[variable, "median_beta"]) if variable in spec_index.index else np.nan
        )
        theory = theory_direction(cfg, target, variable)
        agrees = _theory_agrees(theory, median_beta)
        theory_rows.append(
            {
                "variable": variable,
                "direction": None if theory is None else theory.get("direction"),
                "conditional": bool(theory.get("conditional", False)) if theory else False,
                "median_beta": median_beta,
                "agrees": agrees,
            }
        )

        card = {
            "variable": variable,
            "label": str(entry["label"]),
            "hint": str(entry.get("hint", "")),
            "step": step,
            "unit": _unit(cfg, variable),
            "confidence": CONFIDENCE_NONE,
            "available": False,
            "reason": "",
            "power_low_pct": np.nan,
            "power_high_pct": np.nan,
            "cop_before": np.nan,
            "cop_low": np.nan,
            "cop_high": np.nan,
        }

        if not target_confirmed:
            card["reason"] = unconfirmed_reason
            cards.append(card)
            continue
        if not np.isfinite(variation) or variation < minimum_variation:
            card["reason"] = "資料期間未曾調整過，無法評估效益"
            cards.append(card)
            continue
        if agrees is False:
            card["reason"] = "估計方向與熱力學理論不一致，暫不提供建議"
            cards.append(card)
            continue
        level = _confidence(share, rolling_share, cfg)
        if level == CONFIDENCE_NONE:
            card["reason"] = "不同分析設定下結果不一致，暫不提供建議"
            cards.append(card)
            continue

        # 效益區間取「單一規格的 HAC 信賴區間」與「規格曲線 P5–P95」的聯集。
        # 只用前者會低估不確定性：抽樣變異通常遠小於建模選擇造成的變異。
        endpoints = [
            float(coefficient_index.loc[variable, "ci_low"]),
            float(coefficient_index.loc[variable, "ci_high"]),
            float(coefficient_index.loc[variable, "raw_coefficient"]),
        ]
        if variable in spec_index.index:
            for column in ("p5_raw", "p95_raw"):
                value = float(spec_index.loc[variable, column])
                if np.isfinite(value):
                    endpoints.append(value)
        deltas = sorted(value * step for value in endpoints)
        low_delta, high_delta = deltas[0], deltas[-1]
        card.update(
            {
                "confidence": level,
                "available": True,
                "power_low_pct": low_delta / base_target * 100.0,
                "power_high_pct": high_delta / base_target * 100.0,
                "reason": "",
            }
        )
        # COP 換算只有在目標是功率時成立；目標本身是 COP 時，效益百分比就是 COP 變化。
        if cop_conversion:
            card.update(
                {
                    "cop_before": base_load / base_target,
                    "cop_low": base_load / (base_target + high_delta),
                    "cop_high": base_load / (base_target + low_delta),
                }
            )
        cards.append(card)

    return (
        SuggestionBlock(cards=pd.DataFrame(cards)),
        pd.DataFrame(variation_rows),
        pd.DataFrame(theory_rows),
    )


def fit_dashboard_blocks(
    frame: pd.DataFrame,
    target: str,
    predictors: list[str],
    frequency: str,
    machine: str,
    cfg: dict,
) -> DashboardBlocks:
    """一次算出 Dashboard 的三塊，並附後台檢驗明細。

    ``frame`` 為已篩選期間與機台的 1 分鐘分析資料；本函式自行降頻。
    """
    settings = _settings(cfg)
    load = str(settings["load_control"])
    predictors = [name for name in dict.fromkeys(predictors) if name != load]
    if not predictors:
        raise ValueError("至少需要一個解釋變數")
    if target == load:
        raise ValueError("分析目標不可與負載控制欄相同")

    variables = sorted({target, load, *predictors, *settings["candidate_pool"]})
    machines = sorted(frame[MACHINE_COL].astype(str).unique().tolist())
    if machine not in machines:
        raise ValueError(f"目前篩選結果沒有機台 {machine}")
    subset = frame[frame[MACHINE_COL].astype(str) == machine]
    view = downsample(subset, frequency, variables, [machine], cfg).data

    warnings: list[str] = [
        "係數為控制其他已選變數後的條件關聯，不等於因果效果。",
    ]
    # 目標欄的可疑值只統計與提示，不刪除；降頻平均會稀釋極端值，因此在
    # 降頻前的原始資料上檢查。
    quality = target_quality(subset, target, cfg)
    if int(quality["n_invalid"]) > 0:
        warnings.append(
            f"{_label(cfg, target)} 有 {int(quality['n_invalid']):,} 筆原始值超出合理範圍"
            f"（{float(quality['invalid_share']) * 100:.2f}%，最小 {float(quality['minimum']):.1f}、"
            f"最大 {float(quality['maximum']):.1f}）；資料照原樣保留，未刪除。"
        )
    target_rules = settings.get("targets", {}).get(target, {})
    if not bool(target_rules.get("definition_confirmed", True)):
        warnings.append(
            str(
                target_rules.get(
                    "unconfirmed_reason", "目標定義未確認，暫不提供建議"
                )
            )
        )

    coefficients = fit_coefficient_block(
        view, target, predictors, frequency, machine, cfg
    )
    trend = fit_trend_block(view, target, predictors, frequency, cfg)
    spec_curve = run_spec_curve(frame, target, cfg)
    suggestions, variation, theory = build_suggestions(
        view, target, coefficients, spec_curve, trend, cfg
    )
    if trend.paths.empty:
        warnings.append("目前期間不足以形成滾動窗，趨勢區塊沒有資料。")
    blocked = suggestions.cards[~suggestions.cards["available"]]
    if len(blocked) == len(suggestions.cards) and len(suggestions.cards) > 0:
        warnings.append("目前沒有任何參數通過檢驗，建議區塊只顯示原因。")

    rolling_table = trend.summary[["variable", "n_windows", "same_sign_share"]].copy() if not trend.summary.empty else pd.DataFrame(
        columns=["variable", "n_windows", "same_sign_share"]
    )
    return DashboardBlocks(
        coefficients=coefficients,
        trend=trend,
        suggestions=suggestions,
        audit=RobustnessAudit(
            spec_curve=spec_curve,
            rolling=rolling_table,
            variation=variation,
            theory=theory,
            target_quality=quality,
        ),
        warnings=tuple(dict.fromkeys(warnings)),
    )
