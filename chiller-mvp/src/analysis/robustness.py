"""係數穩健性檢驗與 Dashboard 三塊資料。

Dashboard 只顯示三塊：① 係數 ② 趨勢 ③ 參數建議。每個參數分開估計，
以製冷量分箱固定效果及分箱內斜率控制負載；選單中的其他參數不會改變它的數字。

原始資料不被改寫；模型樣本只排除無正製冷量或無效目標值。所有係數都只是
「同製冷量下的條件關聯」，不宣稱因果效果。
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

# ① 的理論徽章。用 10 kW 主分箱估計的符號比對 theory_directions。
THEORY_MATCH = "符合理論"
THEORY_CONFLICT = "與理論相反"
THEORY_UNDETERMINED = "不判定"
THEORY_NON_DIRECTIONAL = "理論未定方向"

CONFIDENCE_HIGH = "high"
CONFIDENCE_MEDIUM = "medium"
CONFIDENCE_NONE = "none"


@dataclass(frozen=True)
class CoefficientBlock:
    """① 係數：主負載分箱估計、群聚穩健 CI 與分箱寬度敏感度。

    每個變數都有自己的 ``target ~ parameter + load-bin FE + within-bin load`` 模型，
    因此不能把各列係數拼成一條預測式；要預測請用「模型驗證」分頁。
    """

    table: pd.DataFrame
    machine: str
    n_rows: int
    n_specs_total: int
    target_mean: float
    load_mean: float
    # 每列 load/target 的中位數。目標是功率時就是 COP 的實際分布中心；
    # 目標是 COP 時這個比值沒有物理意義，也不會被讀取。
    load_to_target_median: float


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


def candidate_pool(cfg: dict, target: str | None = None) -> list[str]:
    """可檢驗的變數；扣掉目標本身與目標的下游欄位。

    目標的下游含有目標的資訊，當焦點或當控制變數都等於用結果解釋結果。
    """
    settings = _settings(cfg)
    banned = {settings["load_control"]}
    if target is not None:
        banned.add(target)
        banned.update(settings.get("target_downstream", {}).get(target, []))
    return [name for name in settings["candidate_pool"] if name not in banned]


def allowed_controls(
    cfg: dict, focal: str, target: str | None = None
) -> list[str]:
    """候選池扣掉焦點變數本身、其下游欄位，以及目標的下游欄位。"""
    settings = _settings(cfg)
    banned = set(settings.get("downstream", {}).get(focal, []))
    banned.add(focal)
    return [name for name in candidate_pool(cfg, target) if name not in banned]


def _identity_groups(cfg: dict) -> list[tuple[set[str], int]]:
    """沿用 model_validation 已定義的確定性恆等式家族。"""
    groups = cfg.get("model_validation", {}).get("exact_identity_groups", {})
    return [
        (set(rule["variables"]), int(rule["max_selected"]))
        for rule in groups.values()
    ]


def _violates_identity(columns: list[str], groups: list[tuple[set[str], int]]) -> bool:
    """同一家族選超過上限時會形成精確線性重複，該規格不成立。"""
    selected = set(columns)
    return any(len(selected & members) > maximum for members, maximum in groups)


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
    # 資料缺的欄位直接略過，不讓整張規格曲線因為單一欄位不存在而失敗。
    available = set(frame.columns)
    pool = [name for name in candidate_pool(cfg, target) if name in available]
    if target not in available or load not in available:
        raise ValueError(f"規格曲線需要 {target} 與 {load} 欄位")
    groups = _identity_groups(cfg)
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
        controls = [
            name
            for name in allowed_controls(cfg, focal, target)
            if name in available
        ]
        subsets = [
            list(combo)
            for size in range(0, min(maximum_controls, len(controls)) + 1)
            for combo in itertools.combinations(controls, size)
            if not _violates_identity([load, focal, *combo], groups)
        ]
        samples: list[float] = []
        raw_samples: list[float] = []
        significant: list[bool] = []
        # 每個規格的 HAC 區間端點；只取中位數規格那一個，代表「抽樣變異」。
        # 不能取全體極值：那是 N 個區間的最大值，會隨規格數膨脹，不是校準的區間。
        raw_bounds: list[tuple[float, float]] = []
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
                    raw_bounds.append((low, high))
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
                    "median_ci_low_raw": np.nan,
                    "median_ci_high_raw": np.nan,
                }
            )
            continue
        values = np.asarray(samples, dtype=float)
        raw_values = np.asarray(raw_samples, dtype=float)
        flags = np.asarray(significant, dtype=bool)
        median = float(np.median(values))
        # 代表規格＝原始單位係數最接近中位數的那一次擬合；它是真的跑過的模型，
        # 所以它的 HAC 區間可以直接引用。
        representative = int(np.argmin(np.abs(raw_values - np.median(raw_values))))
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
                "median_ci_low_raw": float(raw_bounds[representative][0]),
                "median_ci_high_raw": float(raw_bounds[representative][1]),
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


def prepare_parameter_view(
    view: pd.DataFrame, target: str, cfg: dict
) -> tuple[pd.DataFrame, dict[str, object]]:
    """建立參數看板專用資料，不改寫原始 BMS 資料。

    參數看板只研究有正製冷量的運轉點。COP 預設在使用者選定的時間頻率完成
    彙整後，以 ``thermal_kw / elec_kw`` 計算；這可避免平均分鐘 COP 與「平均
    製冷量 / 平均功率」不相等，也避開來源未確認的 BMS COP 極端值。
    """
    settings = _settings(cfg)
    load = str(settings["load_control"])
    rules = dict(settings.get("targets", {}).get(target, {}))
    source = str(rules.get("analysis_source", "observed"))
    required = {target, load}
    if source == "calculated_ratio":
        required.add("elec_kw")
    missing = sorted(required - set(view.columns))
    if missing:
        raise ValueError(f"參數看板缺少必要欄位：{missing}")

    work = view.copy()
    observed_quality = target_quality(work, target, cfg)
    load_values = pd.to_numeric(work[load], errors="coerce")
    invalid_load = ~np.isfinite(load_values.to_numpy(float)) | load_values.le(0)

    if source == "calculated_ratio":
        power = pd.to_numeric(work["elec_kw"], errors="coerce")
        work[target] = load_values / power.where(power.gt(0))
        source_label = f"{load} / elec_kw（彙整後計算）"
    elif source == "observed":
        work[target] = pd.to_numeric(work[target], errors="coerce")
        source_label = f"BMS {target}"
    else:
        raise ValueError(f"不支援的參數看板目標來源：{source}")

    values = pd.to_numeric(work[target], errors="coerce")
    invalid_target = ~np.isfinite(values.to_numpy(float))
    limits = settings.get("target_quality", {}).get(target, {})
    if "minimum_exclusive" in limits:
        invalid_target |= values.le(float(limits["minimum_exclusive"]))
    if "maximum" in limits:
        invalid_target |= values.gt(float(limits["maximum"]))
    keep = ~(invalid_load | invalid_target)
    prepared = work.loc[keep].copy()
    report: dict[str, object] = {
        "target": target,
        "analysis_source": source,
        "source_label": source_label,
        "rows_input": int(len(work)),
        "n_invalid_load": int(np.sum(invalid_load)),
        "n_invalid_target": int(np.sum(invalid_target & ~invalid_load)),
        "n_rows": int(np.sum(keep)),
        "invalid_share": float(np.mean(~keep)) if len(work) else 0.0,
        "observed_target_invalid": int(observed_quality.get("n_invalid", 0)),
    }
    return prepared, report


def _conditional_settings(cfg: dict) -> dict:
    settings = _settings(cfg).get("conditional_effect")
    if not isinstance(settings, dict):
        raise ValueError("analysis.yaml 缺少 robustness.conditional_effect 設定")
    return settings


def _fit_load_conditioned_single(
    frame: pd.DataFrame,
    target: str,
    predictor: str,
    cfg: dict,
    bin_width_kw: float,
    minimum_rows: int | None = None,
) -> dict[str, object]:
    """估計 ``target ~ predictor + 製冷量分箱 + 分箱內製冷量``。

    每個參數各自估計，避免選了其他高度共線參數後係數被重新分攤。標準誤以
    日期群聚，允許同一天內任意自相關與異質變異。
    """
    settings = _settings(cfg)
    conditional = _conditional_settings(cfg)
    load = str(settings["load_control"])
    confidence = float(settings["confidence"])
    minimum = int(
        conditional["minimum_rows"] if minimum_rows is None else minimum_rows
    )
    minimum_bins = int(conditional["minimum_load_bins"])
    minimum_per_bin = int(conditional["minimum_rows_per_load_bin"])
    minimum_within = float(conditional["minimum_within_load_variation_ratio"])
    base: dict[str, object] = {
        "variable": predictor,
        "load_bin_width_kw": float(bin_width_kw),
        "status": "unknown",
        "n_rows": 0,
        "n_load_bins": 0,
    }
    if predictor not in frame.columns:
        return {**base, "status": "missing_predictor"}

    work = (
        frame[[target, load, predictor]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .sort_index(kind="stable")
    )
    if work.empty:
        return {**base, "status": "no_complete_rows"}
    load_bin = np.floor(work[load] / float(bin_width_kw)).astype(int)
    counts = load_bin.value_counts()
    supported = counts[counts >= minimum_per_bin].index
    work = work.loc[load_bin.isin(supported)].copy()
    load_bin = np.floor(work[load] / float(bin_width_kw)).astype(int)
    base.update(n_rows=int(len(work)), n_load_bins=int(load_bin.nunique()))
    if len(work) < minimum:
        return {**base, "status": "too_few_rows"}
    if load_bin.nunique() < minimum_bins:
        return {**base, "status": "too_few_load_bins"}

    predictor_sd = float(work[predictor].std(ddof=0))
    target_sd = float(work[target].std(ddof=0))
    if predictor_sd <= 1e-12 or target_sd <= 1e-12:
        return {**base, "status": "zero_variance"}
    within = work[predictor] - work.groupby(load_bin)[predictor].transform("mean")
    within_ratio = float(within.std(ddof=0) / predictor_sd)
    base["within_load_variation_ratio"] = within_ratio
    if not np.isfinite(within_ratio) or within_ratio < minimum_within:
        return {**base, "status": "insufficient_within_load_variation"}

    design = pd.DataFrame(index=work.index)
    design["predictor_z"] = (
        work[predictor] - float(work[predictor].mean())
    ) / predictor_sd
    # 分箱固定效果控制非線性負載曲線；這一項再消除同一分箱內剩餘的線性負載差。
    design["load_within_bin"] = work[load] - work.groupby(load_bin)[load].transform(
        "mean"
    )
    dummies = pd.get_dummies(load_bin, prefix="load", drop_first=True, dtype=float)
    design = pd.concat([design, dummies], axis=1)
    design = sm.add_constant(design.astype(float), has_constant="add")
    model = sm.OLS(work[target].astype(float), design)
    clusters = pd.Series(work.index.normalize(), index=work.index)
    try:
        if clusters.nunique() > 1:
            fitted = model.fit(
                cov_type="cluster",
                cov_kwds={"groups": clusters, "use_correction": True},
            )
        else:
            fitted = model.fit(cov_type="HC3")
    except (ValueError, np.linalg.LinAlgError):
        return {**base, "status": "fit_failed"}

    interval = fitted.conf_int(alpha=1.0 - confidence).loc["predictor_z"]
    effect_per_sd = float(fitted.params["predictor_z"])
    raw = effect_per_sd / predictor_sd
    low_raw = float(interval.iloc[0]) / predictor_sd
    high_raw = float(interval.iloc[1]) / predictor_sd
    return {
        **base,
        "status": "ok",
        "n_clusters": int(clusters.nunique()),
        "predictor_sd": predictor_sd,
        "target_sd": target_sd,
        "effect_per_sd": effect_per_sd,
        "effect_per_unit": raw,
        "standardized_beta": effect_per_sd / target_sd,
        "ci_low_raw": low_raw,
        "ci_high_raw": high_raw,
        "ci_low_beta": float(interval.iloc[0]) / target_sd,
        "ci_high_beta": float(interval.iloc[1]) / target_sd,
        "p_value": float(fitted.pvalues["predictor_z"]),
        "r_squared": float(fitted.rsquared),
    }


def run_load_conditioned_effects(
    view: pd.DataFrame,
    target: str,
    predictors: list[str],
    cfg: dict,
) -> pd.DataFrame:
    """參數看板主估計；只改變製冷量分箱寬度做敏感度檢查。"""
    conditional = _conditional_settings(cfg)
    primary_width = float(conditional["primary_load_bin_width_kw"])
    widths = list(
        dict.fromkeys(
            [
                primary_width,
                *[
                    float(value)
                    for value in conditional.get(
                        "sensitivity_load_bin_widths_kw", []
                    )
                ],
            ]
        )
    )
    rows: list[dict[str, object]] = []
    for predictor in dict.fromkeys(predictors):
        fits = [
            _fit_load_conditioned_single(
                view, target, predictor, cfg, bin_width_kw=width
            )
            for width in widths
        ]
        primary = fits[0]
        successful = [fit for fit in fits if fit.get("status") == "ok"]
        if primary.get("status") != "ok":
            rows.append(
                {
                    "variable": predictor,
                    "status": str(primary.get("status")),
                    "n_specs": int(len(successful)),
                    "same_sign_share": np.nan,
                    "significant_same_sign_share": np.nan,
                    "median_beta": np.nan,
                    "p5_beta": np.nan,
                    "p95_beta": np.nan,
                    "median_raw": np.nan,
                    "p5_raw": np.nan,
                    "p95_raw": np.nan,
                    "median_ci_low_raw": np.nan,
                    "median_ci_high_raw": np.nan,
                    "n_rows": int(primary.get("n_rows", 0)),
                    "n_load_bins": int(primary.get("n_load_bins", 0)),
                    "within_load_variation_ratio": float(
                        primary.get("within_load_variation_ratio", np.nan)
                    ),
                    "primary_load_bin_width_kw": primary_width,
                }
            )
            continue

        raw_values = np.asarray(
            [float(fit["effect_per_unit"]) for fit in successful], dtype=float
        )
        beta_values = np.asarray(
            [float(fit["standardized_beta"]) for fit in successful], dtype=float
        )
        primary_raw = float(primary["effect_per_unit"])
        primary_beta = float(primary["standardized_beta"])
        sign = np.sign(primary_beta)
        same = np.sign(beta_values) == sign
        significant = np.asarray(
            [
                np.sign(float(fit["ci_low_raw"]))
                == np.sign(float(fit["ci_high_raw"]))
                for fit in successful
            ],
            dtype=bool,
        )
        rows.append(
            {
                "variable": predictor,
                "status": "ok",
                "n_specs": int(len(successful)),
                "same_sign_share": float(np.mean(same)),
                "significant_same_sign_share": float(np.mean(same & significant)),
                "median_beta": primary_beta,
                "p5_beta": float(beta_values.min()),
                "p95_beta": float(beta_values.max()),
                "median_raw": primary_raw,
                "p5_raw": float(raw_values.min()),
                "p95_raw": float(raw_values.max()),
                "median_ci_low_raw": float(primary["ci_low_raw"]),
                "median_ci_high_raw": float(primary["ci_high_raw"]),
                "n_rows": int(primary["n_rows"]),
                "n_load_bins": int(primary["n_load_bins"]),
                "n_clusters": int(primary["n_clusters"]),
                "within_load_variation_ratio": float(
                    primary["within_load_variation_ratio"]
                ),
                "primary_load_bin_width_kw": primary_width,
                "p_value": float(primary["p_value"]),
                "r_squared": float(primary["r_squared"]),
            }
        )
    return pd.DataFrame(rows)


def _median_ratio(frame: pd.DataFrame, numerator: str, denominator: str) -> float:
    """每列相除後取中位數；與均值之比不同，不受分母變異拉低。"""
    ratio = (frame[numerator] / frame[denominator]).replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    return float(ratio.median()) if len(ratio) else float("nan")


def fit_coefficient_block(
    view: pd.DataFrame,
    target: str,
    predictors: list[str],
    spec_curve: pd.DataFrame,
    machine: str,
    cfg: dict,
) -> CoefficientBlock:
    """① 係數：整理每個參數的同製冷量主估計與敏感度。

    ``spec_curve`` 是為了保留舊介面名稱；Dashboard 傳入的是
    :func:`run_load_conditioned_effects` 的結果。負載控制永遠不列為焦點參數。
    """
    settings = _settings(cfg)
    load = str(settings["load_control"])
    minimum_variation = float(settings["thresholds"]["minimum_relative_variation"])
    # 資料摘要（平均、COP 基準、列數）只用目標與負載控制的 complete-case。
    # 係數已經與選單無關，分母就不該再跟著「選了哪幾個參數」變動。
    data = view[[target, load]].replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        raise ValueError("有效列不足，無法估計係數")
    index = spec_curve.set_index("variable") if not spec_curve.empty else pd.DataFrame()

    rows: list[dict[str, object]] = []
    for name in dict.fromkeys(predictors):
        if name == load:
            continue
        entry = index.loc[name] if name in index.index else None
        # 變動幅度逐欄計算，不受其他被選參數的缺值牽連。
        variation = relative_variation(view, name) if name in view.columns else np.nan
        median_raw = float(entry["median_raw"]) if entry is not None else np.nan
        p5_raw = float(entry["p5_raw"]) if entry is not None else np.nan
        p95_raw = float(entry["p95_raw"]) if entry is not None else np.nan
        median_beta = float(entry["median_beta"]) if entry is not None else np.nan
        status = str(entry.get("status", "ok")) if entry is not None else "missing"
        ci_low_raw = (
            float(entry.get("median_ci_low_raw", np.nan))
            if entry is not None
            else np.nan
        )
        ci_high_raw = (
            float(entry.get("median_ci_high_raw", np.nan))
            if entry is not None
            else np.nan
        )
        crosses_zero = bool(
            np.isfinite(p5_raw) and np.isfinite(p95_raw) and p5_raw <= 0.0 <= p95_raw
        )
        ci_crosses_zero = bool(
            np.isfinite(ci_low_raw)
            and np.isfinite(ci_high_raw)
            and ci_low_raw <= 0.0 <= ci_high_raw
        )
        thin = not (np.isfinite(variation) and variation >= minimum_variation)
        reason = ""
        if entry is None or status != "ok" or not np.isfinite(median_raw):
            reason = "沒有可用的同製冷量估計"
            reason = {
                "missing_predictor": "資料缺少此參數",
                "no_complete_rows": "此參數沒有與目標及製冷量同時有效的資料",
                "too_few_rows": "同製冷量分箱後有效資料不足",
                "too_few_load_bins": "資料涵蓋的製冷量分箱不足",
                "zero_variance": "參數或目標沒有足夠變化",
                "insufficient_within_load_variation": "相同製冷量內此參數幾乎沒有變化",
                "fit_failed": "同製冷量模型無法穩定估計",
            }.get(status, reason)
        elif thin:
            reason = (
                f"資料期間未曾調整（變動幅度 {variation:.3f} < {minimum_variation}）"
            )
        elif crosses_zero:
            reason = "不同建模設定下區間跨 0，方向不確定"

        if not reason and ci_crosses_zero:
            reason = "95% 信賴區間包含 0，影響不明確"

        theory = theory_direction(cfg, target, name)
        agrees = _theory_agrees(theory, median_beta)
        if reason:
            verdict = THEORY_UNDETERMINED
        elif agrees is None:
            verdict = THEORY_NON_DIRECTIONAL
        else:
            verdict = THEORY_MATCH if agrees else THEORY_CONFLICT

        rows.append(
            {
                "variable": name,
                "label": _label(cfg, name),
                "unit": _unit(cfg, name),
                "n_specs": int(entry["n_specs"]) if entry is not None else 0,
                "median_raw": median_raw,
                "p5_raw": p5_raw,
                "p95_raw": p95_raw,
                "median_beta": median_beta,
                "p5_beta": float(entry["p5_beta"]) if entry is not None else np.nan,
                "p95_beta": float(entry["p95_beta"]) if entry is not None else np.nan,
                "same_sign_share": (
                    float(entry["same_sign_share"]) if entry is not None else np.nan
                ),
                "relative_variation": variation,
                "crosses_zero": crosses_zero,
                "ci_crosses_zero": ci_crosses_zero,
                "undetermined": bool(reason),
                "undetermined_reason": reason,
                "status": status,
                "n_rows": int(entry.get("n_rows", 0)) if entry is not None else 0,
                "n_load_bins": (
                    int(entry.get("n_load_bins", 0)) if entry is not None else 0
                ),
                "within_load_variation_ratio": (
                    float(entry.get("within_load_variation_ratio", np.nan))
                    if entry is not None
                    else np.nan
                ),
                "ci_low_raw": ci_low_raw,
                "ci_high_raw": ci_high_raw,
                "theory_direction": None if theory is None else theory.get("direction"),
                "theory_conditional": bool(theory.get("conditional", False)) if theory else False,
                "theory_agrees": agrees,
                "verdict": verdict,
            }
        )

    table = pd.DataFrame(rows)
    return CoefficientBlock(
        table=table,
        machine=machine,
        n_rows=int(len(data)),
        n_specs_total=int(table["n_specs"].sum()) if not table.empty else 0,
        target_mean=float(data[target].mean()),
        load_mean=float(data[load].mean()),
        load_to_target_median=_median_ratio(data, load, target),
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


def fit_load_conditioned_trend_block(
    view: pd.DataFrame,
    target: str,
    predictors: list[str],
    frequency: str,
    cfg: dict,
) -> TrendBlock:
    """以和主係數相同的同製冷量模型計算滾動趨勢。

    每個參數在每個視窗獨立估計，所以增減看板所選的其他參數不會改變既有曲線。
    ``frequency`` 保留在介面中，提醒呼叫端傳入的是已依該頻率彙整的資料。
    """
    del frequency
    settings = _settings(cfg)
    rolling = settings["rolling"]
    load = str(settings["load_control"])
    primary_width = float(
        _conditional_settings(cfg)["primary_load_bin_width_kw"]
    )
    minimum = int(rolling["minimum_rows"])
    base = (
        view[[target, load]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .sort_index(kind="stable")
    )
    if base.empty:
        raise ValueError("有效列不足，無法計算趨勢")

    window = pd.to_timedelta(int(rolling["window_days"]), unit="D")
    step = pd.to_timedelta(int(rolling["step_days"]), unit="D")
    records: list[dict[str, object]] = []
    start = base.index.min()
    last = base.index.max()
    while start + window <= last + step:
        stop = start + window
        chunk = view.loc[(view.index >= start) & (view.index < stop)]
        start = start + step
        if len(chunk) < minimum:
            continue
        for name in dict.fromkeys(predictors):
            fitted = _fit_load_conditioned_single(
                chunk,
                target,
                name,
                cfg,
                bin_width_kw=primary_width,
                minimum_rows=minimum,
            )
            if fitted.get("status") != "ok":
                continue
            records.append(
                {
                    "window_start": chunk.index.min(),
                    "window_end": chunk.index.max(),
                    "variable": name,
                    "label": _label(cfg, name),
                    "standardized_coefficient": float(
                        fitted["standardized_beta"]
                    ),
                    "ci_low": float(fitted["ci_low_beta"]),
                    "ci_high": float(fitted["ci_high_beta"]),
                    "n_rows": int(fitted["n_rows"]),
                }
            )
    paths = pd.DataFrame(records)
    if paths.empty:
        return TrendBlock(paths=paths, summary=pd.DataFrame())

    summary_rows: list[dict[str, object]] = []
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
                "same_sign_share": (
                    float(np.mean(np.sign(values) == np.sign(median)))
                    if median != 0
                    else np.nan
                ),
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
    recommendations_enabled = bool(
        target_rules.get("recommendations_enabled", target_confirmed)
    )
    cop_conversion = bool(target_rules.get("cop_conversion", False))
    unconfirmed_reason = str(
        target_rules.get("unconfirmed_reason", "目標定義未確認，暫不提供建議")
    )
    spec_index = spec_curve.set_index("variable") if not spec_curve.empty else pd.DataFrame()
    trend_index = (
        trend.summary.set_index("variable") if not trend.summary.empty else pd.DataFrame()
    )
    base_target = coefficients.target_mean
    base_load = coefficients.load_mean
    # 均值之比在分母變異大時系統性偏低（Jensen 不等式），會讓建議卡低報自己的效益。
    baseline_mode = str(target_rules.get("cop_baseline", "ratio_median"))
    cop_baseline = (
        base_load / base_target
        if baseline_mode == "mean_ratio"
        else coefficients.load_to_target_median
    )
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
        if not recommendations_enabled:
            card["reason"] = str(
                target_rules.get(
                    "recommendations_disabled_reason",
                    "此目標僅供條件關聯分析，暫不提供參數調整建議",
                )
            )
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
        if agrees is None:
            card["reason"] = "理論方向非單調或未定，只顯示條件關聯，不提供調整建議"
            cards.append(card)
            continue
        level = _confidence(share, rolling_share, cfg)
        if level == CONFIDENCE_NONE:
            card["reason"] = "不同分析設定下結果不一致，暫不提供建議"
            cards.append(card)
            continue

        # 效益區間同時涵蓋兩種不確定性：
        #   建模選擇 → 5／10／20 kW 分箱的估計範圍
        #   抽樣變異 → 10 kW 主分箱模型的日期群聚穩健 CI
        # 只用其中一種都會低估；抽樣變異通常遠小於建模選擇造成的變異。
        endpoints = []
        if variable in spec_index.index:
            for column in (
                "median_raw",
                "p5_raw",
                "p95_raw",
                "median_ci_low_raw",
                "median_ci_high_raw",
            ):
                value = float(spec_index.loc[variable, column])
                if np.isfinite(value):
                    endpoints.append(value)
        if not endpoints:
            card["reason"] = "沒有可用的規格估計"
            cards.append(card)
            continue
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
        # 基準取法見 robustness.targets.<target>.cop_baseline：
        # ratio_median 用每列比值的中位數，mean_ratio 保留舊的均值之比。
        if cop_conversion and np.isfinite(cop_baseline):
            # 相對變化來自模型（功率變化率），基準來自實際運轉分布。
            card.update(
                {
                    "cop_before": cop_baseline,
                    "cop_low": cop_baseline * base_target / (base_target + high_delta),
                    "cop_high": cop_baseline * base_target / (base_target + low_delta),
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
    allowed = set(candidate_pool(cfg, target))
    predictors = [
        name
        for name in dict.fromkeys(predictors)
        if name != load and name in allowed
    ]
    if not predictors:
        raise ValueError("至少需要一個解釋變數")
    if target == load:
        raise ValueError("分析目標不可與負載控制欄相同")

    available = set(frame.columns)
    variables = sorted(
        name
        for name in {target, load, "elec_kw", *predictors, *candidate_pool(cfg, target)}
        if name in available
    )
    machines = sorted(frame[MACHINE_COL].astype(str).unique().tolist())
    if machine not in machines:
        raise ValueError(f"目前篩選結果沒有機台 {machine}")
    subset = frame[frame[MACHINE_COL].astype(str) == machine]
    raw_view = downsample(subset, frequency, variables, [machine], cfg).data
    view, prepared_quality = prepare_parameter_view(raw_view, target, cfg)

    # 每個參數分開估計，因此選單中的其他參數不會改變它的係數。若同時顯示某個
    # 可調參數與其下游，仍要提醒使用者兩個關聯不是可相加的獨立控制效果。
    width = float(_conditional_settings(cfg)["primary_load_bin_width_kw"])
    warnings = [
        f"每個參數皆分開估計；製冷量以 {width:g} kW 分箱固定效果與分箱內斜率控制。"
        "結果是同製冷量下的條件關聯，不等於因果效果。P5–P95 是分箱寬度敏感度，"
        "不是信賴區間。"
    ]
    if prepared_quality.get("analysis_source") == "calculated_ratio":
        warnings.append(
            "本頁 COP 使用彙整後的 thermal_kw / elec_kw；原始 BMS COP 只保留於查詢頁。"
        )
    excluded = int(prepared_quality.get("rows_input", 0)) - int(
        prepared_quality.get("n_rows", 0)
    )
    if excluded > 0:
        warnings.append(
            f"同製冷量模型排除 {excluded:,} 個無正製冷量或目標無效的時間桶；"
            "原始資料沒有被刪除。"
        )

    downstream_map = settings.get("downstream", {})
    actionable = set(settings.get("suggestions", {}))
    for upstream in predictors:
        if upstream not in actionable:
            continue
        blocked = [
            name
            for name in downstream_map.get(upstream, [])
            if name in predictors
        ]
        if blocked:
            warnings.append(
                f"{_label(cfg, upstream)} 與其下游 "
                f"{'、'.join(_label(cfg, name) for name in blocked)} 同時選入。"
                "① 對每個參數分開估計，因此上方數字不受選單影響；"
                "但兩者位於同一作用路徑，圖上的關聯不可相加。"
            )
    # 目標欄的可疑值只統計與提示，不刪除；降頻平均會稀釋極端值，因此在
    # 降頻前的原始資料上檢查。
    quality = target_quality(subset, target, cfg)
    if (
        prepared_quality.get("analysis_source") == "observed"
        and int(quality["n_invalid"]) > 0
    ):
        warnings.append(
            f"{_label(cfg, target)} 有 {int(quality['n_invalid']):,} 筆原始值超出合理範圍"
            f"（{float(quality['invalid_share']) * 100:.2f}%，最小 {float(quality['minimum']):.1f}、"
            f"最大 {float(quality['maximum']):.1f}）；資料照原樣保留，未刪除。"
        )
    quality.update(prepared_quality)
    target_rules = settings.get("targets", {}).get(target, {})
    if not bool(target_rules.get("definition_confirmed", True)):
        warnings.append(
            str(
                target_rules.get(
                    "unconfirmed_reason", "目標定義未確認，暫不提供建議"
                )
            )
        )
    elif not bool(target_rules.get("recommendations_enabled", True)):
        warnings.append(
            str(
                target_rules.get(
                    "recommendations_disabled_reason",
                    "此目標僅供條件關聯分析，暫不提供參數調整建議",
                )
            )
        )

    # 同一參數用主分箱估計一次，再以較窄／較寬分箱檢查方向敏感度。
    spec_curve = run_load_conditioned_effects(view, target, predictors, cfg)
    coefficients = fit_coefficient_block(
        view, target, predictors, spec_curve, machine, cfg
    )
    conflicts = coefficients.table[
        coefficients.table["verdict"].eq(THEORY_CONFLICT)
        & ~coefficients.table["undetermined"]
    ]
    if not conflicts.empty:
        warnings.append(
            "下列參數在同製冷量資料中的方向仍與理論相反："
            + "、".join(conflicts["label"].astype(str))
            + "。這是需要查核感測器、控制邏輯或遺漏混淆因子的診斷訊號，"
            "不可把係數改成理論符號。"
        )
    trend = fit_load_conditioned_trend_block(
        view, target, predictors, frequency, cfg
    )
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
