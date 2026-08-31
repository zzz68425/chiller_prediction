"""理論方向檢驗：跨機台共同支撐下的條件式 MLR、GAM 與 docx 方向表比對。

回答「資料分析後，整理出下列三個結論.docx」的三個問題：
① 哪些變數使功率上升或下降 ② 哪些變數使 COP 提高或降低
③ 相同製冷需求下哪些操作參數有調整空間。

與 :mod:`src.analysis.robustness` 的分工：

* robustness 估「直接效果」——控制變數會扣掉下游路徑，用途是決定建議卡。
* 本模組估「總條件關聯」——只控制製冷量與機台，一次放一個參數，用途是
  和 docx 理論方向表逐列比對。同一個參數在兩邊的係數本來就會不同。

本模組不清洗資料、不使用 Tagname threshold 篩樣本，也不宣稱因果效果。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from .prepare import MACHINE_COL, downsample
from .robustness import relative_variation, theory_direction

# 主規格；其餘 scope 只用來判斷方向穩不穩。
SCOPE_COMMON = "common"
SCOPE_FULL = "full"

VERDICT_MATCH = "符合"
VERDICT_PARTIAL_UNSTABLE = "部分符合：機台或負載區間方向不穩"
VERDICT_PARTIAL_OPPOSITE = "部分符合：方向不穩，主規格與理論相反"
VERDICT_CONFLICT = "不符合：條件式關聯與理論相反"
VERDICT_INSIGNIFICANT = "不顯著（FDR 校正後）"
VERDICT_CONDITIONING = "條件變數：同製冷條件下不檢驗"
VERDICT_IDENTITY = "恆等式：由定義決定，不作理論檢驗"
VERDICT_AMBIGUOUS = "理論允許混合（±）；不作嚴格一致判定"
VERDICT_OPTIMUM_FOUND = "符合：GAM 觀察到倒 U 型最佳區間"
VERDICT_OPTIMUM_INVERTED = "不符合：GAM 觀察到 U 型，與最佳區間相反"
VERDICT_OPTIMUM_ABSENT = "理論允許非線性（∩）；觀察區間內未定位峰值"
VERDICT_CURVE_MIXED = "部分符合：GAM 曲線非單調，無法用單一方向判定"
VERDICT_CURVE_MISSING = "未分析：GAM 曲線不可用"
VERDICT_NO_DATA = "未分析：樣本或變異不足"

TREND_FLAT = "近似平坦"
TREND_UP = "單調上升"
TREND_DOWN = "單調下降"
TREND_PEAK = "倒U型／存在最佳區間"
TREND_TROUGH = "U型／存在最低區間"
TREND_MIXED = "非線性／混合"
TREND_INSUFFICIENT = "資料不足"

ROLE_CONDITIONING = "條件變數"
ROLE_IDENTITY = "恆等式"
ROLE_DOWNSTREAM = "目標下游"
ROLE_PARAMETER = "一般參數"


@dataclass(frozen=True)
class SupportInfo:
    """跨機台共同負載支撐區間與各 scope 的樣本數。"""

    load_control: str
    lower: float
    upper: float
    per_machine: pd.DataFrame
    rows_total: int
    rows_common: int
    rows_by_machine: dict[str, int]
    overlaps: bool


@dataclass(frozen=True)
class TheoryCheckResult:
    """P5 全部輸出；每張表都是長表，可直接寫 CSV。"""

    mlr: pd.DataFrame
    gam: pd.DataFrame
    curves: pd.DataFrame
    comparison: pd.DataFrame
    support: SupportInfo
    frequency: str
    warnings: tuple[str, ...]


def _settings(cfg: dict) -> dict:
    if "theory_check" not in cfg:
        raise ValueError("analysis.yaml 缺少 theory_check 設定")
    return cfg["theory_check"]


def _label(cfg: dict, variable: str) -> str:
    item = cfg.get("variables", {}).get("metadata", {}).get(variable, {})
    return str(item.get("label", variable)).split("（")[0]


def _unit(cfg: dict, variable: str) -> str:
    item = cfg.get("variables", {}).get("metadata", {}).get(variable, {})
    unit = str(item.get("unit", "")).strip()
    return "" if unit in {"—", "#"} else unit


def build_pooled_view(
    analysis: pd.DataFrame,
    variables: list[str],
    cfg: dict,
    frequency: str,
) -> pd.DataFrame:
    """每台機台各自降頻後再併回同一張表，保留 ``machine`` 欄。

    降頻在機台內進行，因此不會把兩台的分鐘資料平均到同一個桶。
    """
    machines = sorted(analysis[MACHINE_COL].astype(str).unique().tolist())
    parts: list[pd.DataFrame] = []
    for machine in machines:
        subset = analysis[analysis[MACHINE_COL].astype(str) == machine]
        if subset.empty:
            continue
        view = downsample(subset, frequency, variables, [machine], cfg).data
        if view.empty:
            continue
        parts.append(view)
    if not parts:
        return pd.DataFrame(columns=[MACHINE_COL, *variables])
    frame = pd.concat(parts).sort_index()
    frame[MACHINE_COL] = frame[MACHINE_COL].astype(str)
    return frame


def common_support(frame: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, SupportInfo]:
    """跨機台共同負載支撐：各機台 ``thermal_kw`` 分位數的交集。

    只有一台機台時退化成該機台自己的分位數區間；兩台完全不重疊時回傳空表，
    由呼叫端降級成 ``full`` 規格並記錄警告，不靜默改用全資料。
    """
    settings = _settings(cfg)
    load = str(settings["load_control"])
    low_q, high_q = [float(value) for value in settings["common_support_quantiles"]]
    values = frame[[MACHINE_COL, load]].replace([np.inf, -np.inf], np.nan).dropna()
    quantiles = values.groupby(MACHINE_COL)[load].quantile([low_q, high_q]).unstack()
    lower = float(quantiles[low_q].max())
    upper = float(quantiles[high_q].min())
    overlaps = np.isfinite(lower) and np.isfinite(upper) and upper > lower
    common = (
        frame[frame[load].between(lower, upper, inclusive="both")].copy()
        if overlaps
        else frame.iloc[0:0].copy()
    )
    info = SupportInfo(
        load_control=load,
        lower=lower,
        upper=upper,
        per_machine=quantiles.rename(columns={low_q: "p_low", high_q: "p_high"}),
        rows_total=int(len(frame)),
        rows_common=int(len(common)),
        rows_by_machine={
            str(name): int(count)
            for name, count in common[MACHINE_COL].value_counts().items()
        },
        overlaps=bool(overlaps),
    )
    return common, info


def _scope_frame(
    common: pd.DataFrame,
    full: pd.DataFrame,
    scope: str,
    load: str,
) -> pd.DataFrame:
    """scope 名稱 → 資料列。除了 ``full``，全部在共同支撐內切。"""
    if scope == SCOPE_FULL:
        return full
    if scope == SCOPE_COMMON:
        return common
    if scope.startswith("load_"):
        if common.empty:
            return common
        bounds = common[load].quantile([0.0, 1 / 3, 2 / 3, 1.0]).to_numpy(float)
        index = {"load_low": 0, "load_mid": 1, "load_high": 2}[scope]
        return common[
            common[load].between(bounds[index], bounds[index + 1], inclusive="both")
        ]
    return common[common[MACHINE_COL] == scope]


def _model_frame(
    frame: pd.DataFrame,
    target: str,
    predictor: str,
    load: str,
) -> pd.DataFrame:
    """complete-case；不做值域清洗，也不做百分位截尾。

    分析包對每個參數做 1%／99% 截尾，本專案契約禁止用數值門檻刪資料，
    因此這裡保留全部有限值，改由 GAM 的 p05–p95 判讀區間處理尾端影響。
    """
    # predictor 就是負載控制本身時（GAM 基準模型）欄名會重複，先去重。
    columns = list(dict.fromkeys([MACHINE_COL, load, predictor, target]))
    work = frame[columns].replace([np.inf, -np.inf], np.nan).dropna().copy()
    work["cluster"] = (
        work[MACHINE_COL].astype(str) + "_" + work.index.strftime("%Y-%m-%d")
    )
    return work


def fit_conditional_ols(
    frame: pd.DataFrame,
    target: str,
    predictor: str,
    load: str,
    bin_width: float,
    scope: str,
    minimum_rows: int,
    confidence: float,
    cluster: bool = True,
) -> dict:
    """單參數條件式 OLS：``target ~ z(參數) + 製冷量分箱 + 機台``。

    標準誤按「機台×日期」群聚，容許同一天內任意自相關與異質變異。
    """
    base = {
        "target": target,
        "predictor": predictor,
        "scope": scope,
        "load_bin_width_kw": float(bin_width),
        "n": int(len(frame)),
    }
    if len(frame) < minimum_rows:
        return {**base, "status": "too_few_rows"}
    spread = float(frame[predictor].std(ddof=0))
    if not np.isfinite(spread) or spread <= 1e-12:
        return {**base, "status": "zero_variance"}

    centre = float(frame[predictor].mean())
    design = pd.DataFrame(index=frame.index)
    design["const"] = 1.0
    design["predictor_z"] = (frame[predictor] - centre) / spread
    load_bin = np.floor(frame[load] / bin_width).astype(int)
    bins_used = int(load_bin.nunique())
    if load_bin.nunique() > 1:
        design = pd.concat(
            [design, pd.get_dummies(load_bin, prefix="load", drop_first=True, dtype=float)],
            axis=1,
        )
    machines = frame[MACHINE_COL].nunique()
    if machines > 1:
        design = pd.concat(
            [
                design,
                pd.get_dummies(
                    frame[MACHINE_COL], prefix="machine", drop_first=True, dtype=float
                ),
            ],
            axis=1,
        )
    model = sm.OLS(frame[target].astype(float), design.astype(float))
    if cluster and frame["cluster"].nunique() > 1:
        result = model.fit(
            cov_type="cluster",
            cov_kwds={"groups": frame["cluster"], "use_correction": True},
        )
    else:
        result = model.fit()
    interval = result.conf_int(alpha=1.0 - confidence)
    coefficient = float(result.params["predictor_z"])
    return {
        **base,
        "status": "ok",
        "clusters": int(frame["cluster"].nunique()),
        "machines": int(machines),
        "load_bins": bins_used,
        "predictor_mean": centre,
        "predictor_sd": spread,
        "effect_per_sd": coefficient,
        "effect_per_unit": coefficient / spread,
        "robust_se": float(result.bse["predictor_z"]),
        "ci95_low": float(interval.loc["predictor_z"][0]),
        "ci95_high": float(interval.loc["predictor_z"][1]),
        "p_value": float(result.pvalues["predictor_z"]),
        "r_squared": float(result.rsquared),
        "direction_raw": _sign_label(coefficient),
    }


def _sign_label(value: float) -> str:
    if not np.isfinite(value) or value == 0.0:
        return "零"
    return "正向" if value > 0 else "反向"


def analysed_predictors(cfg: dict, target: str, columns: list[str]) -> list[str]:
    """理論方向表列出、資料裡也存在、且不是目標本身的變數。"""
    listed = list(cfg.get("theory_directions", {}).get(target, {}).keys())
    available = set(columns)
    return [name for name in listed if name in available and name != target]


def run_conditional_mlr(
    common: pd.DataFrame,
    full: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    """所有 target × predictor × scope 的條件式 MLR，含 BH-FDR 校正。"""
    settings = _settings(cfg)
    load = str(settings["load_control"])
    width = float(settings["load_bin_width_kw"])
    minimum = int(settings["minimum_rows"])
    confidence = float(settings["confidence"])
    scopes = list(settings["scopes"])
    sensitivity = [float(value) for value in settings.get("load_bin_sensitivity_kw", [])]

    rows: list[dict] = []
    for target in settings["targets"]:
        if target not in full.columns:
            continue
        for predictor in analysed_predictors(cfg, target, list(full.columns)):
            # 條件變數與恆等式沒有可估的條件關聯：load_ratio = elec_kw / 118
            # 對功率目標是完全共線，硬估會得到 R² = 1 的假結果。
            if _role(cfg, target, predictor) in {ROLE_CONDITIONING, ROLE_IDENTITY}:
                continue
            for scope in scopes:
                source = _scope_frame(common, full, scope, load)
                if source.empty:
                    rows.append(
                        {
                            "target": target,
                            "predictor": predictor,
                            "scope": scope,
                            "load_bin_width_kw": width,
                            "n": 0,
                            "status": "empty_scope",
                        }
                    )
                    continue
                frame = _model_frame(source, target, predictor, load)
                rows.append(
                    fit_conditional_ols(
                        frame, target, predictor, load, width, scope, minimum, confidence
                    )
                )
            for extra in sensitivity:
                frame = _model_frame(
                    _scope_frame(common, full, SCOPE_COMMON, load), target, predictor, load
                )
                if frame.empty:
                    continue
                rows.append(
                    fit_conditional_ols(
                        frame,
                        target,
                        predictor,
                        load,
                        extra,
                        f"bin_{int(extra)}",
                        minimum,
                        confidence,
                    )
                )

    results = pd.DataFrame(rows)
    if results.empty:
        return results
    results["q_value"] = np.nan
    results["direction"] = results.get("direction_raw", pd.Series(dtype=str))
    inference = results[
        (results["status"] == "ok")
        & (~results["scope"].astype(str).str.startswith("bin_"))
        & results["p_value"].notna()
    ]
    method = str(settings["fdr_method"])
    alpha = float(settings["fdr_alpha"])
    for _, part in inference.groupby(["target", "scope"], observed=True):
        _, qvalues, _, _ = multipletests(part["p_value"].to_numpy(float), method=method)
        results.loc[part.index, "q_value"] = qvalues
    significant = results["q_value"].isna() | (results["q_value"] < alpha)
    results.loc[~significant, "direction"] = "不顯著"
    return results


def classify_curve(grid: np.ndarray, effect: np.ndarray, target_sd: float, cfg: dict) -> dict:
    """把偏效果曲線分類成單調／U 型／倒 U 型／平坦／混合。

    分類門檻沿用 MLR／GAM 分析包，好讓兩邊的曲線判讀可以直接對照。
    """
    settings = _settings(cfg)["gam"]
    valid = np.isfinite(grid) & np.isfinite(effect)
    grid = np.asarray(grid, dtype=float)[valid]
    effect = np.asarray(effect, dtype=float)[valid]
    if len(grid) < 10:
        return {
            "trend": TREND_INSUFFICIENT,
            "rho": np.nan,
            "monotonic_fraction": np.nan,
            "net_effect": np.nan,
            "effect_range": np.nan,
            "turning_point": np.nan,
        }
    diffs = np.diff(effect)
    positive = float((diffs >= 0).mean())
    negative = float((diffs <= 0).mean())
    span = float(effect.max() - effect.min())
    # 完全平坦的曲線沒有定義 Spearman ρ；直接給 NaN，不讓 scipy 發警告。
    rho = float(spearmanr(grid, effect).statistic) if span > 0 else np.nan
    flat_limit = max(float(settings["flat_sd_fraction"]) * target_sd, 1e-8)
    interior = float(settings["interior_fraction"])
    prominence = float(settings["turning_prominence"])
    max_index = int(np.argmax(effect))
    min_index = int(np.argmin(effect))
    interior_max = interior * len(effect) < max_index < (1.0 - interior) * len(effect)
    interior_min = interior * len(effect) < min_index < (1.0 - interior) * len(effect)
    peak_drop = float(effect[max_index] - max(effect[0], effect[-1]))
    trough_rise = float(min(effect[0], effect[-1]) - effect[min_index])

    if span < flat_limit:
        trend, turning = TREND_FLAT, np.nan
    elif interior_max and peak_drop >= prominence * span:
        trend, turning = TREND_PEAK, float(grid[max_index])
    elif interior_min and trough_rise >= prominence * span:
        trend, turning = TREND_TROUGH, float(grid[min_index])
    elif positive >= float(settings["monotonic_fraction"]) and rho >= float(
        settings["monotonic_rho"]
    ):
        trend, turning = TREND_UP, np.nan
    elif negative >= float(settings["monotonic_fraction"]) and rho <= -float(
        settings["monotonic_rho"]
    ):
        trend, turning = TREND_DOWN, np.nan
    else:
        trend, turning = TREND_MIXED, np.nan
    return {
        "trend": trend,
        "rho": rho,
        "monotonic_fraction": max(positive, negative),
        "net_effect": float(effect[-1] - effect[0]),
        "effect_range": span,
        "turning_point": turning,
    }


def _fit_gam(
    frame: pd.DataFrame,
    target: str,
    smooth_columns: list[str],
    cfg: dict,
) -> tuple[object, pd.DataFrame]:
    """GLMGam：``target ~ s(...) + 機台``；回傳結果與實際使用的資料列。"""
    settings = _settings(cfg)["gam"]
    maximum = int(settings["max_rows"])
    if len(frame) > maximum:
        frame = frame.sample(maximum, random_state=int(settings["random_state"])).sort_index()
    degree = int(settings["spline_degree"])
    df = [int(value) for value in settings["spline_df"]][: len(smooth_columns)]
    smoother = BSplines(
        frame[smooth_columns].to_numpy(float),
        df=df,
        degree=[degree] * len(smooth_columns),
    )
    exog = pd.DataFrame({"const": np.ones(len(frame))}, index=frame.index)
    if frame[MACHINE_COL].nunique() > 1:
        exog = pd.concat(
            [
                exog,
                pd.get_dummies(
                    frame[MACHINE_COL], prefix="machine", drop_first=True, dtype=float
                ),
            ],
            axis=1,
        )
    alpha = [float(value) for value in settings["alpha"]][: len(smooth_columns)]
    model = GLMGam(
        frame[target].to_numpy(float),
        exog=exog.to_numpy(float),
        smoother=smoother,
        alpha=alpha,
    )
    return model.fit(), frame


def _deviance_explained(result: object) -> float:
    null = float(getattr(result, "null_deviance", np.nan))
    deviance = float(getattr(result, "deviance", np.nan))
    if not np.isfinite(null) or null <= 0 or not np.isfinite(deviance):
        return np.nan
    return 1.0 - deviance / null


def _curve_from_partial(
    used: pd.DataFrame,
    variable: str,
    partial: np.ndarray,
    standard_error: np.ndarray,
    low: float,
    high: float,
    points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """把觀察點上的偏效果收斂成等距格點曲線；區間外不外推。"""
    inside = used[variable].between(low, high, inclusive="both").to_numpy()
    if inside.sum() < points or not np.isfinite(low) or high <= low:
        return None
    edges = np.linspace(low, high, points + 1)
    values = used[variable].to_numpy(float)[inside]
    effects = np.asarray(partial, dtype=float)[inside]
    errors = np.asarray(standard_error, dtype=float)[inside]
    index = np.clip(np.digitize(values, edges[1:-1]), 0, points - 1)
    grouped = pd.DataFrame({"bin": index, "effect": effects, "se": errors}).groupby("bin").median()
    centres = (edges[:-1] + edges[1:]) / 2.0
    grid = centres[grouped.index.to_numpy()]
    curve = grouped["effect"].to_numpy(float)
    error = grouped["se"].to_numpy(float)
    centre_index = int(np.argmin(np.abs(grid - float(used[variable].median()))))
    return grid, curve - curve[centre_index], error


def run_load_curve(full: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """負載控制本身的 GAM 曲線：``target ~ s(製冷量) + 機台``。

    製冷量在條件式 MLR 裡是條件變數，估不出條件關聯，但 docx 對它有明確的
    理論方向（對 kW 為 ↑、對 COP 為 ∩）。∩ 只能在夠寬的負載範圍上才看得出來，
    因此這條曲線刻意用 ``full`` 全資料，不侷限在跨機台共同支撐內。
    """
    settings = _settings(cfg)
    gam_settings = settings["gam"]
    load = str(settings["load_control"])
    minimum = int(settings["minimum_rows"])
    low_q, high_q = [float(value) for value in gam_settings["curve_quantiles"]]
    points = int(gam_settings["grid_points"])

    if full.empty:
        return pd.DataFrame(), pd.DataFrame()
    # pooled 先跑，之後每台機台各跑一次：兩台的負載範圍不同，pooled 的曲線形狀
    # 有可能只是機台混合的產物，必須看得到分機台的結果才能判定。
    views: list[tuple[str, pd.DataFrame]] = [(SCOPE_FULL, full)]
    views += [
        (machine, full[full[MACHINE_COL] == machine])
        for machine in sorted(full[MACHINE_COL].astype(str).unique().tolist())
    ]

    result_rows: list[dict] = []
    curve_rows: list[dict] = []
    for target in settings["targets"]:
        if target not in full.columns:
            continue
        for scope, view in views:
            frame = _model_frame(view, target, load, load)
            row = {"target": target, "predictor": load, "scope": scope, "n": int(len(frame))}
            if len(frame) < minimum:
                result_rows.append({**row, "status": "too_few_rows", "trend": TREND_INSUFFICIENT})
                continue
            try:
                fitted, used = _fit_gam(frame, target, [load], cfg)
                partial, standard_error = fitted.partial_values(0)
            except (PerfectSeparationError, ValueError, np.linalg.LinAlgError) as error:
                result_rows.append(
                    {
                        **row,
                        "status": f"fit_failed: {type(error).__name__}",
                        "trend": TREND_INSUFFICIENT,
                    }
                )
                continue
            low = float(used[load].quantile(low_q))
            high = float(used[load].quantile(high_q))
            extracted = _curve_from_partial(used, load, partial, standard_error, low, high, points)
            if extracted is None:
                result_rows.append({**row, "status": "narrow_support", "trend": TREND_INSUFFICIENT})
                continue
            grid, curve, error = extracted
            classification = classify_curve(grid, curve, float(used[target].std(ddof=0)), cfg)
            result_rows.append(
                {
                    **row,
                    "status": "ok",
                    "rows_fitted": int(len(used)),
                    "deviance_explained": _deviance_explained(fitted),
                    "predictor_p05": low,
                    "predictor_p95": high,
                    **classification,
                }
            )
            for position, value in enumerate(grid):
                curve_rows.append(
                    {
                        "target": target,
                        "predictor": load,
                        "scope": scope,
                        "x": float(value),
                        "effect": float(curve[position]),
                        "ci95_low": float(curve[position] - 1.96 * error[position]),
                        "ci95_high": float(curve[position] + 1.96 * error[position]),
                    }
                )
    return pd.DataFrame(result_rows), pd.DataFrame(curve_rows)


def run_gam(common: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """跨機台 GAM：``target ~ s(製冷量) + s(參數) + 機台``。

    只有 GAM 能判斷 theory_directions 裡的 ``optimum``（∩）——線性係數的符號
    無法表達「存在最佳區間」。曲線一律只在參數的 p05–p95 觀察區間判讀。
    """
    settings = _settings(cfg)
    gam_settings = settings["gam"]
    load = str(settings["load_control"])
    minimum = int(settings["minimum_rows"])
    low_q, high_q = [float(value) for value in gam_settings["curve_quantiles"]]
    points = int(gam_settings["grid_points"])

    result_rows: list[dict] = []
    curve_rows: list[dict] = []
    for target in settings["targets"]:
        if target not in common.columns or common.empty:
            continue
        baseline_frame = _model_frame(common, target, load, load)
        baseline_deviance = np.nan
        if len(baseline_frame) >= minimum:
            try:
                baseline_result, _ = _fit_gam(baseline_frame, target, [load], cfg)
                baseline_deviance = _deviance_explained(baseline_result)
            except (PerfectSeparationError, ValueError, np.linalg.LinAlgError):
                baseline_deviance = np.nan

        for predictor in analysed_predictors(cfg, target, list(common.columns)):
            if _role(cfg, target, predictor) in {ROLE_CONDITIONING, ROLE_IDENTITY}:
                continue
            frame = _model_frame(common, target, predictor, load)
            row = {
                "target": target,
                "predictor": predictor,
                "scope": SCOPE_COMMON,
                "n": int(len(frame)),
            }
            if len(frame) < minimum or frame[predictor].std(ddof=0) <= 1e-12:
                result_rows.append({**row, "status": "too_few_rows", "trend": TREND_INSUFFICIENT})
                continue
            try:
                fitted, used = _fit_gam(frame, target, [load, predictor], cfg)
                partial, standard_error = fitted.partial_values(1)
            except (PerfectSeparationError, ValueError, np.linalg.LinAlgError) as error:
                # 殘差趨近 0（近乎確定性關係）或設計矩陣退化時 PIRLS 會失敗。
                # 記錄狀態而不是中止整輪檢驗。
                result_rows.append(
                    {**row, "status": f"fit_failed: {type(error).__name__}", "trend": TREND_INSUFFICIENT}
                )
                continue
            low = float(used[predictor].quantile(low_q))
            high = float(used[predictor].quantile(high_q))
            extracted = _curve_from_partial(
                used, predictor, partial, standard_error, low, high, points
            )
            if extracted is None:
                result_rows.append({**row, "status": "narrow_support", "trend": TREND_INSUFFICIENT})
                continue
            grid, curve, error = extracted
            classification = classify_curve(
                grid, curve, float(used[target].std(ddof=0)), cfg
            )
            deviance = _deviance_explained(fitted)
            result_rows.append(
                {
                    **row,
                    "status": "ok",
                    "rows_fitted": int(len(used)),
                    "deviance_explained": deviance,
                    "baseline_deviance_explained": baseline_deviance,
                    "incremental_deviance_explained": deviance - baseline_deviance,
                    "predictor_p05": low,
                    "predictor_p95": high,
                    **classification,
                }
            )
            for position, value in enumerate(grid):
                curve_rows.append(
                    {
                        "target": target,
                        "predictor": predictor,
                        "scope": SCOPE_COMMON,
                        "x": float(value),
                        "effect": float(curve[position]),
                        "ci95_low": float(curve[position] - 1.96 * error[position]),
                        "ci95_high": float(curve[position] + 1.96 * error[position]),
                    }
                )
    return pd.DataFrame(result_rows), pd.DataFrame(curve_rows)


def _role(cfg: dict, target: str, predictor: str) -> str:
    settings = _settings(cfg)
    if predictor == str(settings["load_control"]):
        return ROLE_CONDITIONING
    downstream = cfg.get("robustness", {}).get("target_downstream", {}).get(target, [])
    derived = cfg.get("preparation", {}).get("derived_features", {}).get(predictor, {})
    # load_ratio = elec_kw / 118 是精確恆等式，對功率目標不存在可檢驗的關聯。
    if (
        target == derived.get("left")
        and str(derived.get("operation", "")) == "divide_constant"
    ):
        return ROLE_IDENTITY
    if predictor in downstream:
        return ROLE_DOWNSTREAM
    return ROLE_PARAMETER


def _verdict_from_curve(direction: str, trend: str) -> str:
    """只有 GAM 曲線可用時的判定；用於條件變數與 theory ∩ 的項目。"""
    if trend in {TREND_INSUFFICIENT, ""}:
        return VERDICT_CURVE_MISSING
    if direction == "optimum":
        if trend == TREND_PEAK:
            return VERDICT_OPTIMUM_FOUND
        if trend == TREND_TROUGH:
            return VERDICT_OPTIMUM_INVERTED
        return VERDICT_OPTIMUM_ABSENT
    if direction == "up":
        if trend == TREND_UP:
            return VERDICT_MATCH
        if trend == TREND_DOWN:
            return VERDICT_CONFLICT
        return VERDICT_CURVE_MIXED
    if direction == "down":
        if trend == TREND_DOWN:
            return VERDICT_MATCH
        if trend == TREND_UP:
            return VERDICT_CONFLICT
        return VERDICT_CURVE_MIXED
    return VERDICT_AMBIGUOUS


def _consistency(rows: pd.DataFrame, scopes: list[str], primary_sign: float) -> tuple[str, bool]:
    """主規格方向與各敏感度規格是否一致；不顯著或缺樣本的規格不計入。"""
    disagreeing: list[str] = []
    compared = 0
    for scope in scopes:
        part = rows[rows["scope"] == scope]
        if part.empty:
            continue
        row = part.iloc[0]
        if row.get("status") != "ok" or row.get("direction") == "不顯著":
            continue
        value = float(row.get("effect_per_sd", np.nan))
        if not np.isfinite(value) or value == 0.0:
            continue
        compared += 1
        if (value > 0) != (primary_sign > 0):
            disagreeing.append(scope)
    if compared == 0:
        return "無可比規格", False
    if disagreeing:
        return "方向不一致：" + "、".join(disagreeing), False
    return f"方向一致（{compared} 個規格）", True


def compare_to_theory(
    mlr: pd.DataFrame,
    gam: pd.DataFrame,
    common: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    """逐列比對 docx 理論方向表，輸出可稽核的判定與判定理由。"""
    settings = _settings(cfg)
    primary = str(settings["primary_scope"])
    consistency_scopes = list(settings["consistency_scopes"])
    alpha = float(settings["fdr_alpha"])
    minimum_variation = float(
        cfg.get("robustness", {})
        .get("thresholds", {})
        .get("minimum_relative_variation", 0.0)
    )

    rows: list[dict] = []
    for target in settings["targets"]:
        for predictor in analysed_predictors(cfg, target, list(common.columns)):
            entry = theory_direction(cfg, target, predictor) or {}
            direction = str(entry.get("direction", ""))
            role = _role(cfg, target, predictor)
            variation = relative_variation(common, predictor) if not common.empty else np.nan
            subset = mlr[(mlr["target"] == target) & (mlr["predictor"] == predictor)]
            head = subset[subset["scope"] == primary]

            # 條件變數讀全負載範圍的曲線，其餘參數讀共同支撐內的偏效果曲線。
            gam_scope = SCOPE_FULL if role == ROLE_CONDITIONING else SCOPE_COMMON
            gam_row = gam[
                (gam["target"] == target)
                & (gam["predictor"] == predictor)
                & (gam["scope"] == gam_scope)
            ]
            gam_trend = str(gam_row.iloc[0]["trend"]) if not gam_row.empty else TREND_INSUFFICIENT
            gam_turning = (
                float(gam_row.iloc[0].get("turning_point", np.nan))
                if not gam_row.empty
                else np.nan
            )

            record = {
                "target": target,
                "target_label": _label(cfg, target),
                "predictor": predictor,
                "predictor_label": _label(cfg, predictor),
                "unit": _unit(cfg, predictor),
                "role": role,
                "theory_direction": direction,
                "theory_conditional": bool(entry.get("conditional", False)),
                "gam_trend": gam_trend,
                "gam_turning_point": gam_turning,
                "relative_variation": variation,
                "variation_ok": bool(np.isfinite(variation) and variation >= minimum_variation),
                # 一律先給空字串，讓 caution 欄在任何路徑下都存在。
                "caution": "",
            }

            if role == ROLE_IDENTITY:
                record["verdict"] = VERDICT_IDENTITY
                record["reason"] = "與目標互為確定性換算，方向由定義決定"
                record["caution"] = ""
                # 恆等式沒有擬合任何模型，曲線欄留白而不是「資料不足」。
                record["gam_trend"] = ""
                rows.append(record)
                continue

            if role == ROLE_CONDITIONING:
                # 條件變數估不出條件關聯（它就是被控制的東西），改以全負載範圍的
                # GAM 曲線判讀。∩ 只有在夠寬的負載範圍上才可能看得出來。
                record["verdict"] = _verdict_from_curve(direction, gam_trend)
                record["reason"] = (
                    f"無條件式 MLR 估計（本檢驗以此變數定義相同製冷條件）；"
                    f"全負載範圍 GAM 曲線判讀為「{gam_trend}」"
                )
                record["consistency"] = VERDICT_CONDITIONING
                record["caution"] = ""
                rows.append(record)
                continue

            if head.empty or head.iloc[0].get("status") != "ok":
                record["verdict"] = VERDICT_NO_DATA
                record["reason"] = str(head.iloc[0].get("status")) if not head.empty else "no_row"
                rows.append(record)
                continue

            row = head.iloc[0]
            effect = float(row["effect_per_sd"])
            record.update(
                {
                    "n": int(row["n"]),
                    "clusters": int(row.get("clusters", 0)),
                    "effect_per_sd": effect,
                    "effect_per_unit": float(row["effect_per_unit"]),
                    "ci95_low": float(row["ci95_low"]),
                    "ci95_high": float(row["ci95_high"]),
                    "q_value": float(row["q_value"]),
                    "observed_direction": str(row["direction"]),
                }
            )
            note, consistent = _consistency(subset, consistency_scopes, effect)
            record["consistency"] = note
            significant = np.isfinite(row["q_value"]) and float(row["q_value"]) < alpha

            if direction == "optimum":
                # ∩ 不能用線性項的顯著性判定，一律交給 GAM 曲線。
                record["verdict"] = _verdict_from_curve(direction, gam_trend)
                record["reason"] = f"GAM 曲線判讀為「{gam_trend}」"
            elif not significant:
                # 顯著性先判：理論標 ± 也要先知道「根本沒有可偵測的關聯」。
                record["verdict"] = VERDICT_INSIGNIFICANT
                record["reason"] = f"BH-FDR q = {row['q_value']:.4f} ≥ {alpha}"
            elif direction == "ambiguous":
                record["verdict"] = VERDICT_AMBIGUOUS
                record["reason"] = f"理論標示 ±；實測主規格為 {record['observed_direction']}；{note}"
            else:
                matches = (effect > 0) == (direction == "up")
                if matches and consistent:
                    record["verdict"] = VERDICT_MATCH
                elif matches:
                    record["verdict"] = VERDICT_PARTIAL_UNSTABLE
                elif consistent:
                    record["verdict"] = VERDICT_CONFLICT
                else:
                    record["verdict"] = VERDICT_PARTIAL_OPPOSITE
                record["reason"] = f"主規格 {record['observed_direction']}；{note}"

            if not record["variation_ok"]:
                record["caution"] = (
                    f"變動幅度不足（P1–P99／|中位數| = {variation:.3f} < {minimum_variation}）；"
                    "資料期間此參數幾乎未被調整，方向判定容易只反映量測噪音"
                )
            elif role == ROLE_DOWNSTREAM:
                record["caution"] = "此變數是目標的下游；方向可讀為伴隨關係，不可讀為可調驅動"
            else:
                record["caution"] = ""
            rows.append(record)
    return pd.DataFrame(rows)


def run_theory_check(
    analysis: pd.DataFrame,
    variables: list[str],
    cfg: dict,
) -> TheoryCheckResult:
    """P5 主流程：降頻 → 共同支撐 → MLR → GAM → 理論比對。"""
    settings = _settings(cfg)
    frequency = str(settings["frequency"])
    warnings: list[str] = []

    full = build_pooled_view(analysis, variables, cfg, frequency)
    common, support = common_support(full, cfg)
    if not support.overlaps:
        warnings.append(
            f"CH4／CH5 的 {support.load_control} 分位數區間沒有交集；"
            "common 規格為空，只有 full 規格可用。"
        )
    else:
        thin = [
            machine
            for machine, count in support.rows_by_machine.items()
            if count < int(settings["minimum_rows"])
        ]
        if thin:
            warnings.append(
                "共同支撐內樣本不足的機台：" + "、".join(sorted(thin))
                + f"（< {settings['minimum_rows']} 列），該機台的一致性判定不可採信。"
            )

    mlr = run_conditional_mlr(common, full, cfg)
    gam, curves = run_gam(common, cfg)
    load_gam, load_curves = run_load_curve(full, cfg)
    gam = pd.concat([gam, load_gam], ignore_index=True)
    curves = pd.concat([curves, load_curves], ignore_index=True)
    comparison = compare_to_theory(mlr, gam, common, cfg)
    return TheoryCheckResult(
        mlr=mlr,
        gam=gam,
        curves=curves,
        comparison=comparison,
        support=support,
        frequency=frequency,
        warnings=tuple(warnings),
    )
