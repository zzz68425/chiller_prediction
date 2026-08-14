"""配對探索用回歸曲線；不參與資料清洗，也不宣稱預測或因果效果。

後端保留 OLS、Huber 與 LOWESS，現行 Dashboard 只啟用單一 X／Y 的 OLS。
每一種方法都使用目前篩選後的完整有效配對；抽樣只發生在 Dashboard 畫圖時。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from statsmodels.nonparametric.smoothers_lowess import lowess

from .lag import segment_ids
from .prepare import MACHINE_COL

SUPPORTED_METHODS = ("ols", "huber", "lowess")
SUPPORTED_GROUPINGS = ("per_machine", "pooled")


@dataclass(frozen=True)
class RegressionResult:
    """適合 Streamlit 及未來 API／Grafana 共用的三張長表。"""

    curves: pd.DataFrame
    summary: pd.DataFrame
    residuals: pd.DataFrame
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _Fit:
    fitted: np.ndarray
    curve_x: np.ndarray
    curve_y: np.ndarray
    intercept: float
    slope: float
    formula: str


def _curve_grid(x: np.ndarray, points: int) -> np.ndarray:
    return np.linspace(float(np.min(x)), float(np.max(x)), max(2, points))


def _display_variable(cfg: dict, name: str) -> tuple[str, str]:
    """將程式欄名換成 Tagname 中文名稱與單位；未知欄位保留原名。"""
    item = cfg.get("variables", {}).get("metadata", {}).get(name, {})
    label = str(item.get("label", name))
    unit = str(item.get("unit", "—"))
    display = f"{label} ({unit})" if unit and unit != "—" else label
    return display, unit


def _formula(
    y_name: str,
    x_name: str,
    intercept: float,
    slope: float,
    y_unit: str = "—",
) -> str:
    """以 Y = a × X + b 順序顯示原始尺度 OLS 算式。"""
    sign = "+" if intercept >= 0 else "−"
    constant_unit = f" {y_unit}" if y_unit and y_unit != "—" else ""
    return (
        f"{y_name} = {slope:.6g} × {x_name} {sign} "
        f"{abs(intercept):.6g}{constant_unit}"
    )


def _fit_ols(x: np.ndarray, y: np.ndarray, points: int,
             x_name: str, y_name: str, y_unit: str = "—") -> _Fit:
    design = np.column_stack([np.ones(len(x)), x])
    intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    fitted = intercept + slope * x
    grid = _curve_grid(x, points)
    return _Fit(
        fitted=fitted,
        curve_x=grid,
        curve_y=intercept + slope * grid,
        intercept=float(intercept),
        slope=float(slope),
        formula=_formula(
            y_name, x_name, float(intercept), float(slope), y_unit
        ),
    )


def _fit_huber(x: np.ndarray, y: np.ndarray, points: int,
               x_name: str, y_name: str, epsilon: float) -> _Fit:
    """在標準化尺度擬合後轉回原始單位，避免量綱造成最佳化不穩定。"""
    x_mean, x_scale = float(x.mean()), float(x.std(ddof=0))
    y_mean, y_scale = float(y.mean()), float(y.std(ddof=0))
    if x_scale == 0 or y_scale == 0:
        raise ValueError("Huber 需要 X、Y 都有變異")
    x_standard = ((x - x_mean) / x_scale).reshape(-1, 1)
    y_standard = (y - y_mean) / y_scale
    model = HuberRegressor(
        epsilon=epsilon,
        alpha=0.0,
        fit_intercept=True,
        max_iter=1000,
        tol=1e-7,
    ).fit(x_standard, y_standard)
    slope = float(y_scale * model.coef_[0] / x_scale)
    intercept = float(y_mean + y_scale * model.intercept_ - slope * x_mean)
    fitted = intercept + slope * x
    grid = _curve_grid(x, points)
    return _Fit(
        fitted=fitted,
        curve_x=grid,
        curve_y=intercept + slope * grid,
        intercept=intercept,
        slope=slope,
        formula=_formula(y_name, x_name, intercept, slope),
    )


def _fit_lowess(x: np.ndarray, y: np.ndarray, points: int,
                frac: float, iterations: int) -> _Fit:
    span = float(np.max(x) - np.min(x))
    # delta 只減少相近 x 的重複局部擬合；所有有效配對仍進入 LOWESS 權重計算。
    delta = span / max(points, 2)
    fitted = np.asarray(
        lowess(
            y,
            x,
            frac=frac,
            it=iterations,
            delta=delta,
            is_sorted=False,
            missing="drop",
            return_sorted=False,
        ),
        dtype=float,
    )
    ordered = (
        pd.DataFrame({"x": x, "fitted": fitted})
        .groupby("x", as_index=False, observed=True)["fitted"]
        .mean()
        .sort_values("x")
    )
    grid = _curve_grid(x, points)
    curve = np.interp(grid, ordered["x"].to_numpy(), ordered["fitted"].to_numpy())
    return _Fit(
        fitted=fitted,
        curve_x=grid,
        curve_y=curve,
        intercept=float("nan"),
        slope=float("nan"),
        formula=f"LOWESS (frac={frac:g}, it={iterations})",
    )


def _residual_lag1(work: pd.DataFrame, residual: np.ndarray) -> float:
    """只在同機台且時間連續的相鄰桶估計殘差 lag-1。"""
    if len(work) < 3:
        return float("nan")
    segments = segment_ids(work[[MACHINE_COL]])
    valid = (segments[:-1] >= 0) & (segments[:-1] == segments[1:])
    left, right = residual[:-1][valid], residual[1:][valid]
    if len(left) < 3 or left.std() == 0 or right.std() == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _metrics(y: np.ndarray, fitted: np.ndarray) -> tuple[float, float, float]:
    residual = y - fitted
    total = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - float(np.sum(residual**2)) / total if total > 0 else np.nan
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual**2)))
    return r_squared, mae, rmse


def fit_pair_regression(
    frame: pd.DataFrame,
    x_name: str,
    y_name: str,
    method: str,
    grouping: str,
    cfg: dict,
) -> RegressionResult:
    """對目前篩選後資料擬合一種方法，預設由呼叫端選擇分機台或 pooled。"""
    method = method.lower()
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"不支援的回歸方法：{method}")
    if grouping not in SUPPORTED_GROUPINGS:
        raise ValueError(f"不支援的分組方式：{grouping}")
    if x_name == y_name:
        raise ValueError("回歸的 X 與 Y 不可相同")
    missing = [c for c in (MACHINE_COL, x_name, y_name) if c not in frame.columns]
    if missing:
        raise ValueError(f"回歸資料缺少欄位：{missing}")

    settings = cfg["regression"]
    x_display, _ = _display_variable(cfg, x_name)
    y_display, y_unit = _display_variable(cfg, y_name)
    points = int(settings["curve_points"])
    minimum = int(settings["minimum_rows"])
    source = frame[[MACHINE_COL, x_name, y_name]].replace([np.inf, -np.inf], np.nan)
    source = source.dropna(subset=[x_name, y_name]).sort_index(kind="stable")
    groups = (
        list(source.groupby(MACHINE_COL, observed=True, sort=True))
        if grouping == "per_machine"
        else [("pooled", source)]
    )

    curve_rows: list[dict] = []
    summary_rows: list[dict] = []
    residual_rows: list[dict] = []
    warnings: list[str] = []
    for group_name, work in groups:
        label = str(group_name)
        n = len(work)
        status = "ok"
        if n < minimum:
            status = "insufficient_rows"
            warnings.append(f"{label}: 有效配對 {n} < {minimum}，未擬合")
        elif work[x_name].nunique() < 2:
            status = "constant_x"
            warnings.append(f"{label}: X 沒有變異，未擬合")
        elif work[y_name].nunique() < 2:
            status = "constant_y"
            warnings.append(f"{label}: Y 沒有變異，未擬合")

        if status != "ok":
            summary_rows.append(
                {
                    "method": method,
                    "grouping": grouping,
                    "group": label,
                    "n": n,
                    "intercept": np.nan,
                    "slope": np.nan,
                    "formula": "—",
                    "r_squared": np.nan,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "residual_mean": np.nan,
                    "residual_std": np.nan,
                    "residual_lag1": np.nan,
                    "status": status,
                }
            )
            continue

        x = work[x_name].to_numpy(float)
        y = work[y_name].to_numpy(float)
        if method == "ols":
            fit = _fit_ols(x, y, points, x_display, y_display, y_unit)
        elif method == "huber":
            fit = _fit_huber(
                x, y, points, x_name, y_name, float(settings["huber_epsilon"])
            )
        else:
            fit = _fit_lowess(
                x,
                y,
                points,
                float(settings["lowess_frac"]),
                int(settings["lowess_iterations"]),
            )

        residual = y - fit.fitted
        r_squared, mae, rmse = _metrics(y, fit.fitted)
        summary_rows.append(
            {
                "method": method,
                "grouping": grouping,
                "group": label,
                "n": n,
                "intercept": fit.intercept,
                "slope": fit.slope,
                "formula": fit.formula,
                "r_squared": r_squared,
                "mae": mae,
                "rmse": rmse,
                "residual_mean": float(residual.mean()),
                "residual_std": float(residual.std(ddof=0)),
                "residual_lag1": _residual_lag1(work, residual),
                "status": status,
            }
        )
        curve_rows.extend(
            {
                "method": method,
                "grouping": grouping,
                "group": label,
                "x_value": float(x_value),
                "y_fitted": float(y_fitted),
            }
            for x_value, y_fitted in zip(fit.curve_x, fit.curve_y, strict=True)
        )
        timestamps = pd.DatetimeIndex(work.index)
        residual_rows.extend(
            {
                "timestamp": timestamp,
                "method": method,
                "grouping": grouping,
                "group": label,
                "machine": str(machine),
                "x_value": float(x_value),
                "y_actual": float(actual),
                "y_fitted": float(predicted),
                "residual": float(error),
            }
            for timestamp, machine, x_value, actual, predicted, error in zip(
                timestamps,
                work[MACHINE_COL].astype(str),
                x,
                y,
                fit.fitted,
                residual,
                strict=True,
            )
        )

    curve_columns = ["method", "grouping", "group", "x_value", "y_fitted"]
    summary_columns = [
        "method", "grouping", "group", "n", "intercept", "slope", "formula",
        "r_squared", "mae", "rmse", "residual_mean", "residual_std",
        "residual_lag1", "status",
    ]
    residual_columns = [
        "timestamp", "method", "grouping", "group", "machine", "x_value",
        "y_actual", "y_fitted", "residual",
    ]
    return RegressionResult(
        curves=pd.DataFrame(curve_rows, columns=curve_columns),
        summary=pd.DataFrame(summary_rows, columns=summary_columns),
        residuals=pd.DataFrame(residual_rows, columns=residual_columns),
        warnings=tuple(warnings),
    )
