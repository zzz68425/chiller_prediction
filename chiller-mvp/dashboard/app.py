"""冰水主機 value 相關性互動式 Dashboard。"""

from __future__ import annotations

import hashlib
import sys
from datetime import timedelta
from pathlib import Path

# Streamlit 以檔案路徑啟動時只保證 dashboard/ 在 sys.path；先加入專案根目錄，
# 讓 `streamlit run` 與 `python -m streamlit run` 都能匯入同層的 src package。
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from src.analysis.basic import corr_matrices
from src.analysis.explore import (
    deterministic_sample,
    filter_period_and_machines,
    resampled_view,
)
from src.analysis.prepare import (
    COMPLETENESS_COL,
    MACHINE_COL,
    N_SAMPLES_COL,
    validate_analysis_frame,
)
from src.analysis.model_validation import (
    ModelValidationResult,
    default_predictors,
    fit_model_validation,
    predict_fixed_load_scenario,
    selectable_predictors,
    validate_model_selection,
)
from src.analysis.gam_trend import (
    GamTrendResult,
    GamTrendSupport,
    fit_parameter_gam_trend,
    parameter_gam_support,
)
from src.analysis.xgb_trend import (
    XgbTrendResult,
    fit_parameter_xgb_trend,
    parameter_xgb_support,
)
from src.analysis.load_ratio_trend import (
    PowerLoadRatioTrendResult,
    fit_power_load_ratio_trend,
    parameter_power_load_ratio_support,
)
from src.analysis.regression import RegressionResult, fit_pair_regression
from src.analysis.robustness import (
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
    DashboardBlocks,
    THEORY_CONFLICT,
    candidate_pool,
    fit_dashboard_blocks,
)
from src.preprocess.common import PROJECT_ROOT, duration_seconds, load_config, resolve
from src.query import QueryResult, QuerySpec, execute_view_query

CONFIG_PATH = PROJECT_ROOT / "config" / "analysis.yaml"


@st.cache_data(show_spinner=False)
def load_analysis(path: str, modified_ns: int) -> pd.DataFrame:
    del modified_ns  # 只用來讓檔案更新時 cache key 改變
    return pd.read_parquet(path)


@st.cache_data(show_spinner="計算回歸曲線…")
def cached_regression(
    path: str,
    modified_ns: int,
    start: str,
    end_exclusive: str,
    machines: tuple[str, ...],
    frequency: str,
    x: str,
    y: str,
    method: str,
    grouping: str,
) -> RegressionResult:
    """快取鍵完整包含資料版本與所有篩選條件。"""
    cfg = load_config(CONFIG_PATH)
    frame = load_analysis(path, modified_ns)
    selected = filter_period_and_machines(
        frame, pd.Timestamp(start), pd.Timestamp(end_exclusive), list(machines)
    )
    view = resampled_view(selected, frequency, list(cfg["variables"]["primary"]), cfg)
    return fit_pair_regression(view, x, y, method, grouping, cfg)


@st.cache_resource(show_spinner="訓練 MLR 與 XGBoost，並執行時間外驗證…")
def cached_model_validation(
    path: str,
    modified_ns: int,
    start: str,
    end_exclusive: str,
    machines: tuple[str, ...],
    frequency: str,
    target: str,
    predictors: tuple[str, ...],
    hac_hours: int,
) -> ModelValidationResult:
    """模型只在資料版本或完整設定改變時重訓。"""
    cfg = load_config(CONFIG_PATH)
    frame = load_analysis(path, modified_ns)
    selected = filter_period_and_machines(
        frame, pd.Timestamp(start), pd.Timestamp(end_exclusive), list(machines)
    )
    view = resampled_view(
        selected,
        frequency,
        list(cfg["variables"]["primary"]),
        cfg,
    )
    return fit_model_validation(
        view,
        target,
        list(predictors),
        frequency,
        hac_hours,
        cfg,
    )


@st.cache_data(show_spinner="估計係數並執行後台穩健性檢驗…")
def cached_dashboard_blocks(
    path: str,
    modified_ns: int,
    start: str,
    end_exclusive: str,
    machine: str,
    frequency: str,
    target: str,
    predictors: tuple[str, ...],
) -> DashboardBlocks:
    """同製冷量條件模型只在資料範圍或看板設定改變時重算。"""
    cfg = load_config(CONFIG_PATH)
    frame = load_analysis(path, modified_ns)
    selected = filter_period_and_machines(
        frame, pd.Timestamp(start), pd.Timestamp(end_exclusive), [machine]
    )
    return fit_dashboard_blocks(
        selected, target, list(predictors), frequency, machine, cfg
    )


@st.cache_data(show_spinner=False)
def cached_gam_trend_support(
    path: str,
    modified_ns: int,
    start: str,
    end_exclusive: str,
    machine: str,
    target: str,
    predictor: str,
) -> GamTrendSupport:
    """取得與 GAM complete-case 相同的可選製冷量範圍。"""
    cfg = load_config(CONFIG_PATH)
    frame = load_analysis(path, modified_ns)
    selected = filter_period_and_machines(
        frame, pd.Timestamp(start), pd.Timestamp(end_exclusive), [machine]
    )
    return parameter_gam_support(selected, target, predictor, machine, cfg)


@st.cache_data(show_spinner="估計同製冷量 GAM 趨勢…")
def cached_gam_trend(
    path: str,
    modified_ns: int,
    start: str,
    end_exclusive: str,
    machine: str,
    target: str,
    predictor: str,
    fixed_load_kw: float,
) -> GamTrendResult:
    """依目前日期、機台、目標、參數及固定負載建立單一 GAM 曲線。"""
    cfg = load_config(CONFIG_PATH)
    frame = load_analysis(path, modified_ns)
    selected = filter_period_and_machines(
        frame, pd.Timestamp(start), pd.Timestamp(end_exclusive), [machine]
    )
    return fit_parameter_gam_trend(
        selected,
        target,
        predictor,
        machine,
        fixed_load_kw,
        cfg,
    )


@st.cache_data(show_spinner=False)
def cached_xgb_trend_support(
    path: str,
    modified_ns: int,
    start: str,
    end_exclusive: str,
    machine: str,
    target: str,
    predictor: str,
) -> GamTrendSupport:
    """取得 XGBoost complete-case 與時間切分可支撐的製冷量範圍。"""
    cfg = load_config(CONFIG_PATH)
    frame = load_analysis(path, modified_ns)
    selected = filter_period_and_machines(
        frame, pd.Timestamp(start), pd.Timestamp(end_exclusive), [machine]
    )
    return parameter_xgb_support(selected, target, predictor, machine, cfg)


@st.cache_resource(show_spinner="訓練並驗證同製冷量 XGBoost 趨勢…")
def cached_xgb_trend(
    path: str,
    modified_ns: int,
    start: str,
    end_exclusive: str,
    machine: str,
    target: str,
    predictor: str,
    fixed_load_kw: float,
) -> XgbTrendResult:
    """依目前日期、機台、目標、參數及固定負載建立 XGBoost 曲線。"""
    cfg = load_config(CONFIG_PATH)
    frame = load_analysis(path, modified_ns)
    selected = filter_period_and_machines(
        frame, pd.Timestamp(start), pd.Timestamp(end_exclusive), [machine]
    )
    return fit_parameter_xgb_trend(
        selected,
        target,
        predictor,
        machine,
        fixed_load_kw,
        cfg,
    )


@st.cache_data(show_spinner=False)
def cached_power_load_ratio_support(
    path: str,
    modified_ns: int,
    start: str,
    end_exclusive: str,
    machine: str,
    target: str,
) -> GamTrendSupport:
    """取得電功率負載率公式曲線可支撐的固定製冷量範圍。"""
    cfg = load_config(CONFIG_PATH)
    frame = load_analysis(path, modified_ns)
    selected = filter_period_and_machines(
        frame, pd.Timestamp(start), pd.Timestamp(end_exclusive), [machine]
    )
    return parameter_power_load_ratio_support(selected, target, machine, cfg)


@st.cache_data(show_spinner="計算電功率負載率定義曲線…")
def cached_power_load_ratio_trend(
    path: str,
    modified_ns: int,
    start: str,
    end_exclusive: str,
    machine: str,
    target: str,
    fixed_load_kw: float,
) -> PowerLoadRatioTrendResult:
    """依 kW / 118 定義直接建立曲線，不擬合 GAM／XGBoost。"""
    cfg = load_config(CONFIG_PATH)
    frame = load_analysis(path, modified_ns)
    selected = filter_period_and_machines(
        frame, pd.Timestamp(start), pd.Timestamp(end_exclusive), [machine]
    )
    return fit_power_load_ratio_trend(
        selected,
        target,
        machine,
        fixed_load_kw,
        cfg,
    )


@st.cache_data(show_spinner="DuckDB 查詢中…")
def cached_duckdb_view(
    path: str,
    modified_ns: int,
    columns: tuple[str, ...],
    start: str,
    end_exclusive: str,
    machines: tuple[str, ...],
    frequency: str,
    order_by: str,
    descending: bool,
    row_limit: int,
    page_size: int,
    offset: int,
    minimum_completeness: float,
    filter_column: str | None,
    filter_operator: str | None,
    filter_value: float | None,
    allowed_columns: tuple[str, ...],
) -> QueryResult:
    """以 parquet 修改時間及完整查詢規格作為 DuckDB cache key。"""
    del modified_ns
    spec = QuerySpec(
        columns=columns,
        start=pd.Timestamp(start),
        end_exclusive=pd.Timestamp(end_exclusive),
        machines=machines,
        frequency=frequency,
        order_by=order_by,
        descending=descending,
        row_limit=row_limit,
        page_size=page_size,
        offset=offset,
        minimum_completeness=minimum_completeness,
        filter_column=filter_column,
        filter_operator=filter_operator,
        filter_value=filter_value,
    )
    return execute_view_query(path, spec, set(allowed_columns))


def _format_metric(value: float) -> str:
    return "—" if not np.isfinite(value) else f"{value:+.3f}"


def _variable_display(cfg: dict, variable: str) -> str:
    """顯示程式欄名對應的實際量測名稱與單位。"""
    item = cfg.get("variables", {}).get("metadata", {}).get(variable, {})
    label = str(item.get("label", variable))
    unit = str(item.get("unit", "—"))
    return f"{label} ({unit})" if unit and unit != "—" else label


def _threshold_annotation(cfg: dict, variable: str) -> dict[str, object] | None:
    """回傳 plot-only threshold；沒有設定時不自行補 0 或其他值。"""
    if cfg.get("thresholds", {}).get("mode") != "plot_only":
        return None
    item = cfg.get("variables", {}).get("metadata", {}).get(variable, {})
    threshold = item.get("threshold")
    if not isinstance(threshold, dict) or "value" not in threshold:
        return None
    value = float(threshold["value"])
    if not np.isfinite(value):
        return None
    unit = str(threshold.get("unit", item.get("unit", ""))).strip()
    kind = str(threshold.get("kind", "threshold"))
    kind_label = "Threshold 上限" if kind == "upper" else "Threshold"
    unit_text = f" {unit}" if unit else ""
    return {
        "value": value,
        "label": f"{kind_label}：{item.get('label', variable)} = {value:g}{unit_text}",
        "kind": kind,
        "unit": unit,
    }


def _threshold_domain(values: np.ndarray, threshold: dict[str, object] | None):
    """Threshold 存在時替座標軸保留 5% 邊界；不改回歸曲線資料範圍。"""
    if threshold is None:
        return alt.Undefined
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    combined = np.append(finite, float(threshold["value"]))
    low, high = float(np.min(combined)), float(np.max(combined))
    span = high - low
    padding = span * 0.05 if span > 0 else max(abs(high) * 0.05, 1.0)
    return [low - padding, high + padding]


def _date_range(frame: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    return frame.index.min().normalize(), frame.index.max().normalize()


def _complete_pair_table(view: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """建立未抽樣配對表，保留時間桶的樣本數與完整率。"""
    columns = [MACHINE_COL, x, y, N_SAMPLES_COL, COMPLETENESS_COL]
    table = view[columns].dropna(subset=[x, y]).reset_index()
    table = table.rename(columns={table.columns[0]: "timestamp"})
    return table.sort_values(["timestamp", MACHINE_COL], kind="stable").reset_index(
        drop=True
    )


def _page_rows(
    frame: pd.DataFrame,
    page: int,
    page_size: int,
) -> tuple[pd.DataFrame, int, int, int]:
    """回傳指定頁、總頁數及 1-based 起訖列；所有頁合併後不遺漏資料。"""
    if page_size < 1:
        raise ValueError("page_size 必須大於 0")
    total_pages = max((len(frame) + page_size - 1) // page_size, 1)
    if not 1 <= page <= total_pages:
        raise ValueError(f"page 必須介於 1 與 {total_pages} 之間")
    start = (page - 1) * page_size
    stop = min(start + page_size, len(frame))
    first_row = start + 1 if len(frame) else 0
    return frame.iloc[start:stop].copy(), total_pages, first_row, stop


def _widget_key(prefix: str, *parts: object) -> str:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return f"{prefix}_{hashlib.sha1(payload).hexdigest()[:12]}"


def _timestamp_query_table(
    view: pd.DataFrame,
    selected_variables: list[str],
) -> pd.DataFrame:
    """建立時間趨勢與完整查詢表；不因量測缺值刪除整個時間桶。"""
    variables = list(dict.fromkeys(selected_variables))
    columns = [MACHINE_COL, *variables, N_SAMPLES_COL, COMPLETENESS_COL]
    table = view[columns].reset_index()
    table = table.rename(columns={table.columns[0]: "timestamp"})
    return table.sort_values(["timestamp", MACHINE_COL], kind="stable").reset_index(
        drop=True
    )


def _sample_timeseries_points(frame: pd.DataFrame, maximum: int) -> pd.DataFrame:
    """依機台與變數平均分配繪圖點數，避免長時間範圍壓垮瀏覽器。"""
    if maximum < 1:
        raise ValueError("maximum 必須大於 0")
    if len(frame) <= maximum:
        return frame

    groups = [
        group.sort_values("timestamp", kind="stable")
        for _, group in frame.groupby([MACHINE_COL, "variable"], sort=True)
    ]
    base, remainder = divmod(maximum, len(groups))
    sampled: list[pd.DataFrame] = []
    for position, group in enumerate(groups):
        allocation = base + (1 if position < remainder else 0)
        if allocation:
            sampled.append(deterministic_sample(group, allocation))
    if not sampled:
        return frame.iloc[0:0].copy()
    return pd.concat(sampled, ignore_index=True).sort_values(
        ["timestamp", MACHINE_COL, "variable"], kind="stable"
    )


def _timeseries_segments(frame: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """替每條線建立連續區段；缺值或缺少時間桶後必須另起線段。"""
    expected = pd.to_timedelta(duration_seconds(frequency), unit="s")
    segmented: list[pd.DataFrame] = []
    for (machine, variable), group in frame.groupby(
        [MACHINE_COL, "variable"], sort=True
    ):
        group = group.sort_values("timestamp", kind="stable").copy()
        valid = group["value"].notna()
        follows_missing = ~valid.shift(fill_value=False)
        timestamp_gap = group["timestamp"].diff().gt(expected)
        segment_number = (follows_missing | timestamp_gap | ~valid).cumsum()
        group["line_segment"] = (
            str(machine)
            + "|"
            + str(variable)
            + "|"
            + segment_number.astype(str)
        )
        segmented.append(group)
    if not segmented:
        return frame.assign(line_segment=pd.Series(dtype="string"))
    return pd.concat(segmented, ignore_index=True)


def _timestamp_long(
    view: pd.DataFrame,
    selected_variables: list[str],
    frequency: str,
    cfg: dict,
) -> pd.DataFrame:
    """建立繪圖長表，保留原始值、單位與不跨缺口的線段識別。"""
    table = _timestamp_query_table(view, selected_variables)
    long = table.melt(
        id_vars=["timestamp", MACHINE_COL],
        value_vars=selected_variables,
        var_name="variable",
        value_name="value",
    )
    long = _timeseries_segments(long, frequency)
    metadata = cfg.get("variables", {}).get("metadata", {})
    display_names = {
        variable: _variable_display(cfg, variable)
        for variable in selected_variables
    }
    units = {
        variable: str(metadata.get(variable, {}).get("unit", "—"))
        for variable in selected_variables
    }
    long["variable_label"] = long["variable"].map(display_names)
    long["unit"] = long["variable"].map(units)
    return long


def _standardize_timeseries(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """在每個 ``machine × variable`` 內計算 Z-score，不改寫原始值。"""
    standardized = frame.copy()
    grouped = standardized.groupby([MACHINE_COL, "variable"], sort=False)["value"]
    means = grouped.transform("mean")
    standard_deviations = grouped.transform(lambda values: values.std(ddof=0))
    usable = standard_deviations.gt(0) & np.isfinite(standard_deviations)
    standardized["z_value"] = (
        (standardized["value"] - means) / standard_deviations
    ).where(usable)

    warnings: list[str] = []
    summary = (
        standardized.dropna(subset=["value"])
        .groupby([MACHINE_COL, "variable_label"], sort=True)["value"]
        .agg(["count", lambda values: values.std(ddof=0)])
        .reset_index()
    )
    summary.columns = [MACHINE_COL, "variable_label", "count", "std"]
    unusable = summary[~summary["std"].gt(0) | ~np.isfinite(summary["std"])]
    for row in unusable.itertuples(index=False):
        warnings.append(
            f"{row.machine}／{row.variable_label} 沒有變異或資料不足，無法計算 Z-score。"
        )
    return standardized, warnings


def _timeseries_palette(cfg: dict) -> dict[str, str]:
    """回傳固定的變數色盤，選取順序改變時顏色不漂移。"""
    palette = [
        "#2698A8",
        "#43B929",
        "#A818C7",
        "#2463DC",
        "#E07A1F",
        "#D33F49",
        "#7B61A8",
        "#6B7280",
        "#00876C",
        "#B7791F",
    ]
    all_variables = list(
        dict.fromkeys(
            [
                *cfg["variables"]["primary"],
                *cfg["variables"].get("timeseries_extra", []),
            ]
        )
    )
    return {
        variable: palette[position % len(palette)]
        for position, variable in enumerate(all_variables)
    }


def _timeseries_color(
    cfg: dict,
    selected_variables: list[str],
) -> alt.Color:
    """建立 Altair 變數顏色編碼。"""
    color_by_variable = _timeseries_palette(cfg)
    display_names = {
        variable: _variable_display(cfg, variable)
        for variable in selected_variables
    }
    return alt.Color(
        "variable_label:N",
        title="變數",
        scale=alt.Scale(
            domain=[display_names[variable] for variable in selected_variables],
            range=[color_by_variable[variable] for variable in selected_variables],
        ),
    )


def _timestamp_chart(
    view: pd.DataFrame,
    selected_variables: list[str],
    mode: str,
    frequency: str,
    cfg: dict,
    maximum: int,
) -> tuple[object | None, int, int, list[str]]:
    """建立標準化疊圖、原始值分圖或最多雙軸的 timestamp 圖。"""
    if not selected_variables:
        return None, 0, 0, []
    if mode == "dual_axis" and len(selected_variables) > 2:
        raise ValueError("雙軸原始值模式最多只能選擇兩個變數")
    if mode not in {"standardized", "faceted", "dual_axis"}:
        raise ValueError(f"未知的 timestamp 顯示模式：{mode}")

    long = _timestamp_long(view, selected_variables, frequency, cfg)
    warnings: list[str] = []
    value_field = "value"
    if mode == "standardized":
        long, warnings = _standardize_timeseries(long)
        value_field = "z_value"
    valid_long = long.dropna(subset=[value_field]).copy()
    total = len(valid_long)
    if valid_long.empty:
        return None, 0, 0, warnings
    plotted_frame = _sample_timeseries_points(valid_long, maximum)

    x_axis = alt.X(
        "timestamp:T",
        title="timestamp（時間桶起點）",
        axis=alt.Axis(format="%Y-%m-%d %H:%M", labelOverlap=True),
    )
    color = _timeseries_color(cfg, selected_variables)
    stroke_dash = alt.StrokeDash(f"{MACHINE_COL}:N", title="機台")
    original_tooltip = [
        alt.Tooltip("timestamp:T", title="timestamp", format="%Y-%m-%d %H:%M:%S"),
        alt.Tooltip(f"{MACHINE_COL}:N", title="機台"),
        alt.Tooltip("variable_label:N", title="變數"),
        alt.Tooltip("value:Q", title="原始值", format=".5g"),
        alt.Tooltip("unit:N", title="單位"),
    ]

    if mode == "standardized":
        chart = (
            alt.Chart(plotted_frame)
            .mark_line(strokeWidth=1.6, clip=True)
            .encode(
                x=x_axis,
                y=alt.Y("z_value:Q", title="Z-score（各機台、各變數）"),
                color=color,
                strokeDash=stroke_dash,
                detail=[alt.Detail("line_segment:N")],
                tooltip=[
                    *original_tooltip,
                    alt.Tooltip("z_value:Q", title="Z-score", format="+.3f"),
                ],
            )
            .properties(height=520)
            .interactive(bind_y=False)
        )
        return chart, len(plotted_frame), total, warnings

    if mode == "faceted":
        chart = (
            alt.Chart(plotted_frame)
            .mark_line(strokeWidth=1.5, clip=True)
            .encode(
                x=x_axis,
                y=alt.Y("value:Q", title="原始值", scale=alt.Scale(zero=False)),
                row=alt.Row(
                    "variable_label:N",
                    title=None,
                    header=alt.Header(
                        labelAngle=0,
                        labelAlign="left",
                        labelFontSize=13,
                        labelFontWeight="bold",
                    ),
                ),
                color=color,
                strokeDash=stroke_dash,
                detail=[alt.Detail("line_segment:N")],
                tooltip=original_tooltip,
            )
            .properties(height=180)
            .resolve_scale(y="independent")
            .interactive(bind_y=False)
        )
        return chart, len(plotted_frame), total, warnings

    display_names = {
        variable: _variable_display(cfg, variable)
        for variable in selected_variables
    }
    color_by_variable = _timeseries_palette(cfg)
    layers: list[alt.Chart] = []
    for position, variable in enumerate(selected_variables):
        axis = alt.Axis(
            orient="left" if position == 0 else "right",
            titleColor=color_by_variable[variable],
        )
        layers.append(
            alt.Chart(plotted_frame[plotted_frame["variable"] == variable])
            .mark_line(strokeWidth=1.6, clip=True)
            .encode(
                x=x_axis,
                y=alt.Y("value:Q", title=display_names[variable], axis=axis),
                color=color,
                strokeDash=stroke_dash,
                detail=[alt.Detail("line_segment:N")],
                tooltip=original_tooltip,
            )
        )
    chart = (
        alt.layer(*layers)
        .resolve_scale(y="independent")
        .properties(height=520)
        .interactive(bind_y=False)
    )
    return chart, len(plotted_frame), total, warnings


def _regression_chart(
    view: pd.DataFrame,
    result: RegressionResult,
    x: str,
    y: str,
    x_label: str,
    y_label: str,
    cfg: dict,
    maximum: int,
) -> tuple[alt.LayerChart, int]:
    points = view[[MACHINE_COL, x, y]].dropna().rename(
        columns={x: "x_value", y: "y_actual"}
    )
    index_name = points.index.name or "index"
    points = (
        deterministic_sample(points, maximum)
        .reset_index()
        .rename(columns={index_name: "timestamp"})
    )
    points["series"] = points[MACHINE_COL].astype(str)
    curves = result.curves.copy()
    curves["series"] = curves["group"].astype(str)
    x_threshold = _threshold_annotation(cfg, x)
    y_threshold = _threshold_annotation(cfg, y)
    x_domain = _threshold_domain(points["x_value"].to_numpy(float), x_threshold)
    y_domain = _threshold_domain(
        np.concatenate(
            [
                points["y_actual"].to_numpy(float),
                curves["y_fitted"].to_numpy(float),
            ]
        ),
        y_threshold,
    )

    scatter = (
        alt.Chart(points)
        .mark_circle(size=24, opacity=0.28)
        .encode(
            x=alt.X("x_value:Q", title=x_label, scale=alt.Scale(domain=x_domain)),
            y=alt.Y("y_actual:Q", title=y_label, scale=alt.Scale(domain=y_domain)),
            color=alt.Color("series:N", title="資料／曲線"),
            tooltip=[
                alt.Tooltip("timestamp:T", title="時間"),
                alt.Tooltip(f"{MACHINE_COL}:N", title="機台"),
                alt.Tooltip("x_value:Q", title=x_label, format=".4g"),
                alt.Tooltip("y_actual:Q", title=y_label, format=".4g"),
            ],
        )
    )
    regression_line = (
        alt.Chart(curves)
        .mark_line(size=3)
        .encode(
            x=alt.X("x_value:Q", title=x_label, scale=alt.Scale(domain=x_domain)),
            y=alt.Y("y_fitted:Q", title=y_label, scale=alt.Scale(domain=y_domain)),
            color=alt.Color("series:N", title="資料／曲線"),
            tooltip=[
                alt.Tooltip("group:N", title="模型群組"),
                alt.Tooltip("x_value:Q", title=x_label, format=".4g"),
                alt.Tooltip("y_fitted:Q", title="擬合值", format=".4g"),
            ],
        )
    )
    layers: list[alt.Chart] = [scatter, regression_line]
    threshold_style = cfg.get("thresholds", {})
    line_color = str(threshold_style.get("line_color", "#DC2626"))
    line_dash = [int(value) for value in threshold_style.get("line_dash", [8, 5])]

    if x_threshold is not None:
        source = pd.DataFrame(
            {
                "threshold": [x_threshold["value"]],
                "threshold_label": [x_threshold["label"]],
            }
        )
        layers.append(
            alt.Chart(source)
            .mark_rule(color=line_color, strokeDash=line_dash, strokeWidth=2)
            .encode(
                x=alt.X("threshold:Q"),
                tooltip=[alt.Tooltip("threshold_label:N", title="X threshold")],
            )
        )
        layers.append(
            alt.Chart(source)
            .mark_text(
                color=line_color,
                align="right",
                baseline="top",
                dx=-6,
                dy=5,
                fontWeight="bold",
            )
            .encode(
                x=alt.X("threshold:Q"),
                y=alt.value(14),
                text="threshold_label:N",
            )
        )

    if y_threshold is not None:
        source = pd.DataFrame(
            {
                "threshold": [y_threshold["value"]],
                "threshold_label": [y_threshold["label"]],
            }
        )
        layers.append(
            alt.Chart(source)
            .mark_rule(color=line_color, strokeDash=line_dash, strokeWidth=2)
            .encode(
                y=alt.Y("threshold:Q"),
                tooltip=[alt.Tooltip("threshold_label:N", title="Y threshold")],
            )
        )
        layers.append(
            alt.Chart(source)
            .mark_text(
                color=line_color,
                align="left",
                baseline="bottom",
                dx=8,
                dy=-5,
                fontWeight="bold",
            )
            .encode(
                x=alt.value(8),
                y=alt.Y("threshold:Q"),
                text="threshold_label:N",
            )
        )

    return alt.layer(*layers).properties(height=500).interactive(), len(points)


def _residual_charts(
    result: RegressionResult,
    maximum: int,
) -> tuple[alt.LayerChart, alt.LayerChart]:
    residuals = deterministic_sample(result.residuals, maximum).copy()
    zero = alt.Chart(pd.DataFrame({"zero": [0.0]})).mark_rule(
        color="#737373", strokeDash=[5, 4]
    ).encode(y="zero:Q")
    residual_scatter = (
        alt.Chart(residuals)
        .mark_circle(size=20, opacity=0.3)
        .encode(
            x=alt.X("y_fitted:Q", title="擬合值"),
            y=alt.Y("residual:Q", title="殘差 (實際 − 擬合)"),
            color=alt.Color("machine:N", title="機台"),
            tooltip=[
                alt.Tooltip("timestamp:T", title="時間"),
                alt.Tooltip("machine:N", title="機台"),
                alt.Tooltip("y_fitted:Q", title="擬合值", format=".4g"),
                alt.Tooltip("residual:Q", title="殘差", format=".4g"),
            ],
        )
        .properties(height=320)
    )
    residual_time = (
        alt.Chart(residuals)
        .mark_line(opacity=0.65, strokeWidth=1)
        .encode(
            x=alt.X("timestamp:T", title="時間"),
            y=alt.Y("residual:Q", title="殘差 (實際 − 擬合)"),
            color=alt.Color("machine:N", title="機台"),
            detail="machine:N",
            tooltip=[
                alt.Tooltip("timestamp:T", title="時間"),
                alt.Tooltip("machine:N", title="機台"),
                alt.Tooltip("residual:Q", title="殘差", format=".4g"),
            ],
        )
        .properties(height=320)
    )
    return residual_scatter + zero, residual_time + zero


def _query_column_display(cfg: dict, column: str) -> str:
    """資料檢視表使用的 SQL-like 短欄名與原始單位。"""
    labels = {
        "timestamp": "Time",
        MACHINE_COL: "Machine",
        "cop": "COP (#)",
        "thermal_kw": "Cooling kW (kW)",
        "flow": "CHW Flow (m³/Hr)",
        "chrt": "CHWR (°C)",
        "chst": "CHWS (°C)",
        "chw_delta_t": "CHW ΔT (°C)",
        "cwrt": "CWR (°C)",
        "cwst": "CWS (°C)",
        "cw_delta_t": "CW ΔT (°C)",
        "h_p": "High P (kg/m³)",
        "l_p": "Low P (kg/m³)",
        "refrigerant_compression_ratio": "Compression Ratio (#)",
        "refrigerant_pressure_delta": "Refrigerant ΔP (kg/m³)",
        "cond_sat_t": "Condensing Sat. T (°C)",
        "evap_sat_t": "Evaporating Sat. T (°C)",
        "refrigerant_lift": "Refrigerant Lift (°C)",
        "elec_kw": "Chiller kW (kW)",
        "load_ratio": "Load Ratio (#; 1 = 100%)",
        "oa_t": "Outdoor T (°C)",
        N_SAMPLES_COL: "桶內樣本數",
        COMPLETENESS_COL: "完整率 (0–1)",
    }
    return labels.get(column, _variable_display(cfg, column))


def _per_unit_text(value: float, target_unit: str, unit: str) -> str:
    """把每單位係數寫成帶單位的標籤，例如 ``+2.774 kW/°C``。"""
    if not np.isfinite(value):
        return ""
    if not unit:
        return f"{value:+.4g} {target_unit}"
    denominator = f"({unit})" if "/" in unit else unit
    return f"{value:+.4g} {target_unit}/{denominator}"


def _panel_coefficient_chart(
    table: pd.DataFrame, target_label: str, target_unit: str
) -> alt.LayerChart:
    """① 係數：原始單位的每單位影響，全部畫在同一張圖。

    各參數的單位不同，因此單位寫在數值標籤裡，長條長度只在同單位之間可比。
    「不判定」的參數照樣畫長條，但塗成灰色——資料期間沒調整過或方向不穩的
    數字仍然看得到，只是不該照著調。P5–P95 只放在 tooltip 與展開表，不進圖。
    """
    data = table.copy()
    data["direction"] = np.where(
        data["median_raw"] >= 0, f"使{target_label}上升", f"使{target_label}下降"
    )
    data.loc[
        data["verdict"].eq(THEORY_CONFLICT) & ~data["undetermined"], "direction"
    ] = "與理論相反"
    data.loc[data["undetermined"], "direction"] = "不判定"
    data["value_text"] = [
        _per_unit_text(float(row["median_raw"]), target_unit, str(row["unit"] or ""))
        for _, row in data.iterrows()
    ]
    order = (
        data.assign(size=data["median_raw"].abs())
        .sort_values("size", ascending=False)["label"]
        .tolist()
    )
    # 數值標籤畫在長條末端，軸留 25% 餘裕才不會被切掉。
    values = data["median_raw"].replace([np.inf, -np.inf], np.nan).dropna()
    span = float(values.abs().max()) if not values.empty else 1.0
    domain = [min(0.0, float(values.min()) * 1.25), max(0.0, span * 1.25)]
    # 每個參數保留一個固定高度的視覺列；長條本身較窄，避免參數多時黏成一片。
    row_height_px = 56
    bar_height_px = 14
    axis = alt.Y(
        "label:N",
        title=None,
        sort=order,
        scale=alt.Scale(paddingInner=0.55, paddingOuter=0.25),
    )
    tooltip = [
        alt.Tooltip("label:N", title="變數"),
        alt.Tooltip("value_text:N", title="每單位影響"),
        alt.Tooltip("ci_low_raw:Q", title="95% CI 下限", format="+.4g"),
        alt.Tooltip("ci_high_raw:Q", title="95% CI 上限", format="+.4g"),
        alt.Tooltip("p5_raw:Q", title="分箱敏感度下限", format="+.4g"),
        alt.Tooltip("p95_raw:Q", title="分箱敏感度上限", format="+.4g"),
        alt.Tooltip("median_beta:Q", title="標準化 β（跨單位比較用）", format="+.3f"),
        alt.Tooltip("n_rows:Q", title="成對有效列", format=","),
        alt.Tooltip("n_load_bins:Q", title="製冷量分箱數", format="d"),
        alt.Tooltip("n_specs:Q", title="成功分箱規格數", format="d"),
        alt.Tooltip("same_sign_share:Q", title="同號率", format=".1%"),
        alt.Tooltip("verdict:N", title="理論比對"),
        alt.Tooltip("undetermined_reason:N", title="備註"),
    ]
    bars = (
        alt.Chart(data)
        .mark_bar(height=bar_height_px)
        .encode(
            x=alt.X(
                "median_raw:Q",
                title=f"參數每 1 單位對{target_label}的影響（{target_unit}）",
                scale=alt.Scale(domain=domain, nice=False),
            ),
            y=axis,
            color=alt.Color(
                "direction:N",
                title=None,
                scale=alt.Scale(
                    domain=[
                        f"使{target_label}上升",
                        f"使{target_label}下降",
                        "與理論相反",
                        "不判定",
                    ],
                    range=["#4C78A8", "#E45756", "#F2A104", "#BAB0AC"],
                ),
                legend=alt.Legend(orient="bottom", direction="horizontal"),
            ),
            tooltip=tooltip,
        )
    )
    labels = (
        alt.Chart(data)
        .mark_text(align="left", dx=6, fontSize=11)
        .encode(x=alt.X("median_raw:Q"), y=axis, text=alt.Text("value_text:N"))
    )
    return (bars + labels).properties(height=max(168, row_height_px * len(data)))


def _panel_trend_chart(paths: pd.DataFrame) -> alt.Chart:
    """② 趨勢：滾動窗的標準化係數路徑。"""
    return (
        alt.Chart(paths)
        .mark_line(point=False, strokeWidth=2.4)
        .encode(
            x=alt.X("window_start:T", title="滾動窗起始"),
            y=alt.Y("standardized_coefficient:Q", title="相對影響大小"),
            color=alt.Color("label:N", title="變數"),
            tooltip=[
                alt.Tooltip("label:N", title="變數"),
                alt.Tooltip("window_start:T", title="窗起始"),
                alt.Tooltip("window_end:T", title="窗結束"),
                alt.Tooltip(
                    "standardized_coefficient:Q", title="相對影響", format="+.3f"
                ),
                alt.Tooltip("n_rows:Q", title="列數", format="d"),
            ],
        )
        .properties(height=260)
    )


def _gam_trend_chart(result: GamTrendResult, cfg: dict) -> alt.LayerChart:
    """固定製冷量下的一條 GAM 預測曲線與淡色 95% CI。"""
    data = result.curve.copy()
    predictor_label = _display_label_short(cfg, result.predictor)
    predictor_unit = _unit_of(cfg, result.predictor)
    target_label = _parameter_target_display(cfg, result.target)
    target_unit = _unit_of(cfg, result.target)
    x_title = (
        f"{predictor_label}（{predictor_unit}）"
        if predictor_unit
        else predictor_label
    )
    y_title = f"預估{target_label}（{target_unit}）"
    x = alt.X("parameter_value:Q", title=x_title, scale=alt.Scale(zero=False))
    tooltip = [
        alt.Tooltip("parameter_value:Q", title=predictor_label, format=".3f"),
        alt.Tooltip("predicted:Q", title=f"預估{target_label}", format=".3f"),
        alt.Tooltip("ci95_low:Q", title="95% CI 下限", format=".3f"),
        alt.Tooltip("ci95_high:Q", title="95% CI 上限", format=".3f"),
    ]
    band = (
        alt.Chart(data)
        .mark_area(color="#4C78A8", opacity=0.14)
        .encode(
            x=x,
            y=alt.Y(
                "ci95_low:Q",
                title=y_title,
                scale=alt.Scale(zero=False),
            ),
            y2="ci95_high:Q",
            tooltip=tooltip,
        )
    )
    line = (
        alt.Chart(data)
        .mark_line(color="#2F6BFF", strokeWidth=3.2)
        .encode(
            x=x,
            y=alt.Y("predicted:Q", title=y_title, scale=alt.Scale(zero=False)),
            tooltip=tooltip,
        )
    )
    return (band + line).properties(height=430)


def _gam_trend_sentence(result: GamTrendResult, cfg: dict) -> str:
    """把一條曲線壓成可直接對外使用的一句中文結論。"""
    return _conditional_trend_sentence(result, cfg, "GAM")


def _xgb_trend_chart(result: XgbTrendResult, cfg: dict) -> alt.Chart:
    """固定製冷量下的一條 XGBoost 功率／衍生 COP 曲線。"""
    data = result.curve.copy()
    predictor_label = _display_label_short(cfg, result.predictor)
    predictor_unit = _unit_of(cfg, result.predictor)
    target_label = _parameter_target_display(cfg, result.target)
    target_unit = _unit_of(cfg, result.target)
    x_title = (
        f"{predictor_label}（{predictor_unit}）"
        if predictor_unit
        else predictor_label
    )
    y_title = f"預估{target_label}（{target_unit}）"
    tooltip = [
        alt.Tooltip("parameter_value:Q", title=predictor_label, format=".3f"),
        alt.Tooltip("predicted:Q", title=f"預估{target_label}", format=".3f"),
    ]
    if result.target == "cop":
        tooltip.append(
            alt.Tooltip("predicted_power:Q", title="預估電功率", format=".3f")
        )
    return (
        alt.Chart(data)
        .mark_line(color="#E07A1F", strokeWidth=3.2)
        .encode(
            x=alt.X(
                "parameter_value:Q",
                title=x_title,
                scale=alt.Scale(zero=False),
            ),
            y=alt.Y(
                "predicted:Q",
                title=y_title,
                scale=alt.Scale(zero=False),
            ),
            tooltip=tooltip,
        )
        .properties(height=430)
    )


def _xgb_trend_sentence(result: XgbTrendResult, cfg: dict) -> str:
    """把 XGBoost 曲線壓成與 GAM 相同格式的一句中文結論。"""
    return _conditional_trend_sentence(result, cfg, "XGBoost")


def _power_load_ratio_trend_chart(
    result: PowerLoadRatioTrendResult, cfg: dict
) -> alt.Chart:
    """電功率負載率的定義式曲線；紫線用來區別統計模型。"""
    data = result.curve.copy()
    data["parameter_percent"] = data["parameter_value"] * 100.0
    target_label = _parameter_target_display(cfg, result.target)
    target_unit = _unit_of(cfg, result.target)
    return (
        alt.Chart(data)
        .mark_line(color="#7554A3", strokeWidth=3.2)
        .encode(
            x=alt.X(
                "parameter_value:Q",
                title="電功率負載率（1.0 = 100%）",
                scale=alt.Scale(zero=False),
            ),
            y=alt.Y(
                "predicted:Q",
                title=f"公式換算{target_label}（{target_unit}）",
                scale=alt.Scale(zero=False),
            ),
            tooltip=[
                alt.Tooltip(
                    "parameter_value:Q", title="電功率負載率", format=".4f"
                ),
                alt.Tooltip(
                    "parameter_percent:Q", title="電功率負載率 (%)", format=".1f"
                ),
                alt.Tooltip(
                    "predicted:Q", title=f"公式換算{target_label}", format=".3f"
                ),
                alt.Tooltip("predicted_power:Q", title="對應 kW", format=".3f"),
            ],
        )
        .properties(height=430)
    )


def _power_load_ratio_trend_sentence(
    result: PowerLoadRatioTrendResult, cfg: dict
) -> str:
    """清楚說明負載率曲線來自公式，而不是模型估計。"""
    target_label = _parameter_target_display(cfg, result.target)
    target_unit = _unit_of(cfg, result.target)
    first = float(result.curve.iloc[0]["predicted"])
    last = float(result.curve.iloc[-1]["predicted"])
    return (
        f"電功率負載率由 {result.predictor_low:.3f} "
        f"（{result.predictor_low:.1%}）增加至 {result.predictor_high:.3f} "
        f"（{result.predictor_high:.1%}）時，依定義公式，{target_label}由 "
        f"{first:,.2f} 變為 {last:,.2f} {target_unit}；"
        f"方向為「{result.trend}」。"
    )


def _combined_trend_chart(
    gam_result: GamTrendResult,
    xgb_result: XgbTrendResult,
    cfg: dict,
) -> alt.LayerChart:
    """同一座標系疊加 GAM、XGBoost，GAM 保留淡色 95% CI。"""
    predictor_label = _display_label_short(cfg, gam_result.predictor)
    predictor_unit = _unit_of(cfg, gam_result.predictor)
    target_label = _parameter_target_display(cfg, gam_result.target)
    target_unit = _unit_of(cfg, gam_result.target)
    x_title = (
        f"{predictor_label}（{predictor_unit}）"
        if predictor_unit
        else predictor_label
    )
    y_title = f"預估{target_label}（{target_unit}）"
    x = alt.X("parameter_value:Q", title=x_title, scale=alt.Scale(zero=False))

    gam_band = gam_result.curve.copy()
    band = (
        alt.Chart(gam_band)
        .mark_area(color="#4C78A8", opacity=0.14)
        .encode(
            x=x,
            y=alt.Y(
                "ci95_low:Q",
                title=y_title,
                scale=alt.Scale(zero=False),
            ),
            y2="ci95_high:Q",
            tooltip=[
                alt.Tooltip(
                    "parameter_value:Q", title=predictor_label, format=".3f"
                ),
                alt.Tooltip("ci95_low:Q", title="GAM CI 下限", format=".3f"),
                alt.Tooltip("ci95_high:Q", title="GAM CI 上限", format=".3f"),
            ],
        )
    )
    lines = pd.concat(
        [
            gam_result.curve[["parameter_value", "predicted"]].assign(model="GAM"),
            xgb_result.curve[["parameter_value", "predicted"]].assign(
                model="XGBoost"
            ),
        ],
        ignore_index=True,
    )
    line = (
        alt.Chart(lines)
        .mark_line(strokeWidth=3.2)
        .encode(
            x=x,
            y=alt.Y(
                "predicted:Q",
                title=y_title,
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color(
                "model:N",
                title="模型",
                scale=alt.Scale(
                    domain=["GAM", "XGBoost"],
                    range=["#2F6BFF", "#E07A1F"],
                ),
                legend=alt.Legend(orient="bottom", direction="horizontal"),
            ),
            tooltip=[
                alt.Tooltip("model:N", title="模型"),
                alt.Tooltip(
                    "parameter_value:Q", title=predictor_label, format=".3f"
                ),
                alt.Tooltip(
                    "predicted:Q", title=f"預估{target_label}", format=".3f"
                ),
            ],
        )
    )
    return (band + line).properties(height=430)


def _combined_trend_sentence(
    gam_result: GamTrendResult,
    xgb_result: XgbTrendResult,
    cfg: dict,
) -> str:
    """用一句話並列兩個模型的方向與端點變化。"""
    target_label = _parameter_target_display(cfg, gam_result.target)
    target_unit = _unit_of(cfg, gam_result.target)
    predictor_label = _display_label_short(cfg, gam_result.predictor)
    gam_first = float(gam_result.curve.iloc[0]["predicted"])
    gam_last = float(gam_result.curve.iloc[-1]["predicted"])
    xgb_first = float(xgb_result.curve.iloc[0]["predicted"])
    xgb_last = float(xgb_result.curve.iloc[-1]["predicted"])
    agreement = (
        "方向判讀一致"
        if gam_result.trend == xgb_result.trend
        else "方向判讀不同，請保留兩者差異"
    )
    return (
        f"固定製冷量 {gam_result.fixed_load_kw:,.1f} kW 時，{predictor_label}增加後，"
        f"GAM 的{target_label}由 {gam_first:,.2f} 變為 {gam_last:,.2f} {target_unit}"
        f"（{gam_result.trend}）；XGBoost 由 {xgb_first:,.2f} 變為 "
        f"{xgb_last:,.2f} {target_unit}（{xgb_result.trend}）。兩模型{agreement}。"
    )


def _conditional_trend_sentence(
    result: GamTrendResult | XgbTrendResult,
    cfg: dict,
    model_label: str,
) -> str:
    """把一條同製冷量曲線壓成可直接對外使用的一句中文結論。"""
    predictor_label = _display_label_short(cfg, result.predictor)
    predictor_unit = _unit_of(cfg, result.predictor)
    target_label = _parameter_target_display(cfg, result.target)
    target_unit = _unit_of(cfg, result.target)
    first = float(result.curve.iloc[0]["predicted"])
    last = float(result.curve.iloc[-1]["predicted"])
    movement = "上升" if result.net_change > 0 else "下降" if result.net_change < 0 else "持平"
    sentence = (
        f"固定製冷量 {result.fixed_load_kw:,.1f} kW 時，{predictor_label}從 "
        f"{result.predictor_low:,.2f} 增加到 {result.predictor_high:,.2f} {predictor_unit}，"
        f"{model_label} 預估{target_label}由 {first:,.2f} {movement}至 {last:,.2f} {target_unit}，"
        f"曲線判讀為「{result.trend}」。"
    )
    if result.trend in {"單調上升", "單調下降"}:
        sentence += (
            "觀察範圍的平均斜率約為 "
            f"{_per_unit_text(result.average_slope, target_unit, predictor_unit)}。"
        )
    if np.isfinite(result.turning_point):
        sentence += f"轉折點約在 {result.turning_point:,.2f} {predictor_unit}。"
    return sentence


def _model_coefficient_chart(
    coefficients: pd.DataFrame,
    cfg: dict,
) -> alt.Chart:
    """標準化多元係數與 HAC 95% CI；每台機台分面顯示。"""
    table = coefficients.copy()
    table["feature_label"] = table["feature"].map(
        lambda value: _variable_display(cfg, str(value))
    )
    order = (
        table.groupby("feature_label", observed=True)["standardized_coefficient"]
        .apply(lambda values: float(values.abs().max()))
        .sort_values(ascending=False)
        .index.tolist()
    )
    base = alt.Chart(table)
    intervals = base.mark_rule(strokeWidth=3).encode(
        x=alt.X(
            "standardized_ci_low:Q",
            title="標準化 β（HAC 95% CI）",
        ),
        x2="standardized_ci_high:Q",
        y=alt.Y("feature_label:N", title=None, sort=order),
        color=alt.Color("role:N", title="角色"),
        tooltip=[
            alt.Tooltip("machine:N", title="機台"),
            alt.Tooltip("feature_label:N", title="變數"),
            alt.Tooltip(
                "standardized_coefficient:Q", title="標準化 β", format="+.4f"
            ),
            alt.Tooltip("standardized_ci_low:Q", title="CI 下限", format="+.4f"),
            alt.Tooltip("standardized_ci_high:Q", title="CI 上限", format="+.4f"),
            alt.Tooltip("vif:Q", title="VIF", format=".2f"),
        ],
    )
    points = base.mark_point(size=90, filled=True).encode(
        x="standardized_coefficient:Q",
        y=alt.Y("feature_label:N", title=None, sort=order),
        color=alt.Color("role:N", title="角色"),
        tooltip=[
            alt.Tooltip("machine:N", title="機台"),
            alt.Tooltip("feature_label:N", title="變數"),
            alt.Tooltip("raw_coefficient:Q", title="原始係數", format="+.6g"),
            alt.Tooltip(
                "standardized_coefficient:Q", title="標準化 β", format="+.4f"
            ),
            alt.Tooltip("hac_pvalue:Q", title="HAC p-value", format=".4g"),
            alt.Tooltip("vif:Q", title="VIF", format=".2f"),
        ],
    )
    return (intervals + points).properties(width=420, height=260).facet(
        column=alt.Column("machine:N", title="機台")
    )


def _model_metric_chart(metrics: pd.DataFrame) -> alt.Chart:
    """每個測試段的 test RMSE；未參與訓練的資料才進來。"""
    table = metrics[metrics["split"].eq("test")].copy()
    return (
        alt.Chart(table)
        .mark_bar()
        .encode(
            x=alt.X("segment:N", title="測試段"),
            xOffset="model:N",
            y=alt.Y("rmse:Q", title="Test RMSE"),
            color=alt.Color("model:N", title="模型"),
            tooltip=[
                alt.Tooltip("machine:N", title="機台"),
                alt.Tooltip("segment:N", title="測試段"),
                alt.Tooltip("model:N", title="模型"),
                alt.Tooltip("n:Q", title="測試列數", format=","),
                alt.Tooltip("mae:Q", title="MAE", format=".4f"),
                alt.Tooltip("rmse:Q", title="RMSE", format=".4f"),
                alt.Tooltip("r_squared:Q", title="R²", format=".4f"),
            ],
        )
        .properties(height=300)
        .facet(column=alt.Column("machine:N", title="機台"))
    )


def _model_extrapolation_chart(splits: pd.DataFrame, cfg: dict) -> alt.Chart:
    """每段測試樣本超出訓練範圍的比例；超過門檻的段不可用來比較模型。"""
    limit = float(cfg["model_validation"].get("extrapolation_warn_share", 0.20))
    table = splits.copy()
    table["超出門檻"] = table["extrapolation_share"] > limit
    # 門檻線與長條共用同一份資料：Altair 無法 facet 各自帶資料的疊層圖。
    table["extrapolation_limit"] = limit
    bars = (
        alt.Chart()
        .mark_bar()
        .encode(
            x=alt.X("segment:N", title="測試段"),
            y=alt.Y(
                "extrapolation_share:Q",
                title="測試樣本超出訓練範圍比例",
                axis=alt.Axis(format="%"),
            ),
            color=alt.Color(
                "超出門檻:N",
                title=None,
                scale=alt.Scale(
                    domain=[False, True], range=["#54A24B", "#E45756"]
                ),
            ),
            tooltip=[
                alt.Tooltip("machine:N", title="機台"),
                alt.Tooltip("segment:N", title="測試段"),
                alt.Tooltip("extrapolation_share:Q", title="超出比例", format=".1%"),
                alt.Tooltip("train_rows:Q", title="訓練列數", format=","),
                alt.Tooltip("test_rows:Q", title="測試列數", format=","),
            ],
        )
    )
    rule = (
        alt.Chart()
        .mark_rule(strokeDash=[6, 4], color="#31333F")
        .encode(y="extrapolation_limit:Q")
    )
    return (
        alt.layer(bars, rule, data=table)
        .properties(height=220)
        .facet(column=alt.Column("machine:N", title="機台"))
    )


def _model_prediction_chart(
    predictions: pd.DataFrame,
    maximum: int,
) -> tuple[alt.Chart, int, int]:
    """測試集 actual-vs-predicted；抽樣只影響散點。"""
    source = predictions[predictions["split"].eq("test")].copy()
    total = len(source)
    sampled = deterministic_sample(source, maximum) if total > maximum else source
    long = sampled.melt(
        id_vars=["timestamp", MACHINE_COL, "actual"],
        value_vars=["mlr_prediction", "xgb_prediction"],
        var_name="model",
        value_name="predicted",
    )
    long["model"] = long["model"].replace(
        {"mlr_prediction": "MLR", "xgb_prediction": "XGBoost"}
    )
    chart = (
        alt.Chart(long)
        .mark_circle(size=24, opacity=0.35)
        .encode(
            x=alt.X("actual:Q", title="實際值"),
            y=alt.Y("predicted:Q", title="預測值"),
            color=alt.Color("model:N", title="模型"),
            column=alt.Column(f"{MACHINE_COL}:N", title="機台"),
            tooltip=[
                alt.Tooltip("timestamp:T", title="timestamp"),
                alt.Tooltip(f"{MACHINE_COL}:N", title="機台"),
                alt.Tooltip("model:N", title="模型"),
                alt.Tooltip("actual:Q", title="實際值", format=".4f"),
                alt.Tooltip("predicted:Q", title="預測值", format=".4f"),
            ],
        )
        .properties(width=360, height=320)
    )
    return chart, len(sampled), total


def _model_importance_chart(importance: pd.DataFrame, cfg: dict) -> alt.Chart:
    """XGBoost 在測試集上的 permutation importance。"""
    table = importance.copy()
    table["feature_label"] = table["feature"].map(
        lambda value: _variable_display(cfg, str(value))
    )
    return (
        alt.Chart(table)
        .mark_bar()
        .encode(
            x=alt.X(
                "positive_share:Q",
                title="正向 importance 占比",
                axis=alt.Axis(format="%"),
            ),
            y=alt.Y("feature_label:N", title=None, sort="-x"),
            color=alt.Color("machine:N", title="機台"),
            column=alt.Column("machine:N", title="機台"),
            tooltip=[
                alt.Tooltip("feature_label:N", title="變數"),
                alt.Tooltip("importance_mean:Q", title="RMSE 增量", format=".4f"),
                alt.Tooltip("positive_share:Q", title="正向占比", format=".1%"),
                alt.Tooltip(
                    "n_test_sample:Q", title="測試抽樣列數", format=","
                ),
            ],
        )
        .properties(width=360, height=260)
    )


def _render_duckdb_view(
    path: Path,
    modified_ns: int,
    start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    machines: list[str],
    frequency: str,
    query_variables: list[str],
    cfg: dict,
) -> None:
    """呈現表單式 DuckDB SELECT；不接受任意 SQL 或寫入語句。"""
    st.subheader("資料檢視表")
    #st.caption(
        #"直接對 analysis_1min.parquet 執行參數化唯讀 SELECT。"
        #"日期、機台與頻率沿用側邊欄；5／15 分鐘等頻率顯示桶內平均值。"
    #)
    default_columns = [
        variable
        for variable in cfg["dashboard"].get(
            "query_default_columns", query_variables
        )
        if variable in query_variables
    ]
    with st.form("duckdb_query_form", border=True):
        selected_columns = st.multiselect(
            "SELECT 欄位",
            query_variables,
            default=default_columns,
            format_func=lambda value: _query_column_display(cfg, value),
            help="Time、Machine、桶內樣本數與完整率會固定顯示。",
        )
        filter_enabled = st.checkbox(
            "啟用平均值條件（WHERE）",
            value=False,
            help="條件套用在所選頻率的桶內平均值，不是原始 1 分鐘單點。",
        )
        filter_left, filter_middle, filter_right = st.columns([2, 1, 1])
        with filter_left:
            filter_column = st.selectbox(
                "條件欄位",
                query_variables,
                format_func=lambda value: _query_column_display(cfg, value),
            )
        with filter_middle:
            filter_operator = st.selectbox("運算子", [">=", ">", "<=", "<", "="])
        with filter_right:
            filter_value = st.number_input("條件值", value=0.0, format="%.6f")

        sort_left, sort_middle, limit_left, limit_right = st.columns(4)
        sortable_columns = [
            "timestamp",
            MACHINE_COL,
            *query_variables,
            N_SAMPLES_COL,
            COMPLETENESS_COL,
        ]
        with sort_left:
            order_by = st.selectbox(
                "ORDER BY",
                sortable_columns,
                format_func=lambda value: _query_column_display(cfg, value),
            )
        with sort_middle:
            descending = st.checkbox("DESC（由大到小）", value=False)
        with limit_left:
            row_limit = st.selectbox(
                "最大回傳列數",
                [1_000, 5_000, 20_000, 50_000],
                index=1,
                format_func=lambda value: f"{value:,}",
            )
        with limit_right:
            page_size = st.selectbox(
                "每頁列數",
                [100, 500, 1_000],
                index=1,
                format_func=lambda value: f"{value:,}",
            )
        submitted = st.form_submit_button("執行 DuckDB 查詢", type="primary")

    if submitted:
        st.session_state["duckdb_query_options"] = {
            "columns": tuple(selected_columns),
            "filter_column": filter_column if filter_enabled else None,
            "filter_operator": filter_operator if filter_enabled else None,
            "filter_value": float(filter_value) if filter_enabled else None,
            "order_by": order_by,
            "descending": bool(descending),
            "row_limit": int(row_limit),
            "page_size": int(page_size),
        }

    options = st.session_state.get("duckdb_query_options")
    if options is None:
        st.info("選好欄位與條件後，按「執行 DuckDB 查詢」。")
        return

    allowed_columns = tuple(query_variables)
    query_args = {
        "path": str(path),
        "modified_ns": modified_ns,
        "columns": tuple(options["columns"]),
        "start": str(start),
        "end_exclusive": str(end_exclusive),
        "machines": tuple(machines),
        "frequency": frequency,
        "order_by": str(options["order_by"]),
        "descending": bool(options["descending"]),
        "row_limit": int(options["row_limit"]),
        "page_size": int(options["page_size"]),
        "minimum_completeness": float(cfg["resample"]["min_completeness"]),
        "filter_column": options["filter_column"],
        "filter_operator": options["filter_operator"],
        "filter_value": options["filter_value"],
        "allowed_columns": allowed_columns,
    }
    try:
        first_page = cached_duckdb_view(offset=0, **query_args)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        st.error(str(error))
        return

    total_pages = max(
        (first_page.total_rows + query_args["page_size"] - 1)
        // query_args["page_size"],
        1,
    )
    page_key = _widget_key(
        "duckdb_page",
        start,
        end_exclusive,
        tuple(machines),
        frequency,
        *options.values(),
        modified_ns,
    )
    page = int(
        st.number_input(
            "查詢結果頁碼",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1,
            key=page_key,
        )
    )
    if page == 1:
        result = first_page
    else:
        try:
            result = cached_duckdb_view(
                offset=(page - 1) * query_args["page_size"],
                **query_args,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            st.error(str(error))
            return

    metrics = st.columns(4)
    metrics[0].metric("查詢列數", f"{result.total_rows:,}")
    metrics[1].metric("目前頁", f"{page:,}/{total_pages:,}")
    metrics[2].metric("分析頻率", frequency)
    metrics[3].metric("結果上限", f"{query_args['row_limit']:,}")

    column_config: dict[str, object] = {
        "timestamp": st.column_config.DatetimeColumn(
            _query_column_display(cfg, "timestamp"),
            format="YYYY-MM-DD HH:mm:ss",
        ),
        MACHINE_COL: _query_column_display(cfg, MACHINE_COL),
        N_SAMPLES_COL: st.column_config.NumberColumn(
            _query_column_display(cfg, N_SAMPLES_COL), format="%d"
        ),
        COMPLETENESS_COL: st.column_config.NumberColumn(
            _query_column_display(cfg, COMPLETENESS_COL), format="%.3f"
        ),
    }
    column_config.update(
        {
            variable: st.column_config.NumberColumn(
                _query_column_display(cfg, variable), format="%.5g"
            )
            for variable in options["columns"]
        }
    )
    st.dataframe(
        result.data,
        width="stretch",
        hide_index=True,
        column_config=column_config,
    )
    first_row = (page - 1) * query_args["page_size"] + 1 if result.total_rows else 0
    last_row = first_row + len(result.data) - 1 if result.total_rows else 0
    st.caption(
        f"顯示第 {first_row:,}–{last_row:,} 列；Time 是 {frequency} 時間桶起點。"
        "數值欄為桶內平均，沒有內插。"
    )
    if result.total_rows == query_args["row_limit"]:
        st.warning("結果已達設定上限；可能仍有更多符合資料，請縮小日期範圍或提高上限。")

    prepare_download = st.checkbox(
        f"準備下載目前查詢結果（最多 {query_args['row_limit']:,} 列）",
        key=_widget_key("duckdb_download", page_key),
    )
    if prepare_download:
        try:
            download_result = cached_duckdb_view(
                offset=0,
                **{
                    **query_args,
                    "page_size": query_args["row_limit"],
                },
            )
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            st.error(str(error))
        else:
            st.download_button(
                "下載查詢結果 CSV",
                download_result.data.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"duckdb_view_{frequency}.csv",
                mime="text/csv",
            )

    with st.expander("查看實際參數化 SQL", expanded=False):
        st.code(result.sql, language="sql")
        parameter_table = pd.DataFrame(
            {
                "position": range(1, len(result.parameters) + 1),
                "value": [str(value) for value in result.parameters],
            }
        )
        st.dataframe(parameter_table, width="stretch", hide_index=True)
        st.caption(
            "介面只產生 SELECT；欄名與運算子來自白名單，實際數值使用 ? 參數傳入。"
        )



def _render_parameter_panel(
    cfg: dict,
    path,
    start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    machines: list[str],
) -> None:
    """參數看板：只顯示係數、趨勢與參數建議三塊。

    負載分箱敏感度、滾動方向穩定性與理論方向比對都在 ``robustness`` 後台執行，
    這裡只用它們的結論決定建議卡是否出現與信心標籤，不呈現檢驗過程。
    """
    settings = cfg["robustness"]
    load_control = str(settings["load_control"])
    st.subheader("參數看板")
    st.caption(
        "顯示各參數對目標的影響、影響隨時間的變化，以及可調參數的預估效益。"
        f"{_variable_display(cfg, load_control)} 固定作為負載控制。"
    )

    targets = [str(value) for value in cfg["model_validation"]["targets"]]
    panel_frequencies = [
        str(value) for value in settings["conditional_effect"]["frequencies"]
    ]
    controls = st.columns([2, 1, 1, 3, 2])
    with controls[0]:
        target = st.selectbox(
            "分析目標",
            targets,
            format_func=lambda value: _parameter_target_display(cfg, value),
            key="panel_target",
        )
    with controls[1]:
        machine = st.selectbox("機台", machines, key="panel_machine")
    with controls[2]:
        frequency = st.selectbox(
            "分析頻率",
            panel_frequencies,
            key="panel_frequency",
            help="本分頁使用自己的頻率，與側邊欄無關；只開放後台檢驗涵蓋的頻率。",
        )
    # 用目標感知的池子；目標恆等式或明確下游欄位不得用來解釋該目標。
    options = candidate_pool(cfg, target)
    default = [name for name in ("cwrt", "chst", "flow", "oa_t") if name in options]
    with controls[3]:
        predictors = st.multiselect(
            "納入分析的參數",
            options,
            default=default or options[:1],
            format_func=lambda value: _variable_display(cfg, value),
            key=f"panel_predictors_{target}",
        )
    with controls[4]:
        st.write("")
        run = st.button("更新分析", type="primary", key="panel_run")

    signature = (
        str(start),
        str(end_exclusive),
        machine,
        frequency,
        target,
        tuple(predictors),
        path.stat().st_mtime_ns,
    )
    if run:
        st.session_state["panel_signature"] = signature
    if not predictors:
        st.info("請至少選擇一個參數。")
        return
    if st.session_state.get("panel_signature") != signature:
        st.caption("設定改變後請按「更新分析」。")
        return

    try:
        blocks = cached_dashboard_blocks(
            str(path),
            path.stat().st_mtime_ns,
            str(start),
            str(end_exclusive),
            machine,
            frequency,
            target,
            tuple(predictors),
        )
    except ValueError as error:
        st.error(str(error))
        return

    target_label = _parameter_target_display(cfg, target)

    short_target = target_label
    st.markdown(f"#### ① 各參數對{short_target}的影響")
    target_unit = _unit_of(cfg, target)
    primary_width = float(
        settings["conditional_effect"]["primary_load_bin_width_kw"]
    )
    sensitivity_widths = [
        primary_width,
        *[
            float(value)
            for value in settings["conditional_effect"].get(
                "sensitivity_load_bin_widths_kw", []
            )
        ],
    ]
    st.caption(
        f"長條為「參數每變動 1 個單位，{short_target}變動幾 {target_unit}」，"
        f"每個參數使用獨立模型；{_variable_display(cfg, load_control)}以 "
        f"{primary_width:g} kW 分箱固定效果及分箱內斜率控制。"
        f"目前頻率為 {frequency}，增減選單內其他參數不會改變既有參數的數字。"
        "各參數單位不同（見數值標籤），長條長度只在同單位之間可比；"
        "要跨單位比大小請看 tooltip 的標準化 β。灰色代表「不判定」——數字仍然顯示，"
        "但同製冷量內變動不足、95% 信賴區間含 0 或分箱敏感度方向不穩。"
    )
    st.altair_chart(
        _panel_coefficient_chart(blocks.coefficients.table, short_target, target_unit),
        width="stretch",
    )
    st.caption(
        f"機台 {blocks.coefficients.machine}｜有效資料 {blocks.coefficients.n_rows:,} 筆"
        f"｜負載分箱敏感度：{' / '.join(f'{value:g}' for value in sensitivity_widths)} kW"
        f"｜平均{short_target} {blocks.coefficients.target_mean:,.2f}"
    )
    with st.expander("每單位影響與理論比對（原始單位）", expanded=False):
        detail = blocks.coefficients.table.copy()
        # Streamlit 的 printf 格式不會自己乘 100，先換算成百分比數值。
        detail["same_sign_share"] = detail["same_sign_share"] * 100.0
        st.dataframe(
            detail[
                [
                    "label",
                    "unit",
                    "median_raw",
                    "ci_low_raw",
                    "ci_high_raw",
                    "p5_raw",
                    "p95_raw",
                    "n_specs",
                    "n_rows",
                    "n_load_bins",
                    "within_load_variation_ratio",
                    "same_sign_share",
                    "verdict",
                    "undetermined_reason",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "label": "參數",
                "unit": "單位",
                "median_raw": st.column_config.NumberColumn(
                    "每單位影響", format="%+.6g", help="主規格（10 kW 負載分箱）"
                ),
                "ci_low_raw": st.column_config.NumberColumn(
                    "95% CI 下限", format="%+.6g"
                ),
                "ci_high_raw": st.column_config.NumberColumn(
                    "95% CI 上限", format="%+.6g"
                ),
                "p5_raw": st.column_config.NumberColumn(
                    "分箱敏感度下限", format="%+.6g"
                ),
                "p95_raw": st.column_config.NumberColumn(
                    "分箱敏感度上限", format="%+.6g"
                ),
                "n_specs": st.column_config.NumberColumn("成功分箱規格數", format="%d"),
                "n_rows": st.column_config.NumberColumn("成對有效列", format="%d"),
                "n_load_bins": st.column_config.NumberColumn("製冷量分箱數", format="%d"),
                "within_load_variation_ratio": st.column_config.NumberColumn(
                    "同冷量內變動保留率", format="%.3f"
                ),
                "same_sign_share": st.column_config.NumberColumn(
                    "同號率", format="%.1f%%", help="與 10 kW 主分箱估計同號的分箱規格比例"
                ),
                "verdict": "理論比對",
                "undetermined_reason": "備註",
            },
        )
        st.caption(
            "95% CI 是主規格的日期群聚穩健信賴區間；分箱敏感度上下限則比較 "
            "5、10、20 kW 製冷量分箱。兩者都跨過 0 時，不應判讀方向。"
            "各列是獨立模型，不能把不同參數的影響直接相加；要預測請用「模型驗證」分頁。"
        )

    st.markdown("#### ② 影響隨時間的變化")
    if blocks.trend.paths.empty:
        st.info("目前期間不足以形成滾動窗，無法顯示趨勢。")
    else:
        window_days = int(cfg["robustness"]["rolling"]["window_days"])
        step_days = int(cfg["robustness"]["rolling"]["step_days"])
        st.caption(
            f"每個點以往前 {window_days} 天的資料估計，每 {step_days} 天更新一次；"
            f"每個參數仍獨立使用 {primary_width:g} kW 製冷量分箱模型。"
        )
        st.altair_chart(_panel_trend_chart(blocks.trend.paths), width="stretch")
        moved = blocks.trend.summary.assign(
            change=(
                blocks.trend.summary["last"] - blocks.trend.summary["first"]
            ).abs()
        ).sort_values("change", ascending=False)
        if not moved.empty:
            top = moved.iloc[0]
            st.caption(
                f"變化最大的是{top['label']}，相對影響由 {top['first']:+.2f} "
                f"變為 {top['last']:+.2f}（共 {int(top['n_windows'])} 個窗）。"
            )

    st.markdown("#### ③ 參數建議")
    st.caption(f"在相同{_display_label_short(cfg, load_control)}下的預估效益。")
    cards = blocks.suggestions.cards
    if cards.empty:
        st.info("目前沒有設定可調參數。")
    else:
        columns = st.columns(len(cards))
        for column, row in zip(columns, cards.to_dict("records")):
            with column:
                _render_suggestion_card(row, target_label)

    for warning in blocks.warnings:
        st.caption(warning)


def _parameter_target_display(cfg: dict, variable: str) -> str:
    """參數看板的目標名稱要反映實際分析來源。"""
    source = str(
        cfg.get("robustness", {})
        .get("targets", {})
        .get(variable, {})
        .get("analysis_source", "observed")
    )
    if variable == "cop" and source == "calculated_ratio":
        return "計算 COP（製冷量 ÷ 電功率）"
    return _display_label_short(cfg, variable)


def _unit_of(cfg: dict, variable: str) -> str:
    """目標的顯示單位；COP 在設定檔標成 "#"，畫面上寫 COP 比空字串清楚。"""
    if variable == "cop":
        return "COP"
    unit = str(
        cfg.get("variables", {}).get("metadata", {}).get(variable, {}).get("unit", "")
    ).strip()
    if unit in {"", "#", "—"}:
        return _display_label_short(cfg, variable)
    return unit


def _trend_predictor_options(cfg: dict, target: str) -> list[str]:
    """模型參數加上可安全以定義式呈現的電功率負載率。"""
    options = candidate_pool(cfg, target)
    primary = cfg.get("variables", {}).get("primary", [])
    if "load_ratio" in primary and "load_ratio" not in options:
        options.append("load_ratio")
    return options


def _render_conditional_trend_panel(
    cfg: dict,
    path: Path,
    start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    machines: list[str],
) -> None:
    """以相同條件比較兩種模型，或個別呈現其中一種。"""
    st.subheader("同製冷量條件趨勢")
    st.caption(
        "GAM 與 XGBoost 可疊在同一張圖比較；兩者共用機台、目標、參數及固定製冷量，"
        "並只畫所選製冷量附近實際出現的參數 P05–P95 範圍。"
        "電功率負載率因為是 kW / 118，選取後改用公式換算。"
    )
    targets = [str(value) for value in cfg["model_validation"]["targets"]]
    selectors = st.columns([1.25, 1.0, 1.8, 2.5, 2.0])
    with selectors[1]:
        machine = st.selectbox("機台", machines, key="trend_machine")
    with selectors[2]:
        target = st.selectbox(
            "分析目標",
            targets,
            format_func=lambda value: _parameter_target_display(cfg, value),
            key="trend_target",
        )
    options = _trend_predictor_options(cfg, target)
    default_index = options.index("cwrt") if "cwrt" in options else 0
    with selectors[3]:
        predictor = st.selectbox(
            "分析參數",
            options,
            index=default_index,
            format_func=lambda value: _variable_display(cfg, value),
            key=f"trend_predictor_{target}",
        )
    formula_identity = predictor == "load_ratio"
    with selectors[0]:
        model_kind = st.selectbox(
            "趨勢模型",
            ["公式換算"]
            if formula_identity
            else ["GAM + XGBoost", "GAM", "XGBoost"],
            key=("trend_formula_kind" if formula_identity else "trend_model_kind"),
            disabled=formula_identity,
        )
    if formula_identity:
        st.info(
            "電功率負載率定義為 kW / 118；此選項顯示精確公式關係，"
            "不使用 GAM 或 XGBoost，以避免用目標解釋目標。"
        )

    try:
        if formula_identity:
            support = cached_power_load_ratio_support(
                str(path),
                path.stat().st_mtime_ns,
                str(start),
                str(end_exclusive),
                machine,
                target,
            )
        else:
            support_function = (
                cached_gam_trend_support
                if model_kind == "GAM"
                else cached_xgb_trend_support
            )
            support = support_function(
                str(path),
                path.stat().st_mtime_ns,
                str(start),
                str(end_exclusive),
                machine,
                target,
                predictor,
            )
    except ValueError as error:
        st.warning(str(error))
        return

    load_step = 1.0 if support.load_high - support.load_low >= 10.0 else 0.1
    with selectors[4]:
        fixed_load_kw = st.slider(
            "固定製冷量",
            min_value=float(support.load_low),
            max_value=float(support.load_high),
            value=float(support.load_median),
            step=load_step,
            format="%.1f kW",
            key=_widget_key(
                "trend_load",
                model_kind,
                machine,
                target,
                predictor,
                start,
                end_exclusive,
            ),
        )

    signature = (
        str(start),
        str(end_exclusive),
        model_kind,
        machine,
        target,
        predictor,
        round(float(fixed_load_kw), 6),
        path.stat().st_mtime_ns,
    )
    update_label = (
        "更新負載率公式趨勢"
        if formula_identity
        else f"更新 {model_kind} 趨勢"
    )
    run = st.button(update_label, type="primary", key="conditional_trend_run")
    if run:
        st.session_state["conditional_trend_signature"] = signature
    if st.session_state.get("conditional_trend_signature") != signature:
        st.caption(f"設定完成後請按「{update_label}」。")
        return

    gam_result: GamTrendResult | None = None
    xgb_result: XgbTrendResult | None = None
    formula_result: PowerLoadRatioTrendResult | None = None
    arguments = (
        str(path),
        path.stat().st_mtime_ns,
        str(start),
        str(end_exclusive),
        machine,
        target,
        predictor,
        float(fixed_load_kw),
    )
    try:
        if formula_identity:
            formula_result = cached_power_load_ratio_trend(
                str(path),
                path.stat().st_mtime_ns,
                str(start),
                str(end_exclusive),
                machine,
                target,
                float(fixed_load_kw),
            )
        else:
            if model_kind in {"GAM + XGBoost", "GAM"}:
                gam_result = cached_gam_trend(*arguments)
            if model_kind in {"GAM + XGBoost", "XGBoost"}:
                xgb_result = cached_xgb_trend(*arguments)
    except ValueError as error:
        st.warning(str(error))
        return

    if formula_result is not None:
        st.altair_chart(
            _power_load_ratio_trend_chart(formula_result, cfg), width="stretch"
        )
        st.markdown(
            f"**{_power_load_ratio_trend_sentence(formula_result, cfg)}**"
        )
        st.caption(
            f"{formula_result.machine}｜{formula_result.frequency}｜"
            f"有效資料 {formula_result.n_rows:,} 筆｜{formula_result.formula}｜"
            f"來源：{formula_result.source_label}。參數範圍取自固定負載 "
            f"±{formula_result.support_load_half_width_kw:g} kW 的"
            f" {formula_result.support_rows:,} 筆資料。"
            "紫線是欄位定義的精確換算，不是統計關聯、模型重要度或因果效果。"
        )
    elif gam_result is not None and xgb_result is not None:
        st.altair_chart(
            _combined_trend_chart(gam_result, xgb_result, cfg), width="stretch"
        )
        st.markdown(
            f"**{_combined_trend_sentence(gam_result, xgb_result, cfg)}**"
        )
        if not xgb_result.validated:
            st.warning(
                "XGBoost 曲線尚未通過時間外驗證："
                f"{xgb_result.validation_message}"
            )
        st.caption(
            f"{gam_result.machine}｜{gam_result.frequency}｜"
            f"有效資料 {gam_result.n_rows:,} 筆｜藍線：GAM，淡藍區：GAM 95% CI，"
            f"橘線：XGBoost。{xgb_result.validation_message}；"
            f"XGBoost 測試 R² 中位數 {xgb_result.test_r_squared:.3f}、"
            f"RMSE {xgb_result.test_rmse:.3f}、"
            f"外插比例中位數 {xgb_result.test_extrapolation_share:.1%}。"
            f"參數範圍取自固定負載 ±{gam_result.support_load_half_width_kw:g} kW 的"
            f" {gam_result.support_rows:,} 筆資料。這是條件關聯，不代表因果。"
        )
    elif xgb_result is not None:
        st.altair_chart(_xgb_trend_chart(xgb_result, cfg), width="stretch")
        st.markdown(f"**{_xgb_trend_sentence(xgb_result, cfg)}**")
        if not xgb_result.validated:
            st.warning(
                "這條曲線尚未通過時間外驗證："
                f"{xgb_result.validation_message}"
            )
        st.caption(
            f"{xgb_result.machine}｜{xgb_result.frequency}｜"
            f"有效資料 {xgb_result.n_rows:,} 筆｜"
            f"目標來源：{xgb_result.source_label}｜"
            f"{xgb_result.validation_message}｜"
            f"測試 R² 中位數 {xgb_result.test_r_squared:.3f}、"
            f"RMSE {xgb_result.test_rmse:.3f}、"
            f"測試外插比例中位數 {xgb_result.test_extrapolation_share:.1%}。"
            f"參數範圍取自固定負載 ±{xgb_result.support_load_half_width_kw:g} kW 的"
            f" {xgb_result.support_rows:,} 筆資料。這是條件關聯，不代表因果。"
        )
    elif gam_result is not None:
        st.altair_chart(_gam_trend_chart(gam_result, cfg), width="stretch")
        st.markdown(f"**{_gam_trend_sentence(gam_result, cfg)}**")
        st.caption(
            f"{gam_result.machine}｜{gam_result.frequency}｜"
            f"有效資料 {gam_result.n_rows:,} 筆｜"
            f"目標來源：{gam_result.source_label}｜淡色區域為 95% CI。"
            f"參數範圍取自固定負載 ±{gam_result.support_load_half_width_kw:g} kW 的"
            f" {gam_result.support_rows:,} 筆資料。這是同製冷量條件關聯，不代表因果。"
        )


def _display_label_short(cfg: dict, variable: str) -> str:
    item = cfg.get("variables", {}).get("metadata", {}).get(variable, {})
    return str(item.get("label", variable)).split("（")[0]


def _render_suggestion_card(row: dict, target_label: str) -> None:
    """單張建議卡；沒通過後台檢驗時只給一句話原因，不談模型準不準。"""
    badges = {
        CONFIDENCE_HIGH: ("🟢", "信心 高"),
        CONFIDENCE_MEDIUM: ("🟡", "信心 中"),
    }
    with st.container(border=True):
        icon, text = badges.get(str(row["confidence"]), ("⚪", "資料不足"))
        st.markdown(f"**{row['label']}**　{icon} {text}")
        unit = str(row["unit"])
        step = float(row["step"])
        st.caption(f"{row['hint']}：每{'降' if step < 0 else '升'} {abs(step):g} {unit}")
        if not bool(row["available"]):
            st.markdown("### —")
            st.caption(str(row["reason"]))
            return
        low, high = float(row["power_low_pct"]), float(row["power_high_pct"])
        st.markdown(f"### {min(low, high):+.1f}% ~ {max(low, high):+.1f}%")
        before = float(row["cop_before"])
        cop_low, cop_high = float(row["cop_low"]), float(row["cop_high"])
        # 目標本身是 COP 時沒有換算可言，後端會留缺值，這裡就不顯示那一行。
        if np.isfinite(before) and np.isfinite(cop_low) and np.isfinite(cop_high):
            st.caption(
                f"{target_label}變化幅度｜COP {before:.2f} → "
                f"{min(cop_low, cop_high):.2f} ~ {max(cop_low, cop_high):.2f}"
            )
        else:
            st.caption(f"{target_label}變化幅度")


def main() -> None:
    st.set_page_config(page_title="Chiller Correlation Explorer", layout="wide")
    cfg = load_config(CONFIG_PATH)
    variables = list(cfg["variables"]["primary"])
    timeseries_variables = list(
        dict.fromkeys(
            [
                *variables,
                *cfg["variables"].get("timeseries_extra", []),
            ]
        )
    )
    path = resolve(cfg, "data_dir") / cfg["input"]["analysis_file"]
    if not path.exists():
        st.error("找不到 analysis_1min.parquet，請先執行 `python -m scripts.prepare_analysis`。")
        st.stop()

    frame = load_analysis(str(path), path.stat().st_mtime_ns)
    all_machines = validate_analysis_frame(frame, timeseries_variables, cfg)
    first_day, last_day = _date_range(frame)

    st.title("國家級數據中心空調系統數據相關性分析")
    #st.caption("真實 BMS 資料｜不內插｜運轉條件 elec_kw > 0｜相關不等於因果")

    with st.sidebar:
        st.header("篩選條件")
        selected_dates = st.date_input(
            "日期區間",
            value=(first_day.date(), last_day.date()),
            min_value=first_day.date(),
            max_value=last_day.date(),
            format="YYYY-MM-DD",
        )
        selected_machines = st.multiselect(
            "機台", all_machines, default=all_machines
        )
        frequencies = list(cfg["resample"]["scan"])
        default_frequency = str(cfg["dashboard"]["default_frequency"])
        frequency = st.selectbox(
            "分析頻率",
            frequencies,
            index=frequencies.index(default_frequency),
        )
        x = st.selectbox(
            "X 變數",
            variables,
            index=0,
            format_func=lambda value: _variable_display(cfg, value),
        )
        y_options = [variable for variable in variables if variable != x]
        y = st.selectbox(
            "Y 變數",
            y_options,
            index=0,
            format_func=lambda value: _variable_display(cfg, value),
        )

    if len(selected_dates) != 2 or not selected_machines:
        st.info("請選擇完整日期區間與至少一台機台。")
        st.stop()
    start = pd.Timestamp(selected_dates[0])
    end_exclusive = pd.Timestamp(selected_dates[1]) + timedelta(days=1)
    selected = filter_period_and_machines(
        frame, start, end_exclusive, selected_machines
    )
    if len(selected) < 3:
        st.warning("目前篩選條件下資料不足。")
        st.stop()
    view = resampled_view(selected, frequency, timeseries_variables, cfg)
    if len(view) < 3:
        st.warning("降頻後資料不足。")
        st.stop()
    correlations = corr_matrices(view, variables, frequency)
    pair_n = int(correlations.n_pairwise.loc[x, y])
    pearson_r = float(correlations.pearson.loc[x, y])
    spearman_r = float(correlations.spearman.loc[x, y])
    x_label = _variable_display(cfg, x)
    y_label = _variable_display(cfg, y)

    # 現階段開放既有探索功能及具有時間外測試的模型驗證。
    # Lag、Partial、MI、Verdict、品質頁與舊版樣本內多元 UI 仍不建立分頁。
    (
        panel_tab,
        gam_tab,
        timestamp_tab,
        query_tab,
        overview,
        matrix_tab,
        model_tab,
    ) = st.tabs(
        [
            "參數看板",
            "GAM + XGBoost 趨勢",
            "Timestamp 趨勢查詢",
            "資料檢視表",
            "OLS 線性回歸",
            "相關矩陣",
            "模型驗證",
        ]
    )

    with panel_tab:
        _render_parameter_panel(
            cfg, path, start, end_exclusive, selected_machines
        )

    with gam_tab:
        _render_conditional_trend_panel(
            cfg, path, start, end_exclusive, selected_machines
        )

    with timestamp_tab:
        st.subheader("Timestamp 趨勢查詢")
        st.caption(
            "使用側邊欄的日期、機台與分析頻率查詢時間趨勢；可用滑鼠框選或滾輪縮放時間軸。"
        )
        selector_variables, selector_mode = st.columns([3, 2])
        with selector_variables:
            default_trend_variables = [
                variable
                for variable in cfg["dashboard"].get(
                    "timeseries_default_variables", ["elec_kw", "cwrt"]
                )
                if variable in timeseries_variables
            ]
            trend_variables = st.multiselect(
                "顯示變數（可複選）",
                timeseries_variables,
                default=default_trend_variables,
                format_func=lambda value: _variable_display(cfg, value),
                max_selections=int(cfg["dashboard"]["timeseries_max_variables"]),
                key="timestamp_variables",
                help="最多選擇 6 個變數；顏色表示變數，線型表示機台。",
            )
        with selector_mode:
            mode_labels = {
                "標準化趨勢": "standardized",
                "原始值分圖": "faceted",
                "雙軸原始值": "dual_axis",
            }
            selected_mode_label = st.radio(
                "顯示模式",
                list(mode_labels),
                horizontal=True,
                key="timestamp_display_mode",
                help=(
                    "標準化適合比較轉折；分圖保留各變數尺度；雙軸只接受一至兩個變數。"
                ),
            )
            timestamp_mode = mode_labels[selected_mode_label]

        if not trend_variables:
            st.info("請至少選擇一個要顯示的變數。")
        else:
            trend_table = _timestamp_query_table(view, trend_variables)
            if timestamp_mode == "dual_axis" and len(trend_variables) > 2:
                st.warning("雙軸原始值最多只能選擇兩個變數；請減少變數或切換其他模式。")
                chart = None
            else:
                chart, plotted, total_points, trend_warnings = _timestamp_chart(
                    view,
                    trend_variables,
                    timestamp_mode,
                    frequency,
                    cfg,
                    int(cfg["dashboard"]["timeseries_max_points"]),
                )
                for warning in trend_warnings:
                    st.warning(warning)
                if chart is None:
                    st.warning("目前篩選條件下，選定變數沒有可顯示的數值。")
                else:
                    st.altair_chart(chart, width="stretch")
                    sampling_text = (
                        f"圖表顯示全部 {total_points:,} 個數值點。"
                        if plotted == total_points
                        else (
                            f"完整資料有 {total_points:,} 個數值點；為維持互動效能，"
                            f"圖表等距顯示 {plotted:,} 點。"
                        )
                    )
                    mode_explanation = {
                        "standardized": (
                            "Z-score 依目前期間內的每台機台、每個變數分別計算；"
                            "tooltip 仍顯示原始值與單位。"
                        ),
                        "faceted": "每個變數使用獨立 Y 軸，圖與圖之間只比較時間變化。",
                        "dual_axis": "第一個變數使用左軸，第二個變數使用右軸。",
                    }[timestamp_mode]
                    st.caption(
                        f"{sampling_text} {mode_explanation} 線與線之間不補值；"
                        f"timestamp 是 {frequency} 時間桶起點。"
                    )

        if trend_variables:
            with st.expander(
                f"完整 Timestamp 資料（原始值、未做繪圖抽樣，共 {len(trend_table):,} 列）",
                expanded=False,
            ):
                page_sizes = [
                    int(size) for size in cfg["dashboard"]["full_table_page_sizes"]
                ]
                default_page_size = int(
                    cfg["dashboard"]["full_table_default_page_size"]
                )
                trend_signature = (
                    start,
                    end_exclusive,
                    tuple(selected_machines),
                    frequency,
                    tuple(trend_variables),
                )
                page_size = st.selectbox(
                    "每頁筆數",
                    page_sizes,
                    index=page_sizes.index(default_page_size),
                    key=_widget_key("timestamp_table_page_size", *trend_signature),
                )
                total_pages = max(
                    (len(trend_table) + page_size - 1) // page_size, 1
                )
                page = int(
                    st.number_input(
                        "頁碼",
                        min_value=1,
                        max_value=total_pages,
                        value=1,
                        step=1,
                        key=_widget_key(
                            "timestamp_table_page", *trend_signature, page_size
                        ),
                    )
                )
                page_table, _, first_row, last_row = _page_rows(
                    trend_table, page, page_size
                )
                column_config: dict[str, object] = {
                    "timestamp": st.column_config.DatetimeColumn(
                        "timestamp", format="YYYY-MM-DD HH:mm:ss"
                    ),
                    MACHINE_COL: "機台",
                    N_SAMPLES_COL: st.column_config.NumberColumn(
                        "桶內樣本數", format="%d"
                    ),
                    COMPLETENESS_COL: st.column_config.NumberColumn(
                        "完整率 (0–1)", format="%.3f"
                    ),
                }
                column_config.update(
                    {
                        variable: _variable_display(cfg, variable)
                        for variable in trend_variables
                    }
                )
                st.dataframe(
                    page_table,
                    width="stretch",
                    hide_index=True,
                    column_config=column_config,
                )
                st.caption(
                    f"第 {page:,}/{total_pages:,} 頁｜顯示第 {first_row:,}–{last_row:,} 列，"
                    f"總計 {len(trend_table):,} 列。完整表保留量測缺值，"
                    "不以繪圖點數限制。"
                )

    with query_tab:
        _render_duckdb_view(
            path,
            path.stat().st_mtime_ns,
            start,
            end_exclusive,
            selected_machines,
            frequency,
            timeseries_variables,
            cfg,
        )

    with overview:
        columns = st.columns(3)
        columns[0].metric("有效配對 n", f"{pair_n:,}")
        columns[1].metric("Pearson", _format_metric(pearson_r))
        columns[2].metric("Spearman", _format_metric(spearman_r))

        st.divider()
        st.subheader("OLS 線性回歸")
        if "cop" in {x, y}:
            st.info(
                "COP 使用 BMS 原始點位，不以製冷量／主機功率重算；"
                "零值、負值與極端值依目前規則保留，因此可能明顯影響 OLS。"
            )
        grouping_label = st.radio(
            "模型分組",
            ["分機台", "合併"],
            index=0 if cfg["regression"]["default_grouping"] == "per_machine" else 1,
            horizontal=True,
            help="分機台是預設；合併線可能混入機台與季節差異。",
        )
        regression_method = "ols"
        regression_grouping = "per_machine" if grouping_label == "分機台" else "pooled"
        #if regression_grouping == "pooled" and len(selected_machines) > 1:
            #st.warning("合併模型沒有控制 machine，可能混入機台、季節與負載範圍差異。")

        regression = cached_regression(
            str(path),
            path.stat().st_mtime_ns,
            str(start),
            str(end_exclusive),
            tuple(selected_machines),
            frequency,
            x,
            y,
            regression_method,
            regression_grouping,
        )
        for warning in regression.warnings:
            st.warning(warning)
        if not regression.curves.empty:
            chart, plotted = _regression_chart(
                view,
                regression,
                x,
                y,
                x_label,
                y_label,
                cfg,
                int(cfg["dashboard"]["scatter_max_points"]),
            )
            st.altair_chart(chart, width="stretch")
            st.caption(
                f"散點最多顯示 {plotted:,} 點；回歸使用完整有效配對。"
                "模型方向是 Y 對 X；反轉 X/Y 會得到不同模型。"
                "這些曲線是樣本內描述，不是預測或因果效果。"
            )
            active_thresholds = [
                annotation
                for annotation in (
                    _threshold_annotation(cfg, x),
                    _threshold_annotation(cfg, y),
                )
                if annotation is not None
            ]
            if active_thresholds:
                st.caption(
                    "紅色虛線只標示目前固定 threshold："
                    + "；".join(str(item["label"]) for item in active_thresholds)
                    + "。不會用來排除資料或改變 OLS。"
                )

        st.markdown("#### 實際 OLS 算式")
        successful_formulas = regression.summary[regression.summary["status"] == "ok"]
        if successful_formulas.empty:
            st.info("目前條件沒有可顯示的 OLS 算式。")
        else:
            for row in successful_formulas.itertuples(index=False):
                st.markdown(f"**{row.group}**")
                st.code(row.formula, language=None)
        x_unit = str(
            cfg.get("variables", {}).get("metadata", {}).get(x, {}).get("unit", "—")
        )
        y_unit = str(
            cfg.get("variables", {}).get("metadata", {}).get(y, {}).get("unit", "—")
        )
        st.caption(
            f"算式採 Y = a × X + b；a 的單位為 {y_unit}/{x_unit}，"
            f"b 的單位為 {y_unit}。係數使用完整有效配對，不使用散點抽樣。"
        )

        complete_table = _complete_pair_table(view, x, y)
        with st.expander(
            f"完整降頻資料（未抽樣，共 {len(complete_table):,} 列）",
            expanded=False,
        ):
            st.caption(
                f"此表包含目前篩選條件下的全部有效 X/Y 配對，沒有繪圖抽樣。"
                f"timestamp 是 {frequency} 時間桶起點；例如 00:00 代表從 00:00 開始的桶。"
            )
            page_sizes = [int(size) for size in cfg["dashboard"]["full_table_page_sizes"]]
            default_page_size = int(cfg["dashboard"]["full_table_default_page_size"])
            filter_signature = (
                start,
                end_exclusive,
                tuple(selected_machines),
                frequency,
                x,
                y,
            )
            page_size = st.selectbox(
                "每頁筆數",
                page_sizes,
                index=page_sizes.index(default_page_size),
                key=_widget_key("full_table_page_size", *filter_signature),
            )
            total_pages = max((len(complete_table) + page_size - 1) // page_size, 1)
            page = int(
                st.number_input(
                    "頁碼",
                    min_value=1,
                    max_value=total_pages,
                    value=1,
                    step=1,
                    key=_widget_key(
                        "full_table_page", *filter_signature, page_size
                    ),
                )
            )
            page_table, _, first_row, last_row = _page_rows(
                complete_table, page, page_size
            )
            st.dataframe(
                page_table,
                width="stretch",
                hide_index=True,
                column_config={
                    "timestamp": st.column_config.DatetimeColumn(
                        "時間桶起點", format="YYYY-MM-DD HH:mm:ss"
                    ),
                    MACHINE_COL: "機台",
                    x: x_label,
                    y: y_label,
                    N_SAMPLES_COL: st.column_config.NumberColumn(
                        "桶內樣本數", format="%d"
                    ),
                    COMPLETENESS_COL: st.column_config.NumberColumn(
                        "完整率 (0–1)", format="%.3f"
                    ),
                },
            )
            st.caption(
                f"第 {page:,}/{total_pages:,} 頁｜顯示第 {first_row:,}–{last_row:,} 列，"
                f"總計 {len(complete_table):,} 列。切換頁碼可查看全部資料。"
            )

        st.markdown("#### 模型摘要")
        summary_columns = [
            "group", "n", "formula", "intercept", "slope", "r_squared", "mae",
            "rmse", "residual_lag1", "status",
        ]
        display_summary = regression.summary.copy()
        for coefficient in ("intercept", "slope"):
            display_summary[coefficient] = display_summary[coefficient].map(
                lambda value: "—" if not np.isfinite(value) else f"{value:.4f}"
            )
        display_summary["status"] = display_summary["status"].replace(
            {
                "ok": "正常",
                "insufficient_rows": "資料不足",
                "constant_x": "X 無變異",
                "constant_y": "Y 無變異",
            }
        )
        st.dataframe(
            display_summary[summary_columns],
            width="stretch",
            hide_index=True,
            column_config={
                "group": "機台／群組",
                "n": st.column_config.NumberColumn("n", format="%d"),
                "formula": "實際算式（Y = a × X + b）",
                "intercept": f"截距 b ({y_unit})",
                "slope": f"斜率 a ({y_unit}/{x_unit})",
                "r_squared": st.column_config.NumberColumn("樣本內 R²", format="%.4f"),
                "mae": st.column_config.NumberColumn("MAE", format="%.4f"),
                "rmse": st.column_config.NumberColumn("RMSE", format="%.4f"),
                "residual_lag1": st.column_config.NumberColumn(
                    "殘差 lag-1", format="%.4f"
                ),
                "status": "狀態",
            },
        )
        st.caption(
            "目前只呈現單變數 OLS。R²、MAE 與 RMSE 都是本批樣本內描述；"
            "公式不代表未來預測或因果效果。"
        )

        with st.expander("殘差診斷", expanded=False):
            if regression.residuals.empty:
                st.info("目前沒有可診斷的殘差。")
            else:
                residual_left, residual_right = st.columns(2)
                residual_scatter, residual_time = _residual_charts(
                    regression,
                    int(cfg["dashboard"]["scatter_max_points"]),
                )
                with residual_left:
                    st.altair_chart(residual_scatter, width="stretch")
                    st.caption("若殘差隨擬合值呈漏斗或曲線，線性與同方差假設可能不合適。")
                with residual_right:
                    st.altair_chart(residual_time, width="stretch")
                    st.caption("殘差長時間同方向或 lag-1 偏高，代表時間相依仍存在。")

    with model_tab:
        st.subheader("MLR 與 XGBoost 時間外驗證")
        rolling = cfg["model_validation"]["rolling"]
        st.caption(
            "每台機台分開建模；兩種模型使用同一批共同完整列。預設以日曆窗切出最多 "
            f"{int(rolling['n_segments'])} 個測試段，每段 {int(rolling['segment_days'])} 天，"
            f"測試期之前保留 {int(rolling['validation_days'])} 天作驗證期。"
            "期間不足時自動退回單次切分並提示。Tagname threshold 不參與選樣或模型。"
        )
        model_settings = cfg["model_validation"]
        selector_target, selector_features, selector_hac = st.columns([2, 5, 2])
        with selector_target:
            model_targets = list(model_settings["targets"])
            model_target = st.selectbox(
                "分析目標",
                model_targets,
                format_func=lambda value: _variable_display(cfg, value),
                key="model_validation_target",
            )
        model_predictor_options = selectable_predictors(cfg, model_target)
        with selector_features:
            model_predictors = st.multiselect(
                "解釋變數",
                model_predictor_options,
                default=default_predictors(cfg, model_target),
                format_func=lambda value: _variable_display(cfg, value),
                key=f"model_validation_predictors_{model_target}",
                help=(
                    "thermal_kw 由系統固定作為負載控制，不需重複選。"
                    "確定性洩漏欄位不會出現在選單。"
                ),
            )
        with selector_hac:
            hac_options = [
                int(value) for value in model_settings["hac_hours_options"]
            ]
            default_hac = int(model_settings["default_hac_hours"])
            model_hac_hours = st.selectbox(
                "HAC 時間窗",
                hac_options,
                index=hac_options.index(default_hac),
                format_func=lambda value: f"{value} 小時",
                key="model_validation_hac",
                help="只修正 MLR 標準誤與信賴區間，不改變係數。",
            )

        st.info(
            "負載控制固定使用冰水主機製冷量 thermal_kw。它不是清洗門檻；"
            "固定負載情境會把調整前後的 thermal_kw 設為完全相同的數值。"
        )
        selection_error: str | None = None
        try:
            validate_model_selection(view, model_target, model_predictors, cfg)
        except ValueError as error:
            selection_error = str(error)
            st.error(selection_error)

        model_signature = (
            str(start),
            str(end_exclusive),
            tuple(selected_machines),
            frequency,
            model_target,
            tuple(model_predictors),
            int(model_hac_hours),
            path.stat().st_mtime_ns,
        )
        if st.button(
            "執行模型驗證",
            type="primary",
            disabled=selection_error is not None,
            key="run_model_validation",
        ):
            st.session_state["model_validation_signature"] = model_signature

        if st.session_state.get("model_validation_signature") != model_signature:
            st.caption(
                "設定改變後請按「執行模型驗證」。一般切換結果分頁或調整固定負載情境"
                "不會重新訓練模型。"
            )
        elif selection_error is None:
            try:
                validation_result = cached_model_validation(
                    str(path),
                    path.stat().st_mtime_ns,
                    str(start),
                    str(end_exclusive),
                    tuple(selected_machines),
                    frequency,
                    model_target,
                    tuple(model_predictors),
                    int(model_hac_hours),
                )
            except (RuntimeError, ValueError) as error:
                st.error(str(error))
            else:
                for warning in validation_result.warnings:
                    st.warning(warning)

                linear_tab, comparison_tab, scenario_tab = st.tabs(
                    ["線性解釋", "模型比較", "固定製冷量情境"]
                )
                with linear_tab:
                    st.markdown("#### 實際多元 OLS 算式")
                    for row in validation_result.formulas.itertuples(index=False):
                        st.markdown(f"**{row.machine}**")
                        st.code(row.formula, language=None)
                        st.caption(
                            f"訓練列數 {row.n_train:,}｜訓練 Adjusted R² "
                            f"{row.adjusted_r_squared_train:.4f}｜"
                            f"設計矩陣 rank {row.rank}/{row.feature_count}"
                        )

                    st.altair_chart(
                        _model_coefficient_chart(
                            validation_result.coefficients, cfg
                        ),
                        width="stretch",
                    )
                    coefficient_table = validation_result.coefficients.copy()
                    coefficient_table["feature_label"] = coefficient_table[
                        "feature"
                    ].map(lambda value: _variable_display(cfg, str(value)))
                    coefficient_table["role"] = coefficient_table["role"].replace(
                        {"load_control": "固定負載控制", "predictor": "解釋變數"}
                    )
                    st.dataframe(
                        coefficient_table[
                            [
                                "machine",
                                "feature",
                                "feature_label",
                                "role",
                                "raw_coefficient",
                                "standardized_coefficient",
                                "standardized_ci_low",
                                "standardized_ci_high",
                                "hac_pvalue",
                                "ci_crosses_zero",
                                "vif",
                                "vif_high",
                            ]
                        ],
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "machine": "機台",
                            "feature": "欄名",
                            "feature_label": "實際名稱",
                            "role": "模型角色",
                            "raw_coefficient": st.column_config.NumberColumn(
                                "原始係數", format="%+.6g"
                            ),
                            "standardized_coefficient": st.column_config.NumberColumn(
                                "標準化 β", format="%+.4f"
                            ),
                            "standardized_ci_low": st.column_config.NumberColumn(
                                "HAC CI 下限", format="%+.4f"
                            ),
                            "standardized_ci_high": st.column_config.NumberColumn(
                                "HAC CI 上限", format="%+.4f"
                            ),
                            "hac_pvalue": st.column_config.NumberColumn(
                                "HAC p-value", format="%.4g"
                            ),
                            "ci_crosses_zero": "CI 跨 0",
                            "vif": st.column_config.NumberColumn("VIF", format="%.2f"),
                            "vif_high": "高 VIF",
                        },
                    )
                    st.caption(
                        "原始係數保留實際單位；標準化 β 用來比較同一模型內的相對幅度。"
                        "係數不是影響百分比；高 VIF 代表個別係數難以拆開解讀。"
                    )

                    with st.expander("時間切分與共同完整列", expanded=False):
                        st.dataframe(
                            validation_result.splits,
                            width="stretch",
                            hide_index=True,
                        )
                        st.caption(
                            "切分在每台機台內依 timestamp 進行；同一筆資料不會跨越不同切分。"
                        )

                with comparison_tab:
                    st.markdown("#### 驗證有效性")
                    st.caption(
                        "樹模型無法外插。任一解釋變數有太多測試樣本落在訓練範圍外時，"
                        "該段的 MLR 與 XGBoost 指標不可直接比較；先看這張圖再看下面的指標。"
                    )
                    st.altair_chart(
                        _model_extrapolation_chart(validation_result.splits, cfg),
                        width="stretch",
                    )
                    st.markdown("#### 每段 Test RMSE")
                    st.altair_chart(
                        _model_metric_chart(validation_result.metrics),
                        width="stretch",
                    )
                    comparison_table = validation_result.comparisons.copy()
                    comparison_table["xgb_rmse_improvement_pct"] = (
                        comparison_table["xgb_rmse_improvement"] * 100.0
                    )
                    comparison_table["mean_extrapolation_share"] = (
                        comparison_table["mean_extrapolation_share"] * 100.0
                    )
                    st.dataframe(
                        comparison_table,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "machine": "機台",
                            "n_segments": st.column_config.NumberColumn(
                                "測試段數", format="%d"
                            ),
                            "n_comparable_segments": st.column_config.NumberColumn(
                                "可比較段數", format="%d"
                            ),
                            "mean_extrapolation_share": st.column_config.NumberColumn(
                                "平均外插比例", format="%.1f%%"
                            ),
                            "xgb_better_segments": st.column_config.NumberColumn(
                                "XGBoost 較佳段數", format="%d"
                            ),
                            "mlr_positive_r_squared_segments": st.column_config.NumberColumn(
                                "MLR 正 R² 段數", format="%d"
                            ),
                            "mlr_test_rmse": st.column_config.NumberColumn(
                                "MLR Test RMSE", format="%.4f"
                            ),
                            "xgb_test_rmse": st.column_config.NumberColumn(
                                "XGBoost Test RMSE", format="%.4f"
                            ),
                            "xgb_rmse_improvement": None,
                            "xgb_rmse_improvement_pct": st.column_config.NumberColumn(
                                "XGBoost RMSE 改善", format="%+.1f%%"
                            ),
                            "mlr_test_r_squared": st.column_config.NumberColumn(
                                "MLR Test R²", format="%.4f"
                            ),
                            "xgb_test_r_squared": st.column_config.NumberColumn(
                                "XGBoost Test R²", format="%.4f"
                            ),
                            "interpretation": "判讀",
                        },
                    )
                    st.dataframe(
                        validation_result.metrics,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "machine": "機台",
                            "model": "模型",
                            "split": "資料段",
                            "n": st.column_config.NumberColumn("n", format="%d"),
                            "mae": st.column_config.NumberColumn("MAE", format="%.4f"),
                            "rmse": st.column_config.NumberColumn(
                                "RMSE", format="%.4f"
                            ),
                            "r_squared": st.column_config.NumberColumn(
                                "R²", format="%.4f"
                            ),
                        },
                    )

                    prediction_chart, plotted_predictions, total_predictions = (
                        _model_prediction_chart(
                            validation_result.predictions,
                            int(cfg["dashboard"]["scatter_max_points"]),
                        )
                    )
                    st.altair_chart(prediction_chart, width="stretch")
                    st.caption(
                        f"Actual-vs-predicted 散點顯示 {plotted_predictions:,}/"
                        f"{total_predictions:,} 筆測試列；所有指標仍使用完整測試集。"
                    )

                    st.markdown("#### XGBoost 測試集 permutation importance")
                    st.altair_chart(
                        _model_importance_chart(validation_result.importance, cfg),
                        width="stretch",
                    )
                    st.caption(
                        "占比只描述打亂單一欄位後 Test RMSE 的增加量，不是因果比例。"
                        "高度相關特徵會互相分攤 importance。"
                    )

                with scenario_tab:
                    available_machines = sorted(validation_result.bundles)
                    scenario_machine = st.selectbox(
                        "機台",
                        available_machines,
                        key="model_scenario_machine",
                    )
                    bundle = validation_result.bundles[scenario_machine]
                    load_series = bundle.reference[bundle.load_control].astype(float)
                    scenario_load = float(load_series.median())
                    scenario_controls = st.columns(4)
                    with scenario_controls[0]:
                        fixed_load = float(
                            st.number_input(
                                "固定製冷量 (kW)",
                                value=scenario_load,
                                step=1.0,
                                format="%.2f",
                                key=f"fixed_load_{scenario_machine}_{model_target}",
                            )
                        )
                    controllable = [
                        feature
                        for feature in model_settings["controllable_features"]
                        if feature in bundle.features
                    ]
                    if not controllable:
                        st.info(
                            "目前模型沒有選入 CHST、Flow 或 CWRT，無法建立可調參數情境。"
                        )
                    else:
                        with scenario_controls[1]:
                            scenario_parameter = st.selectbox(
                                "調整參數",
                                controllable,
                                format_func=lambda value: _variable_display(cfg, value),
                                key=f"scenario_parameter_{scenario_machine}_{model_target}",
                            )
                        parameter_unit = str(
                            cfg["variables"]["metadata"]
                            .get(scenario_parameter, {})
                            .get("unit", "")
                        )
                        parameter_step = 0.1 if parameter_unit == "°C" else 1.0
                        with scenario_controls[2]:
                            scenario_delta = float(
                                st.number_input(
                                    f"調整量 ({parameter_unit or '原始單位'})",
                                    value=-0.5
                                    if parameter_unit == "°C"
                                    else -1.0,
                                    step=parameter_step,
                                    format="%.2f",
                                    key=(
                                        f"scenario_delta_{scenario_machine}_"
                                        f"{model_target}_{scenario_parameter}"
                                    ),
                                )
                            )
                        support_labels = {
                            "目前製冷量 ±5%": "relative_band",
                            "相同負載十分位": "decile",
                        }
                        with scenario_controls[3]:
                            support_label = st.selectbox(
                                "歷史支持範圍",
                                list(support_labels),
                                key=f"support_method_{scenario_machine}_{model_target}",
                            )
                        scenario_result = predict_fixed_load_scenario(
                            validation_result,
                            scenario_machine,
                            fixed_load,
                            scenario_parameter,
                            scenario_delta,
                            support_labels[support_label],
                            cfg,
                        )
                        for warning in scenario_result.warnings:
                            st.warning(warning)

                        support_row = scenario_result.support.iloc[0]
                        support_columns = st.columns(3)
                        support_columns[0].metric(
                            "固定製冷量",
                            f"{fixed_load:,.2f} kW",
                            help="MLR 與 XGBoost 的調整前後輸入皆使用此完全相同數值。",
                        )
                        support_columns[1].metric(
                            "相近負載歷史列",
                            f"{int(support_row['support_rows']):,}",
                        )
                        support_columns[2].metric(
                            "歷史負載範圍",
                            f"{support_row['load_lower']:,.1f}–"
                            f"{support_row['load_upper']:,.1f} kW",
                        )
                        scenario_predictions = scenario_result.predictions.copy()
                        scenario_predictions["change_percent_pct"] = (
                            scenario_predictions["change_percent"] * 100.0
                        )
                        st.dataframe(
                            scenario_predictions,
                            width="stretch",
                            hide_index=True,
                            column_config={
                                "machine": "機台",
                                "model": "模型",
                                "target": "目標",
                                "baseline_prediction": st.column_config.NumberColumn(
                                    "調整前預測", format="%.4f"
                                ),
                                "scenario_prediction": st.column_config.NumberColumn(
                                    "調整後預測", format="%.4f"
                                ),
                                "change": st.column_config.NumberColumn(
                                    "預測變化", format="%+.4f"
                                ),
                                "change_percent": None,
                                "change_percent_pct": st.column_config.NumberColumn(
                                    "相對變化", format="%+.2f%%"
                                ),
                            },
                        )
                        st.caption(
                            f"{support_label} 只用來建立其他欄位的歷史基準與支持範圍；"
                            "真正送入兩個情境模型的 thermal_kw 都固定為上方同一數值。"
                        )
                        with st.expander("查看調整前後完整模型輸入", expanded=False):
                            input_table = scenario_result.inputs.copy()
                            input_table["variable_label"] = input_table[
                                "variable"
                            ].map(lambda value: _variable_display(cfg, str(value)))
                            st.dataframe(
                                input_table,
                                width="stretch",
                                hide_index=True,
                                column_config={
                                    "variable": "欄名",
                                    "variable_label": "實際名稱",
                                    "baseline": st.column_config.NumberColumn(
                                        "調整前", format="%.4f"
                                    ),
                                    "scenario": st.column_config.NumberColumn(
                                        "調整後", format="%.4f"
                                    ),
                                    "delta": st.column_config.NumberColumn(
                                        "差值", format="%+.4f"
                                    ),
                                    "fixed": "固定不變",
                                },
                            )

    _DISABLED_TARGET_UI = r"""
    暫停顯示：多元目標分析 UI。後端 src/analysis/target.py 仍保留。
    with target_tab:
        st.subheader("動態目標變數分析")
        st.caption(
            "選擇一個目標 Y、多個候選 X 與控制變數；模型使用目前日期、機台與頻率下的"
            "全部共同完整資料列。結果描述條件關聯，不代表因果。"
        )
        settings = cfg["target_analysis"]
        selector_left, selector_middle, selector_right = st.columns(3)
        with selector_left:
            default_target = str(settings["default_target"])
            target = st.selectbox(
                "目標變數 Y",
                variables,
                index=variables.index(default_target),
                key="target_analysis_y",
            )
        predictor_options = [variable for variable in variables if variable != target]
        default_predictors = [
            variable
            for variable in settings["default_predictors"]
            if variable in predictor_options
        ]
        if not default_predictors and predictor_options:
            default_predictors = predictor_options[:1]
        with selector_middle:
            predictors = st.multiselect(
                "候選解釋變數 X",
                predictor_options,
                default=default_predictors,
                key=f"target_predictors_{target}",
                help="所有 X 會同時放進多元模型；高 VIF 只警告，不會自動刪欄。",
            )
        control_options = [MACHINE_COL] + [
            variable
            for variable in variables
            if variable != target and variable not in predictors
        ]
        default_controls = [
            control
            for control in settings["default_controls"]
            if control in control_options
        ]
        with selector_right:
            controls = st.multiselect(
                "控制變數",
                control_options,
                default=default_controls,
                key=_widget_key("target_controls", target, tuple(predictors)),
                help="每個 X 的 Partial 會控制其他已選 X，再加上這裡選定的控制變數。",
            )

        option_left, option_middle, option_right = st.columns(3)
        with option_left:
            grouping_label = st.radio(
                "目標模型分組",
                ["分機台", "合併"],
                index=0 if settings["default_grouping"] == "per_machine" else 1,
                horizontal=True,
                key="target_grouping",
            )
            target_grouping = "per_machine" if grouping_label == "分機台" else "pooled"
        with option_middle:
            hac_options = [int(value) for value in settings["hac_hours_options"]]
            default_hac = int(settings["default_hac_hours"])
            hac_hours = st.selectbox(
                "HAC 時間窗（小時）",
                hac_options,
                index=hac_options.index(default_hac),
                key="target_hac_hours",
                help="依分析頻率換算 maxlags；只修正標準誤與信賴區間，不改 OLS 係數。",
            )
        with option_right:
            metadata = cfg["variables"].get("metadata", {})
            categories = sorted(
                {
                    metadata.get(variable, {}).get("category", "未分類")
                    for variable in predictors
                }
            )
            st.markdown("**目前 X 類型**")
            st.caption("、".join(categories) if categories else "尚未選擇")

        signature = (
            str(start),
            str(end_exclusive),
            tuple(selected_machines),
            frequency,
            target,
            tuple(predictors),
            tuple(controls),
            target_grouping,
            int(hac_hours),
            path.stat().st_mtime_ns,
        )
        if st.button(
            "執行目標分析",
            type="primary",
            disabled=not predictors,
            key="run_target_analysis",
        ):
            st.session_state["target_analysis_signature"] = signature

        if not predictors:
            st.info("請至少選擇一個候選解釋變數 X。")
        elif st.session_state.get("target_analysis_signature") != signature:
            st.info("設定已就緒；按「執行目標分析」後才會計算，避免每次操作都重跑 HAC。")
        else:
            try:
                target_result = cached_target_analysis(
                    str(path),
                    path.stat().st_mtime_ns,
                    str(start),
                    str(end_exclusive),
                    tuple(selected_machines),
                    frequency,
                    target,
                    tuple(predictors),
                    tuple(controls),
                    target_grouping,
                    int(hac_hours),
                )
            except ValueError as error:
                st.error(str(error))
            else:
                for warning in target_result.warnings:
                    st.warning(warning)

                summaries = target_result.summaries
                successful = summaries[summaries["status"] == "ok"]
                coefficients = target_result.coefficients
                metric_columns = st.columns(4)
                metric_columns[0].metric(
                    "共同完整列",
                    f"{int(successful['n'].sum()):,}" if not successful.empty else "0",
                    help="分機台時為各機台模型有效列加總。",
                )
                metric_columns[1].metric("模型群組", f"{len(successful):,}")
                adjusted = successful["adjusted_r_squared"].median()
                metric_columns[2].metric(
                    "Adjusted R² 中位數",
                    "—" if not np.isfinite(adjusted) else f"{adjusted:.3f}",
                )
                maximum_vif = (
                    coefficients["vif"].replace([np.inf, -np.inf], np.nan).max()
                    if not coefficients.empty
                    else np.nan
                )
                metric_columns[3].metric(
                    "最大有限 VIF",
                    "—" if not np.isfinite(maximum_vif) else f"{maximum_vif:.2f}",
                )

                if coefficients.empty:
                    st.warning("目前設定沒有成功建立任何模型，請查看上方警告及摘要。")
                else:
                    st.altair_chart(
                        _target_forest_chart(coefficients), width="stretch"
                    )
                    st.caption(
                        "點是標準化多元 OLS 係數，橫線是 HAC 95% CI；每個模型群組的所有"
                        "係數使用同一批完整列。CI 跨 0 代表目前方向不明確。"
                    )

                    coefficient_columns = [
                        "group",
                        "predictor",
                        "category",
                        "n",
                        "spearman_r",
                        "partial_r",
                        "partial_controls",
                        "standardized_coefficient",
                        "hac_ci_low",
                        "hac_ci_high",
                        "ci_crosses_zero",
                        "vif",
                        "vif_high",
                        "mutual_information",
                        "stability",
                    ]
                    st.dataframe(
                        coefficients[coefficient_columns],
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "group": "機台／群組",
                            "predictor": "X",
                            "category": "變數類型",
                            "n": st.column_config.NumberColumn("n", format="%d"),
                            "spearman_r": st.column_config.NumberColumn(
                                "Spearman", format="%+.4f"
                            ),
                            "partial_r": st.column_config.NumberColumn(
                                "動態 Partial", format="%+.4f"
                            ),
                            "partial_controls": "Partial 實際控制",
                            "standardized_coefficient": st.column_config.NumberColumn(
                                "標準化 β", format="%+.4f"
                            ),
                            "hac_ci_low": st.column_config.NumberColumn(
                                "HAC CI 下限", format="%+.4f"
                            ),
                            "hac_ci_high": st.column_config.NumberColumn(
                                "HAC CI 上限", format="%+.4f"
                            ),
                            "ci_crosses_zero": "CI 跨 0",
                            "vif": st.column_config.NumberColumn("VIF", format="%.3f"),
                            "vif_high": "高 VIF",
                            "mutual_information": st.column_config.NumberColumn(
                                "MI", format="%.4f"
                            ),
                            "stability": "機台／月份穩定性",
                        },
                    )

                    download_left, download_right = st.columns(2)
                    with download_left:
                        st.download_button(
                            "下載目前係數 CSV",
                            coefficients.to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"target_{target}_coefficients.csv",
                            mime="text/csv",
                        )
                    with download_right:
                        st.download_button(
                            "下載穩定性明細 CSV",
                            target_result.stability.to_csv(index=False).encode(
                                "utf-8-sig"
                            ),
                            file_name=f"target_{target}_stability.csv",
                            mime="text/csv",
                        )

                with st.expander("模型摘要與共同完整列", expanded=False):
                    st.dataframe(
                        summaries,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "n": st.column_config.NumberColumn("共同完整列", format="%d"),
                            "source_rows": st.column_config.NumberColumn(
                                "模型前列數", format="%d"
                            ),
                            "dropped_missing": st.column_config.NumberColumn(
                                "共同缺值排除", format="%d"
                            ),
                            "adjusted_r_squared": st.column_config.NumberColumn(
                                "Adjusted R²", format="%.4f"
                            ),
                            "residual_lag1": st.column_config.NumberColumn(
                                "殘差 lag-1", format="%.4f"
                            ),
                        },
                    )

                with st.expander("Tagname 說明與參考值（不篩資料）", expanded=False):
                    selected_reference_variables = [
                        target,
                        *predictors,
                        *[control for control in controls if control != MACHINE_COL],
                    ]
                    st.dataframe(
                        reference_table(
                            cfg, list(dict.fromkeys(selected_reference_variables))
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                    st.caption(
                        "來源文件的臨界值只作參考顯示。H_P／L_P 的單位與參考值單位不一致，"
                        "不進行數值比較；所有參考值均不參與清洗、模型或樣本排除。"
                    )

    """

    with matrix_tab:
        method = st.radio("矩陣方法", ["Spearman", "Pearson"], horizontal=True)
        matrix = correlations.spearman if method == "Spearman" else correlations.pearson
        display_names = {
            variable: _variable_display(cfg, variable) for variable in variables
        }
        display_matrix = matrix.rename(index=display_names, columns=display_names)
        st.dataframe(
            display_matrix.style.background_gradient(
                cmap="RdBu_r", vmin=-1, vmax=1
            ).format("{:.3f}"),
            width="stretch",
        )
        st.caption(
            f"矩陣使用目前篩選後的 {frequency} 資料與 pairwise dropna；"
            "沒有套用 Tagname 臨界值，也不標示超限點。COP 是 BMS 原始點位，"
            "未以製冷量／主機功率重算，零值、負值與極端值依目前規則保留。"
        )

    _DISABLED_OTHER_UI = r"""
    暫停顯示：Lag、Verdict 與資料品質 UI；批次分析與產物仍保留。
    with lag_tab:
        curve, optimum = cached_lag(
            str(path),
            path.stat().st_mtime_ns,
            str(start),
            str(end_exclusive),
            tuple(selected_machines),
            x,
            y,
        )
        lag_columns = st.columns(4)
        lag_columns[0].metric("Lag 0 r", _format_metric(float(optimum["r_lag0"])))
        lag_columns[1].metric("最佳 lag", f"{int(optimum['best_lag_min']):+d} min")
        lag_columns[2].metric("最佳 r", _format_metric(float(optimum["lagged_r"])))
        lag_columns[3].metric("增益", f"{float(optimum['gain']):.3f}")
        st.line_chart(curve, x="signed_lag_min", y="r", width="stretch", height=450)
        st.caption("正 lag 表示 X 領先 Y；曲線只在同機台且時間連續的區段內配對。")

    with verdict_tab:
        verdict_path = resolve(cfg, "outputs_dir") / "tables" / "verdict.csv"
        if verdict_path.exists():
            verdict = pd.read_csv(verdict_path)
            pair = verdict[
                ((verdict["var_x"] == x) & (verdict["var_y"] == y))
                | ((verdict["var_x"] == y) & (verdict["var_y"] == x))
            ]
            if not pair.empty:
                row = pair.iloc[0]
                st.subheader(f"{x} ~ {y}: {row['verdict']}")
                st.write(row["reason_zh"])
            show_columns = [
                "var_x",
                "var_y",
                "verdict",
                "direction",
                "spearman_r",
                "partial_r",
                "spearman_ci_low",
                "spearman_ci_high",
                "n_eff",
                "collinear_with_covar",
                "reason_zh",
            ]
            st.dataframe(verdict[show_columns], width="stretch", hide_index=True)
        else:
            st.info("尚未產生完整 verdict；請執行 `python -m scripts.p4_correlation`。")

    with quality_tab:
        quality_path = resolve(cfg, "artifacts_dir") / cfg["input"]["quality_report"]
        st.write(
            {
                "selected_rows_1min": len(selected),
                "resampled_rows": len(view),
                "machines": selected[MACHINE_COL].value_counts().to_dict(),
                "missing_by_variable": selected[variables].isna().sum().to_dict(),
            }
        )
        if quality_path.exists():
            quality = json.loads(quality_path.read_text(encoding="utf-8"))
            st.subheader("完整批次清洗紀錄")
            st.json(quality, expanded=False)
        st.warning("Dashboard 顯示的是統計關聯，不可直接解讀成控制效果或因果關係。")
    """


if __name__ == "__main__":
    main()
