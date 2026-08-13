"""冰水主機 value 相關性互動式 Dashboard。"""

from __future__ import annotations

import hashlib
import json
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
    pair_lag_curve,
    pair_metrics,
    resampled_view,
)
from src.analysis.prepare import (
    COMPLETENESS_COL,
    MACHINE_COL,
    N_SAMPLES_COL,
    validate_analysis_frame,
)
from src.analysis.regression import RegressionResult, fit_pair_regression
from src.analysis.target import (
    TargetAnalysisResult,
    fit_target_analysis,
    reference_table,
)
from src.preprocess.common import PROJECT_ROOT, load_config, resolve

CONFIG_PATH = PROJECT_ROOT / "config" / "analysis.yaml"


@st.cache_data(show_spinner=False)
def load_analysis(path: str, modified_ns: int) -> pd.DataFrame:
    del modified_ns  # 只用來讓檔案更新時 cache key 改變
    return pd.read_parquet(path)


@st.cache_data(show_spinner="計算落後相關…")
def cached_lag(
    path: str,
    modified_ns: int,
    start: str,
    end_exclusive: str,
    machines: tuple[str, ...],
    x: str,
    y: str,
) -> tuple[pd.DataFrame, pd.Series]:
    cfg = load_config(CONFIG_PATH)
    frame = load_analysis(path, modified_ns)
    selected = filter_period_and_machines(
        frame, pd.Timestamp(start), pd.Timestamp(end_exclusive), list(machines)
    )
    return pair_lag_curve(selected, x, y, cfg)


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


@st.cache_data(show_spinner="計算動態目標模型…")
def cached_target_analysis(
    path: str,
    modified_ns: int,
    start: str,
    end_exclusive: str,
    machines: tuple[str, ...],
    frequency: str,
    target: str,
    predictors: tuple[str, ...],
    controls: tuple[str, ...],
    grouping: str,
    hac_hours: int,
) -> TargetAnalysisResult:
    """只有按下執行後才計算；cache key 包含資料版本與完整模型設定。"""
    cfg = load_config(CONFIG_PATH)
    frame = load_analysis(path, modified_ns)
    selected = filter_period_and_machines(
        frame, pd.Timestamp(start), pd.Timestamp(end_exclusive), list(machines)
    )
    view = resampled_view(selected, frequency, list(cfg["variables"]["primary"]), cfg)
    return fit_target_analysis(
        view,
        target,
        list(predictors),
        list(controls),
        grouping,
        frequency,
        hac_hours,
        cfg,
    )


def _format_metric(value: float) -> str:
    return "—" if not np.isfinite(value) else f"{value:+.3f}"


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


def _regression_chart(
    view: pd.DataFrame,
    result: RegressionResult,
    x: str,
    y: str,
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

    scatter = (
        alt.Chart(points)
        .mark_circle(size=24, opacity=0.28)
        .encode(
            x=alt.X("x_value:Q", title=x),
            y=alt.Y("y_actual:Q", title=y),
            color=alt.Color("series:N", title="資料／曲線"),
            tooltip=[
                alt.Tooltip("timestamp:T", title="時間"),
                alt.Tooltip(f"{MACHINE_COL}:N", title="機台"),
                alt.Tooltip("x_value:Q", title=x, format=".4g"),
                alt.Tooltip("y_actual:Q", title=y, format=".4g"),
            ],
        )
    )
    regression_line = (
        alt.Chart(curves)
        .mark_line(size=3)
        .encode(
            x=alt.X("x_value:Q", title=x),
            y=alt.Y("y_fitted:Q", title=y),
            color=alt.Color("series:N", title="資料／曲線"),
            tooltip=[
                alt.Tooltip("group:N", title="模型群組"),
                alt.Tooltip("x_value:Q", title=x, format=".4g"),
                alt.Tooltip("y_fitted:Q", title="擬合值", format=".4g"),
            ],
        )
    )
    return (scatter + regression_line).properties(height=500).interactive(), len(points)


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


def _target_forest_chart(coefficients: pd.DataFrame) -> alt.LayerChart:
    """標準化係數及 HAC 95% CI；CI 跨 0 者以灰色標示。"""
    plot = coefficients.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["standardized_coefficient", "hac_ci_low", "hac_ci_high"]
    ).copy()
    plot["series"] = plot["predictor"] + " · " + plot["group"].astype(str)
    plot["ci_status"] = np.where(plot["ci_crosses_zero"], "CI 跨 0", "CI 未跨 0")
    y = alt.Y("series:N", title=None, sort=None)
    color = alt.Color(
        "ci_status:N",
        title="HAC 95% CI",
        scale=alt.Scale(domain=["CI 未跨 0", "CI 跨 0"], range=["#2563EB", "#9CA3AF"]),
    )
    intervals = alt.Chart(plot).mark_rule(strokeWidth=3).encode(
        x=alt.X("hac_ci_low:Q", title="標準化係數 β（HAC 95% CI）"),
        x2="hac_ci_high:Q",
        y=y,
        color=color,
        tooltip=[
            alt.Tooltip("group:N", title="機台／群組"),
            alt.Tooltip("predictor:N", title="變數"),
            alt.Tooltip("standardized_coefficient:Q", title="β", format="+.4f"),
            alt.Tooltip("hac_ci_low:Q", title="CI 下限", format="+.4f"),
            alt.Tooltip("hac_ci_high:Q", title="CI 上限", format="+.4f"),
            alt.Tooltip("vif:Q", title="VIF", format=".3f"),
        ],
    )
    points = alt.Chart(plot).mark_point(filled=True, size=90).encode(
        x="standardized_coefficient:Q",
        y=y,
        color=color,
    )
    zero = alt.Chart(pd.DataFrame({"zero": [0.0]})).mark_rule(
        color="#111827", strokeDash=[5, 4]
    ).encode(x="zero:Q")
    return (zero + intervals + points).properties(
        height=max(280, 38 * len(plot))
    )


def main() -> None:
    st.set_page_config(page_title="Chiller Correlation Explorer", layout="wide")
    cfg = load_config(CONFIG_PATH)
    variables = list(cfg["variables"]["primary"])
    path = resolve(cfg, "data_dir") / cfg["input"]["analysis_file"]
    if not path.exists():
        st.error("找不到 analysis_1min.parquet，請先執行 `python -m scripts.prepare_analysis`。")
        st.stop()

    frame = load_analysis(str(path), path.stat().st_mtime_ns)
    all_machines = validate_analysis_frame(frame, variables, cfg)
    first_day, last_day = _date_range(frame)

    st.title("冰水主機 value 相關性探索")
    st.caption("真實 BMS 資料｜不內插｜運轉條件 elec_kw > 0｜相關不等於因果")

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
        x = st.selectbox("X 變數", variables, index=0)
        y_options = [variable for variable in variables if variable != x]
        y = st.selectbox("Y 變數", y_options, index=0)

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
    view = resampled_view(selected, frequency, variables, cfg)
    if len(view) < 3:
        st.warning("降頻後資料不足。")
        st.stop()
    metrics = pair_metrics(view, x, y, cfg)

    overview, target_tab, matrix_tab, lag_tab, verdict_tab, quality_tab = st.tabs(
        ["配對探索", "目標驅動分析", "相關矩陣", "Lag", "完整 Verdict", "資料品質"]
    )

    with overview:
        columns = st.columns(6)
        columns[0].metric("有效配對 n", f"{metrics.n:,}")
        columns[1].metric("Pearson", _format_metric(metrics.pearson_r))
        columns[2].metric("Spearman", _format_metric(metrics.spearman_r))
        columns[3].metric("Partial", _format_metric(metrics.partial_r))
        columns[4].metric("CWRT 分箱", _format_metric(metrics.binned_r))
        columns[5].metric("Mutual Information", f"{metrics.mutual_information:.3f}")
        st.caption(
            "Partial 實際控制："
            + (", ".join(metrics.covariates_used) if metrics.covariates_used else "無")
        )
        if metrics.binned_bins:
            agreement = "一致" if metrics.binned_agrees_partial else "不一致"
            st.caption(
                f"CWRT × machine 分箱共 {metrics.binned_bins} 個有效 strata；"
                f"與 Partial 在設定容差內{agreement}。"
            )
        else:
            st.caption("此配對包含 cwrt 或有效 strata 不足，因此不計算 CWRT 分箱相關。")

        st.divider()
        st.subheader("回歸曲線探索")
        control_left, control_right = st.columns(2)
        method_labels = {"OLS": "ols", "Huber": "huber", "LOWESS": "lowess"}
        configured_methods = [str(m) for m in cfg["regression"]["methods"]]
        available_labels = [
            label for label, value in method_labels.items() if value in configured_methods
        ]
        default_method = str(cfg["regression"]["default_method"])
        default_label = next(
            label for label, value in method_labels.items() if value == default_method
        )
        with control_left:
            regression_label = st.radio(
                "回歸方法",
                available_labels,
                index=available_labels.index(default_label),
                horizontal=True,
                help="OLS 是基準直線；Huber 降低大殘差影響；LOWESS 只描述非線性形狀。",
            )
        with control_right:
            grouping_label = st.radio(
                "模型分組",
                ["分機台", "合併"],
                index=0 if cfg["regression"]["default_grouping"] == "per_machine" else 1,
                horizontal=True,
                help="分機台是預設；合併線可能混入機台與季節差異。",
            )
        regression_method = method_labels[regression_label]
        regression_grouping = "per_machine" if grouping_label == "分機台" else "pooled"
        if regression_grouping == "pooled" and len(selected_machines) > 1:
            st.warning("合併模型沒有控制 machine，可能混入機台、季節與負載範圍差異。")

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
                int(cfg["dashboard"]["scatter_max_points"]),
            )
            st.altair_chart(chart, width="stretch")
            st.caption(
                f"散點最多顯示 {plotted:,} 點；回歸使用完整有效配對。"
                "模型方向是 Y 對 X；反轉 X/Y 會得到不同模型。"
                "這些曲線是樣本內描述，不是預測或因果效果。"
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
                    x: x,
                    y: y,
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
                "formula": "公式／平滑設定",
                "intercept": "截距",
                "slope": "斜率",
                "r_squared": st.column_config.NumberColumn("樣本內 R²", format="%.4f"),
                "mae": st.column_config.NumberColumn("MAE", format="%.4f"),
                "rmse": st.column_config.NumberColumn("RMSE", format="%.4f"),
                "residual_lag1": st.column_config.NumberColumn(
                    "殘差 lag-1", format="%.4f"
                ),
                "status": "狀態",
            },
        )
        if regression_method == "lowess":
            st.info("LOWESS 是非參數平滑，因此沒有單一截距或斜率；R²只描述本批樣本內貼合度。")
        else:
            st.caption("第一階段不顯示傳統 p-value／信賴帶；時間相依下需用 HAC 或 block bootstrap 才能正式推論。")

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

    with matrix_tab:
        method = st.radio("矩陣方法", ["Spearman", "Pearson"], horizontal=True)
        result = corr_matrices(view, variables, frequency)
        matrix = result.spearman if method == "Spearman" else result.pearson
        st.dataframe(
            matrix.style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1).format("{:.3f}"),
            width="stretch",
        )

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


if __name__ == "__main__":
    main()
