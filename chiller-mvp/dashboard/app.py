"""冰水主機 value 相關性互動式 Dashboard。"""

from __future__ import annotations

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

from src.analysis.basic import corr_matrices
from src.analysis.explore import (
    deterministic_sample,
    filter_period_and_machines,
    pair_lag_curve,
    pair_metrics,
    resampled_view,
)
from src.analysis.prepare import MACHINE_COL, validate_analysis_frame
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


def _format_metric(value: float) -> str:
    return "—" if not np.isfinite(value) else f"{value:+.3f}"


def _date_range(frame: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    return frame.index.min().normalize(), frame.index.max().normalize()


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

    overview, matrix_tab, lag_tab, verdict_tab, quality_tab = st.tabs(
        ["配對探索", "相關矩陣", "Lag", "完整 Verdict", "資料品質"]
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
        plot_data = view[[MACHINE_COL, x, y]].dropna()
        plot_data = deterministic_sample(
            plot_data, int(cfg["dashboard"]["scatter_max_points"])
        )
        st.scatter_chart(
            plot_data,
            x=x,
            y=y,
            color=MACHINE_COL,
            width="stretch",
            height=500,
        )
        st.caption(f"圖上顯示 {len(plot_data):,} 點；上方統計使用完整 {metrics.n:,} 組配對。")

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
