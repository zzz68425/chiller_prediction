"""Dashboard 使用的薄服務層；所有統計仍委派給分析核心模組。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .basic import corr_matrices
from .lag import scan_lags
from .nonlinear import pair_mutual_information
from .partial import binned_corr, build_covariate_frame, partial_corr
from .prepare import MACHINE_COL, downsample


@dataclass(frozen=True)
class PairMetrics:
    n: int
    pearson_r: float
    spearman_r: float
    partial_r: float
    partial_n: int
    covariates_used: list[str]
    binned_r: float
    binned_bins: int
    binned_agrees_partial: bool | None
    mutual_information: float


def filter_period_and_machines(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    machines: list[str],
) -> pd.DataFrame:
    mask = (
        (frame.index >= start)
        & (frame.index < end_exclusive)
        & frame[MACHINE_COL].isin(machines)
    )
    return frame.loc[mask].copy()


def resampled_view(
    frame: pd.DataFrame,
    frequency: str,
    variables: list[str],
    cfg: dict,
) -> pd.DataFrame:
    machines = sorted(frame[MACHINE_COL].astype(str).unique().tolist())
    if not machines:
        return pd.DataFrame(columns=[MACHINE_COL, *variables])
    return downsample(frame, frequency, variables, machines, cfg).data


def pair_metrics(
    view: pd.DataFrame,
    x: str,
    y: str,
    cfg: dict,
) -> PairMetrics:
    correlation = corr_matrices(view, [x, y], "interactive")
    n = int(correlation.n_pairwise.loc[x, y])
    pearson = float(correlation.pearson.loc[x, y])
    spearman = float(correlation.spearman.loc[x, y])

    covariate_frame, covariates = build_covariate_frame(
        view, list(cfg["correlation"]["covariates"])
    )
    partial, partial_n, used = partial_corr(covariate_frame, x, y, covariates)

    binned = None
    if "cwrt" not in (x, y) and "cwrt" in view.columns:
        settings = cfg["stratify"]
        low, high = map(float, settings["cwrt_bin_range"])
        width = float(settings["cwrt_bin_width"])
        edges = np.arange(low, high + width, width)
        binned = binned_corr(
            view,
            x,
            y,
            "cwrt",
            edges,
            min_per_bin=int(settings["min_rows"]),
        )
    binned_r = float("nan") if binned is None else binned.r_pooled
    binned_bins = 0 if binned is None else binned.n_bins_used
    tolerance = float(cfg["correlation"]["binned_agreement_tolerance"])
    binned_agrees_partial = (
        None
        if not (np.isfinite(partial) and np.isfinite(binned_r))
        else bool(abs(partial - binned_r) <= tolerance)
    )

    mi_frame = view[[MACHINE_COL, x, y]].copy()
    if mi_frame[MACHINE_COL].nunique() > 1:
        mi_frame[[x, y]] = mi_frame[[x, y]] - mi_frame.groupby(MACHINE_COL)[
            [x, y]
        ].transform("mean")
    _, _, mutual_information, _ = pair_mutual_information(mi_frame, x, y, cfg)
    return PairMetrics(
        n=n,
        pearson_r=pearson,
        spearman_r=spearman,
        partial_r=partial,
        partial_n=partial_n,
        covariates_used=used,
        binned_r=binned_r,
        binned_bins=binned_bins,
        binned_agrees_partial=binned_agrees_partial,
        mutual_information=mutual_information,
    )


def pair_lag_curve(
    one_minute: pd.DataFrame,
    x: str,
    y: str,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.Series]:
    centered = one_minute[MACHINE_COL].nunique() > 1
    scan = scan_lags(
        one_minute,
        [x, y],
        int(cfg["correlation"]["lag_max_minutes"]),
        center_by_machine=centered,
    )
    optimal = scan.optimal.iloc[0]
    forward = scan.curves[
        (scan.curves["var_x"] == x) & (scan.curves["var_y"] == y)
    ].copy()
    reverse = scan.curves[
        (scan.curves["var_x"] == y) & (scan.curves["var_y"] == x)
    ].copy()
    forward["signed_lag_min"] = forward["lag_min"]
    reverse["signed_lag_min"] = -reverse["lag_min"]
    curve = pd.concat([reverse, forward], ignore_index=True).sort_values("signed_lag_min")
    return curve, optimal


def deterministic_sample(frame: pd.DataFrame, maximum: int) -> pd.DataFrame:
    """畫圖用等距抽樣；統計值仍使用完整資料。"""
    if len(frame) <= maximum:
        return frame
    positions = np.linspace(0, len(frame) - 1, maximum, dtype=int)
    return frame.iloc[positions]
