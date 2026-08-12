"""時間自相關下的有效樣本數與 stationary block bootstrap。"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from arch.bootstrap import StationaryBootstrap
from scipy.stats import rankdata

from .lag import segment_ids


def lag1_autocorrelations(frame: pd.DataFrame, variables: list[str]) -> dict[str, float]:
    """只在同機台且時間連續的相鄰列估計 lag-1 自相關。"""
    segments = segment_ids(frame)
    result: dict[str, float] = {}
    for variable in variables:
        values = frame[variable].to_numpy(float)
        valid = np.isfinite(values)
        pair = valid[:-1] & valid[1:] & (segments[:-1] == segments[1:])
        pair &= segments[:-1] >= 0
        if pair.sum() < 3:
            result[variable] = np.nan
            continue
        left, right = values[:-1][pair], values[1:][pair]
        result[variable] = (
            float(np.corrcoef(left, right)[0, 1])
            if left.std() > 0 and right.std() > 0
            else np.nan
        )
    return result


def effective_sample_table(
    pair_table: pd.DataFrame,
    frame: pd.DataFrame,
    variables: list[str],
    cfg: dict,
) -> pd.DataFrame:
    autocorrelation = lag1_autocorrelations(frame, variables)
    minimum = int(cfg["resample"]["min_effective_n"])
    rows = []
    for row in pair_table.itertuples(index=False):
        rho_x = autocorrelation[row.var_x]
        rho_y = autocorrelation[row.var_y]
        product = rho_x * rho_y
        if not np.isfinite(product) or product >= 1.0:
            estimate = 3.0
        elif product <= -1.0:
            estimate = float(row.n)
        else:
            estimate = float(row.n) * (1.0 - product) / (1.0 + product)
        estimate = min(float(row.n), max(3.0, estimate))
        rows.append(
            {
                "var_x": row.var_x,
                "var_y": row.var_y,
                "rho1_x": rho_x,
                "rho1_y": rho_y,
                "n_eff": estimate,
                "n_eff_low": bool(estimate < minimum),
            }
        )
    return pd.DataFrame(rows)


def _base_seconds(index: pd.DatetimeIndex) -> float:
    differences = pd.Series(index).diff().dt.total_seconds().dropna()
    differences = differences[differences > 0]
    if differences.empty:
        raise ValueError("時間索引不足，無法設定 bootstrap block size")
    return float(differences.mode().iloc[0])


def bootstrap_correlations(
    frame: pd.DataFrame,
    variables: list[str],
    cfg: dict,
    point_table: pd.DataFrame | None = None,
    reps: int | None = None,
) -> pd.DataFrame:
    """區塊不跨機台或時間缺口，輸出 Pearson／Spearman 信賴區間。"""
    settings = cfg["bootstrap"]
    repetitions = int(settings["reps"] if reps is None else reps)
    if repetitions < 2:
        raise ValueError("bootstrap reps must be at least 2")
    confidence = float(settings["confidence"])
    alpha = (1.0 - confidence) / 2.0
    seed = int(settings["seed"])

    complete = frame[["machine", *variables]].replace([np.inf, -np.inf], np.nan)
    complete = complete.dropna(subset=variables)
    segments = segment_ids(complete)
    arrays = [
        complete.loc[segments == segment, variables].to_numpy(float)
        for segment in np.unique(segments[segments >= 0])
    ]
    arrays = [array for array in arrays if len(array) >= 3]
    if not arrays:
        raise ValueError("沒有足夠的連續資料可做 block bootstrap")

    block_rows = max(
        1,
        int(
            round(
                float(settings["block_hours"]) * 3600.0
                / _base_seconds(complete.index)
            )
        ),
    )
    generators = [
        StationaryBootstrap(min(block_rows, len(array)), array, seed=seed + index).bootstrap(
            repetitions
        )
        for index, array in enumerate(arrays)
    ]

    pairs = list(combinations(range(len(variables)), 2))
    pearson_samples = np.empty((repetitions, len(pairs)), dtype=float)
    spearman_samples = np.empty_like(pearson_samples)
    for repetition in range(repetitions):
        sample = np.vstack([next(generator)[0][0] for generator in generators])
        pearson = np.corrcoef(sample, rowvar=False)
        ranked = rankdata(sample, axis=0, method="average")
        spearman = np.corrcoef(ranked, rowvar=False)
        pearson_samples[repetition] = [pearson[i, j] for i, j in pairs]
        spearman_samples[repetition] = [spearman[i, j] for i, j in pairs]

    lookup: dict[tuple[str, str], pd.Series] = {}
    if point_table is not None:
        lookup = {
            (str(row.var_x), str(row.var_y)): row
            for _, row in point_table.iterrows()
        }

    rows = []
    for pair_index, (i, j) in enumerate(pairs):
        x, y = variables[i], variables[j]
        point = lookup.get((x, y))
        if point is None:
            point = lookup.get((y, x))
        pearson_point = (
            float(point.pearson_r)
            if point is not None
            else float(frame[x].corr(frame[y], method="pearson"))
        )
        spearman_point = (
            float(point.spearman_r)
            if point is not None
            else float(frame[x].corr(frame[y], method="spearman"))
        )
        p_low, p_high = np.nanquantile(pearson_samples[:, pair_index], [alpha, 1 - alpha])
        s_low, s_high = np.nanquantile(spearman_samples[:, pair_index], [alpha, 1 - alpha])
        rows.append(
            {
                "var_x": x,
                "var_y": y,
                "pearson_r": pearson_point,
                "pearson_ci_low": float(p_low),
                "pearson_ci_high": float(p_high),
                "spearman_r": spearman_point,
                "spearman_ci_low": float(s_low),
                "spearman_ci_high": float(s_high),
                "ci_crosses_zero": bool(s_low <= 0 <= s_high),
                "bootstrap_reps": repetitions,
                "block_rows": block_rows,
                "bootstrap_rows": int(sum(map(len, arrays))),
            }
        )
    return pd.DataFrame(rows)
