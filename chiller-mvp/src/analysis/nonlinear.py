"""Mutual Information：補捉 Pearson／Spearman 可能漏掉的非線性依賴。"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from .prepare import MACHINE_COL


def _standardize(values: np.ndarray) -> np.ndarray:
    std = values.std(axis=0)
    std[std == 0] = 1.0
    return (values - values.mean(axis=0)) / std


def pair_mutual_information(
    frame: pd.DataFrame,
    x: str,
    y: str,
    cfg: dict,
) -> tuple[float, float, float, int]:
    """雙向估計後取平均，回傳 ``mi_xy, mi_yx, mi_mean, n``。"""
    data = frame[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(data)
    neighbors = int(cfg["nonlinear"]["n_neighbors"])
    if n <= neighbors + 1 or data[x].nunique() < 2 or data[y].nunique() < 2:
        return np.nan, np.nan, np.nan, n
    values = _standardize(data[[x, y]].to_numpy(float))
    seed = int(cfg["nonlinear"]["random_state"])
    mi_xy = float(
        mutual_info_regression(
            values[:, [0]], values[:, 1], n_neighbors=neighbors, random_state=seed
        )[0]
    )
    mi_yx = float(
        mutual_info_regression(
            values[:, [1]], values[:, 0], n_neighbors=neighbors, random_state=seed
        )[0]
    )
    return mi_xy, mi_yx, (mi_xy + mi_yx) / 2.0, n


def mutual_information_table(
    frame: pd.DataFrame,
    variables: list[str],
    cfg: dict,
    center_by_machine: bool = True,
) -> pd.DataFrame:
    """輸出 45 個配對的 MI；預設先移除各機台平均差。"""
    data = frame[[MACHINE_COL, *variables]].copy()
    if center_by_machine:
        data[variables] = data[variables] - data.groupby(MACHINE_COL)[variables].transform(
            "mean"
        )
    rows = []
    for x, y in combinations(variables, 2):
        mi_xy, mi_yx, mean, n = pair_mutual_information(data, x, y, cfg)
        rows.append(
            {
                "var_x": x,
                "var_y": y,
                "n": n,
                "mi_xy": mi_xy,
                "mi_yx": mi_yx,
                "mi_mean": mean,
                "machine_centered": center_by_machine,
            }
        )
    out = pd.DataFrame(rows)
    out["mi_rank_pct"] = out["mi_mean"].rank(method="average", pct=True)
    return out.sort_values("mi_mean", ascending=False).reset_index(drop=True)
