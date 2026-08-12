"""VIF 與條件數診斷；只揭露共線性，不自動刪除欄位。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CollinearityResult:
    table: pd.DataFrame
    condition_number: float
    rank: int
    n_rows: int


def _standardized_complete(frame: pd.DataFrame, variables: list[str]) -> np.ndarray:
    data = frame[variables].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
    if len(data) < 3:
        return data
    std = data.std(axis=0, ddof=0)
    return (data - data.mean(axis=0)) / np.where(std > 0, std, np.nan)


def collinearity_diagnostics(
    frame: pd.DataFrame,
    variables: list[str],
    cfg: dict,
) -> CollinearityResult:
    """逐欄回歸計算 VIF，並回報標準化設計矩陣條件數。"""
    matrix = _standardized_complete(frame, variables)
    if matrix.shape[0] < len(variables) + 1:
        raise ValueError("有效列不足，無法計算 VIF")

    display = float(cfg["collinearity"]["display_vif"])
    rows = []
    for index, variable in enumerate(variables):
        target = matrix[:, index]
        others = np.delete(matrix, index, axis=1)
        valid = np.isfinite(target) & np.isfinite(others).all(axis=1)
        y, x = target[valid], others[valid]
        if y.std() == 0:
            vif = np.inf
            r_squared = 1.0
        else:
            design = np.column_stack([np.ones(len(x)), x])
            coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
            residual = y - design @ coefficients
            total = float(np.sum((y - y.mean()) ** 2))
            r_squared = 1.0 - float(np.sum(residual**2)) / total
            vif = np.inf if 1.0 - r_squared <= 1e-12 else 1.0 / (1.0 - r_squared)
        rows.append(
            {
                "variable": variable,
                "vif": vif,
                "r_squared_from_others": r_squared,
                "display_high": bool(not np.isfinite(vif) or vif >= display),
            }
        )

    finite_rows = np.isfinite(matrix).all(axis=1)
    clean = matrix[finite_rows]
    condition = float(np.linalg.cond(clean))
    rank = int(np.linalg.matrix_rank(clean))
    table = pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)
    return CollinearityResult(table, condition, rank, len(clean))
