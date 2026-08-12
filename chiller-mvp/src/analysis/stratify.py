"""分機台、月份×機台與冷卻水溫區間×機台的相關性。"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .prepare import MACHINE_COL


def _sign(value: float, epsilon: float) -> int:
    if not np.isfinite(value) or abs(value) < epsilon:
        return 0
    return 1 if value > 0 else -1


def _group_pair_rows(
    group: pd.DataFrame,
    variables: list[str],
    stratum_type: str,
    stratum: str,
    machine: str,
    epsilon: float,
    **metadata: str | None,
) -> list[dict]:
    pearson = group[variables].corr(method="pearson")
    spearman = group[variables].corr(method="spearman")
    valid = group[variables].notna().astype(int)
    counts = pd.DataFrame(
        valid.T.to_numpy() @ valid.to_numpy(), index=variables, columns=variables
    )
    rows = []
    for x, y in combinations(variables, 2):
        p = float(pearson.loc[x, y])
        s = float(spearman.loc[x, y])
        rows.append(
            {
                "stratum_type": stratum_type,
                "stratum": stratum,
                "machine": machine,
                "month": metadata.get("month"),
                "cwrt_bin": metadata.get("cwrt_bin"),
                "var_x": x,
                "var_y": y,
                "n": int(counts.loc[x, y]),
                "pearson_r": p,
                "spearman_r": s,
                "sign": _sign(s, epsilon),
            }
        )
    return rows


def stratified_correlations(
    frame: pd.DataFrame,
    variables: list[str],
    cfg: dict,
) -> pd.DataFrame:
    settings = cfg["stratify"]
    minimum = int(settings["min_rows"])
    epsilon = float(cfg["verdict"]["sign_eps"])
    rows: list[dict] = []

    if settings.get("by_machine", True):
        for machine, group in frame.groupby(MACHINE_COL, observed=True):
            if len(group) >= minimum:
                rows.extend(
                    _group_pair_rows(
                        group, variables, "machine", str(machine), str(machine), epsilon
                    )
                )

    if settings.get("by_machine_month", True):
        work = frame.assign(_month=frame.index.to_period("M").astype(str))
        for (machine, month), group in work.groupby(
            [MACHINE_COL, "_month"], observed=True
        ):
            if len(group) >= minimum:
                rows.extend(
                    _group_pair_rows(
                        group,
                        variables,
                        "machine_month",
                        f"{machine}|{month}",
                        str(machine),
                        epsilon,
                        month=str(month),
                    )
                )

    if settings.get("by_machine_cwrt", True):
        low, high = map(float, settings["cwrt_bin_range"])
        width = float(settings["cwrt_bin_width"])
        edges = np.arange(low, high + width, width)
        work = frame.assign(_cwrt_bin=pd.cut(frame["cwrt"], edges, include_lowest=True))
        for (machine, interval), group in work.groupby(
            [MACHINE_COL, "_cwrt_bin"], observed=True
        ):
            if len(group) >= minimum:
                label = str(interval)
                rows.extend(
                    _group_pair_rows(
                        group,
                        variables,
                        "machine_cwrt",
                        f"{machine}|{label}",
                        str(machine),
                        epsilon,
                        cwrt_bin=label,
                    )
                )
    return pd.DataFrame(rows)


def stratification_summary(table: pd.DataFrame) -> pd.DataFrame:
    """彙整每個配對在機台層及全部 strata 的符號穩定性。"""
    rows = []
    for (x, y), group in table.groupby(["var_x", "var_y"], observed=True):
        machine = group[group["stratum_type"] == "machine"]

        def stable(data: pd.DataFrame) -> bool:
            signs = set(data.loc[data["sign"] != 0, "sign"].astype(int))
            return bool(signs) and len(signs) == 1

        finite = group["spearman_r"].replace([np.inf, -np.inf], np.nan).dropna()
        machine_signs = set(machine.loc[machine["sign"] != 0, "sign"].astype(int))
        all_signs = set(group.loc[group["sign"] != 0, "sign"].astype(int))
        rows.append(
            {
                "var_x": x,
                "var_y": y,
                "machine_strata": len(machine),
                "machine_sign_stable": stable(machine),
                "machine_nonzero_signs": len(machine_signs),
                "all_strata": len(group),
                "strata_sign_stable": stable(group),
                "strata_nonzero_signs": len(all_signs),
                "strata_spearman_min": float(finite.min()) if len(finite) else np.nan,
                "strata_spearman_max": float(finite.max()) if len(finite) else np.nan,
                "strata_spearman_range": float(finite.max() - finite.min())
                if len(finite)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)
