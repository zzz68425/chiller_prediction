"""物理方向與特徵—目標正反向性分析。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _finite_pair(left: pd.Series, right: pd.Series) -> pd.DataFrame:
    pair = pd.concat([left.rename("feature"), right.rename("target")], axis=1)
    pair = pair.replace([np.inf, -np.inf], np.nan)
    return pair.dropna()


def analyze_correlations(
    data: pd.DataFrame,
    flags: pd.DataFrame,
    machines: list[str],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """在 train_ready 資料上計算 Pearson / Spearman 與正負方向。"""
    ccfg = cfg["clean"]
    neutral = float(ccfg["neutral_abs_correlation"])
    output: dict[str, Any] = {
        "method_for_direction": "spearman",
        "neutral_abs_threshold": neutral,
        "scope": "train_ready rows only",
        "leakage_note": (
            "cop 與 thermal_kw/elec_kw 具有代數關係；選定 target 後，"
            "必須排除會直接或間接使用 target 計算的欄位。"
        ),
        "machines": {},
    }

    for machine in machines:
        ready = flags[f"{machine}.train_ready"]
        candidates = ["oa_t"] + [
            column for column in data.columns if column.startswith(f"{machine}.")
        ]
        machine_output: dict[str, Any] = {}
        for target_role in ccfg["correlation_targets"]:
            target = f"{machine}.{target_role}"
            if target not in data:
                continue
            rows = []
            for feature in candidates:
                if feature == target:
                    continue
                pair = _finite_pair(data.loc[ready, feature], data.loc[ready, target])
                if len(pair) < 3 or pair["feature"].nunique() < 2 or pair["target"].nunique() < 2:
                    pearson = spearman = None
                    direction = "insufficient"
                else:
                    pearson_value = pair["feature"].corr(pair["target"], method="pearson")
                    spearman_value = pair["feature"].corr(pair["target"], method="spearman")
                    pearson = None if pd.isna(pearson_value) else float(pearson_value)
                    spearman = None if pd.isna(spearman_value) else float(spearman_value)
                    if spearman is None or abs(spearman) < neutral:
                        direction = "neutral"
                    else:
                        direction = "positive" if spearman > 0 else "negative"
                rows.append({
                    "feature": feature,
                    "n": int(len(pair)),
                    "pearson": pearson,
                    "spearman": spearman,
                    "direction": direction,
                })
            rows.sort(
                key=lambda item: abs(item["spearman"]) if item["spearman"] is not None else -1,
                reverse=True,
            )
            machine_output[target_role] = rows
        output["machines"][machine] = machine_output
    return output
