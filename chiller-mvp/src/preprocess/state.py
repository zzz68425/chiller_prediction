"""§6 步驟 5–7:運轉 / 暫態 / 穩態標記。

只做「判定」,不動任何值。這是資料處理原則 A(分層不可逆性遞增)的一部分:
狀態判定屬於旗標層,拿掉它不會影響值層。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mark_running(elec_kw: pd.Series, threshold: float) -> pd.Series:
    """運轉判定。缺值時回傳 False,但缺值本身另有 is_gap 旗標。

    ⚠️ `NaN > threshold` 回傳 False,所以缺值會被判成停機。這正是規格 §3.2 記錄的
    「每個假 NaN 製造一次假啟停」的機制。我們在對齊階段已把假 NaN 消掉,
    剩下的 NaN 是真實中斷 —— 那段期間確實不知道機組狀態,以 is_gap 標記,
    而不是假裝它停機。
    """
    return elec_kw.notna() & (elec_kw > threshold)


def count_transitions(running: pd.Series, valid: pd.Series) -> int:
    """啟停次數。只在前後兩點都有有效訊號時才算一次切換,避免中斷邊界灌水。"""
    prev_valid = valid.shift(fill_value=False)
    return int((valid & prev_valid & running.ne(running.shift())).sum())


def mark_transient(running: pd.Series, valid: pd.Series, steps_each_side: int) -> pd.Series:
    """啟停切換前後各 steps_each_side 步標記為暫態。"""
    prev_valid = valid.shift(fill_value=False)
    changes = valid & prev_valid & running.ne(running.shift())
    window = steps_each_side * 2 + 1
    return (
        changes.astype("int8")
        .rolling(window=window, center=True, min_periods=1)
        .max()
        .astype(bool)
    )


def mark_steady(
    values: pd.DataFrame,
    machine: str,
    running: pd.Series,
    transient: pd.Series,
    roles: list[str],
    window_steps: int,
    thresholds: dict[str, float],
) -> pd.Series:
    """§4.2 穩態:各觀測角色的滾動標準差同時低於門檻,且運轉中、非暫態。

    門檻來自 derived_params.json 的 running-only 百分位(見階段 2 的說明:
    以全期間取百分位會讓低運轉率機台的門檻塌成 0)。
    """
    stable = pd.Series(True, index=values.index)
    for role in roles:
        col = f"{machine}.{role}"
        if col not in values.columns or col not in thresholds:
            continue
        thr = float(thresholds[col])
        if not np.isfinite(thr):
            continue
        sd = values[col].rolling(window_steps, min_periods=window_steps).std()
        stable &= sd.le(thr)
    return running & ~transient & stable.fillna(False)
