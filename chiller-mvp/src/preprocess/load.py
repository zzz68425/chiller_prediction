"""SPEC.md §3.1：載入 CSV、排序、去重並記錄各點位筆數。

此模組只做「忠實載入」:不補值、不對齊、不清洗。任何被丟棄的列都要進統計,
否則後面看到的筆數差異會找不到來源。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .discover import Inventory, PointRef


@dataclass
class LoadStats:
    key: str
    role: str
    machine: str | None
    tag: str
    n_files: int
    n_rows_raw: int = 0
    n_bad_datetime: int = 0
    n_bad_value: int = 0
    n_duplicate_ts: int = 0
    n_rows_final: int = 0
    t_start: pd.Timestamp | None = None
    t_end: pd.Timestamp | None = None
    n_unique_values: int = 0
    value_min: float = np.nan
    value_max: float = np.nan
    tag_mismatch: list[str] = field(default_factory=list)


def load_point(point: PointRef, cfg: dict) -> tuple[pd.Series, LoadStats]:
    """載入單一點位的所有 part 檔,回傳 (以時間為索引的 Series, 統計)。"""
    c = cfg["csv"] # 讀取 config 中的 csv 設定
    dt_col, val_col, tag_col = c["datetime_column"], c["value_column"], c["tag_column"]

    st = LoadStats(
        key=point.key, role=point.role, machine=point.machine,
        tag=point.tag, n_files=len(point.files),
    )

    frames = []
    for f in point.files:
        df = pd.read_csv(
            f,
            usecols=[dt_col, val_col, tag_col],
            encoding=c["encoding"],
        )
        st.n_rows_raw += len(df)
        # TagName 與目錄名不一致 → 資料來源可能被混放,必須提出
        tags = df[tag_col].dropna().unique()
        for t in tags:
            if t != point.tag and t not in st.tag_mismatch:
                st.tag_mismatch.append(str(t))
        frames.append(df[[dt_col, val_col]])

    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=[dt_col, val_col]
    )

    ts = pd.to_datetime(raw[dt_col], format=c["datetime_format"], errors="coerce")
    val = pd.to_numeric(raw[val_col], errors="coerce")
    st.n_bad_datetime = int(ts.isna().sum())
    st.n_bad_value = int(val.isna().sum() - raw[val_col].isna().sum())

    s = pd.Series(val.to_numpy(), index=pd.DatetimeIndex(ts), name=point.role)
    s = s[~s.index.isna()]

    # 排序後去重。BMS 匯出常有跨 part 檔的重疊,重複時依 config 保留最新/最舊一筆。
    s = s.sort_index(kind="stable")
    dup = s.index.duplicated(keep=cfg["csv"]["duplicate_policy"])
    st.n_duplicate_ts = int(dup.sum())
    s = s[~dup]

    st.n_rows_final = len(s)
    if len(s):
        st.t_start, st.t_end = s.index[0], s.index[-1]
        finite = s.to_numpy()
        finite = finite[np.isfinite(finite)]
        st.n_unique_values = int(np.unique(finite).size) if finite.size else 0
        if finite.size:
            st.value_min, st.value_max = float(finite.min()), float(finite.max())
    return s, st


def load_all(inv: Inventory, cfg: dict, verbose: bool = True) -> tuple[
    dict[str, pd.Series], list[LoadStats]
]:
    series: dict[str, pd.Series] = {}
    stats: list[LoadStats] = []
    for p in inv.points:
        s, st = load_point(p, cfg)
        series[p.key] = s
        stats.append(st)
        if verbose:
            print(f"    loaded {p.key:<16} {st.n_rows_final:>9,} rows  "
                  f"[{st.t_start} .. {st.t_end}]")
    return series, stats
