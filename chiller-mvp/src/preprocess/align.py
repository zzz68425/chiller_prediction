"""§3 取樣間隔推導與網格對齊 —— 本模組處理「時間戳漂移」這個陷阱。

⚠️ 為什麼不能用 resample:
BMS 寫入時間會漂移數秒(本批資料 212 天內從 :37 漂到 :46,逐分鐘在 59/60/61 秒跳動)。
`resample('1min').first()` 無條件捨去到整分,於是
    19:01:00 / 19:01:59 → 同一個 19:01 桶(丟掉一筆),19:02 桶變空(NaN)
每個假 NaN 會讓 `NaN > threshold` 回傳 False → 被判成停機 → 憑空生出一次啟停事件。
規格記錄的實測後果:某批資料憑空多出約 350 次啟動,看起來像嚴重 hunting,
實際上機組一次都沒停。

正確做法是「對齊到網格 + 最近鄰 + 容差」,且容差必須是**一個完整取樣間隔**。
容差設太小,大部分點會對不上而變成 NaN(規格實測:0.25× 間隔 → 剩 179,025 個 NaN;
1.0× 間隔 → 剩 75 個)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class IntervalInfo:
    key: str
    interval: pd.Timedelta
    mode_s: float
    median_s: float
    ratio: float              # median / mode,健全性指標
    n_diffs: int
    unstable: bool


def infer_interval(ts: pd.DatetimeIndex, cfg: dict) -> tuple[pd.Timedelta, dict]:
    """§3.4 由資料推導取樣間隔:取相鄰時間差的眾數。

    健全性檢查:眾數與中位數相差不可超過 25%,否則代表取樣間隔不穩定
    (例如中途改過 BMS 設定、或混入了不同來源),需人工確認而非硬算下去。
    """
    a = cfg["align"]["interval_sanity"]
    d = pd.Series(ts).diff().dt.total_seconds().dropna()
    if d.empty:
        raise ValueError("時間戳不足,無法推導取樣間隔")
    mode_s = float(d.mode().iloc[0])
    median_s = float(d.median())
    ratio = median_s / mode_s if mode_s else np.inf
    unstable = not (a["min_ratio"] < ratio < a["max_ratio"])
    info = {"mode_s": mode_s, "median_s": median_s, "ratio": ratio,
            "n_diffs": int(d.size), "unstable": unstable}
    if unstable:
        raise ValueError(
            f"取樣間隔不穩定,需人工確認:mode={mode_s}s median={median_s}s "
            f"ratio={ratio:.3f} 不在 ({a['min_ratio']}, {a['max_ratio']}) 內"
        )
    return pd.to_timedelta(mode_s, unit="s"), info


def infer_intervals(series: dict[str, pd.Series], cfg: dict) -> tuple[
    pd.Timedelta, list[IntervalInfo]
]:
    """對每個點位各自推導,再取整體眾數。不同點位推出不同間隔要 WARN(§3.4)。"""
    infos: list[IntervalInfo] = []
    for key, s in series.items():
        itv, d = infer_interval(pd.DatetimeIndex(s.index), cfg)
        infos.append(IntervalInfo(key=key, interval=itv, mode_s=d["mode_s"],
                                  median_s=d["median_s"], ratio=d["ratio"],
                                  n_diffs=d["n_diffs"], unstable=d["unstable"]))
    counts = pd.Series([i.interval for i in infos]).value_counts()
    return counts.index[0], infos


def build_grid(series: dict[str, pd.Series], interval: pd.Timedelta) -> pd.DatetimeIndex:
    """以所有點位的時間範圍聯集建立等間隔網格。"""
    t0 = min(s.index[0] for s in series.values() if len(s))
    t1 = max(s.index[-1] for s in series.values() if len(s))
    return pd.date_range(t0.floor(interval), t1.ceil(interval), freq=interval)


def align_series(s: pd.Series, grid: pd.DatetimeIndex,
                 tolerance: pd.Timedelta) -> pd.Series:
    """最近鄰對齊。容差 = 1× 取樣間隔(見模組 docstring 的理由)。"""
    return s.reindex(grid, method="nearest", tolerance=tolerance)


def align_all(series: dict[str, pd.Series], grid: pd.DatetimeIndex,
              tolerance: pd.Timedelta) -> pd.DataFrame:
    return pd.DataFrame(
        {k: align_series(s, grid, tolerance) for k, s in series.items()},
        index=grid,
    )


# ---------------------------------------------------------------------------


@dataclass
class GapSegment:
    start: pd.Timestamp
    end: pd.Timestamp
    n_steps: int
    columns: str          # 'all' 或逗號分隔的欄位名


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """回傳 mask 為 True 的連續區段 [(start_idx, end_idx_inclusive), ...]。"""
    if not mask.any():
        return []
    idx = np.flatnonzero(mask)
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]]))
    return list(zip(starts.tolist(), ends.tolist()))


def find_gaps(df: pd.DataFrame, min_steps: int = 1) -> list[GapSegment]:
    """找出「所有欄位同時缺值」的連續區段 —— 這才是真實通訊中斷。

    只有單一欄位缺值不算中斷(可能是該點位的個別問題),分開統計才看得出差別。
    """
    all_nan = df.isna().all(axis=1).to_numpy()
    out = []
    for a, b in contiguous_runs(all_nan):
        n = b - a + 1
        if n >= min_steps:
            out.append(GapSegment(df.index[a], df.index[b], n, "all"))
    return out
