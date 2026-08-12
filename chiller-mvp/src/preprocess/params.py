"""§4 參數自動推導 —— 門檻由資料推導,config 只提供覆寫與上下界。

寫死門檻是前一版規格最大的問題:不同機台的運轉功率下限本來就不同
(規格實測:A 機 10.55 kW、B 機 21.45 kW),換一批資料或換一台機就全錯。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .common import duration_seconds


@dataclass
class RunThreshold:
    machine: str
    threshold: float
    method: str                    # 'max_gap' | 'override'
    gap_low: float = np.nan        # 最大間隙的下緣
    gap_high: float = np.nan       # 最大間隙的上緣
    gap_width: float = np.nan
    value_max: float = np.nan
    gap_fraction: float = np.nan   # gap_width / value_max,間隙可信度
    n_unique: int = 0


def infer_run_threshold(v: pd.Series, cfg: dict, machine: str) -> RunThreshold:
    """§4.1 由功率分布的「最大間隙」推導運轉判定門檻。

    停機時所有欄位同時為 0、運轉時有明確下限,所以分布是雙峰的,
    兩峰之間會留下一段沒有任何觀測值的間隙,取其中點即為門檻。
    間隙寬度必須佔最大值一定比例才可信,否則代表分布不是雙峰(例如機組全程運轉),
    此時應由人工指定而非硬取一個中點。
    """
    p = cfg["params"]["run_threshold"]
    ov = (p.get("overrides") or {}).get(machine)
    if ov is not None:
        return RunThreshold(machine=machine, threshold=float(ov), method="override")

    u = np.unique(v.dropna().to_numpy())
    u = u[np.isfinite(u)]
    if u.size < 2:
        raise ValueError(f"{machine}: 有效值不足,無法推導運轉門檻")
    gaps = np.diff(u)
    i = int(np.argmax(gaps))
    vmax = float(np.nanmax(u))
    frac = float(gaps[i] / vmax) if vmax else 0.0
    if frac < float(p["min_gap_fraction"]):
        raise ValueError(
            f"{machine}: 功率分布非雙峰(最大間隙 {gaps[i]:.3g} 僅佔最大值 "
            f"{vmax:.3g} 的 {frac:.1%},門檻 {p['min_gap_fraction']:.0%}),需人工指定門檻"
        )
    return RunThreshold(
        machine=machine, threshold=float((u[i] + u[i + 1]) / 2), method="max_gap",
        gap_low=float(u[i]), gap_high=float(u[i + 1]), gap_width=float(gaps[i]),
        value_max=vmax, gap_fraction=frac, n_unique=int(u.size),
    )


@dataclass
class SteadyParams:
    window_steps: int
    quantile: float
    roles: list[str]
    # 同時輸出對應的絕對門檻供人工檢視(§4.2):若某批資料的絕對門檻異常寬鬆,
    # 代表該期間工況特別不穩,值得 WARN。
    absolute_thresholds: dict[str, float] = field(default_factory=dict)
    absolute_thresholds_whole_record: dict[str, float] = field(default_factory=dict)


@dataclass
class DerivedParams:
    interval_s: float
    tolerance_s: float
    grid_start: str
    grid_end: str
    n_grid: int
    interp_limit_steps: int
    run_thresholds: dict[str, RunThreshold]
    steady: SteadyParams
    transient_steps: int

    def to_json_dict(self) -> dict:
        return {
            "interval_s": self.interval_s,
            "tolerance_s": self.tolerance_s,
            "grid": {"start": self.grid_start, "end": self.grid_end, "n": self.n_grid},
            "interp_limit_steps": self.interp_limit_steps,
            "transient_steps": self.transient_steps,
            "run_thresholds": {
                m: {"threshold": r.threshold, "method": r.method,
                    "gap": [r.gap_low, r.gap_high], "gap_fraction": r.gap_fraction,
                    "n_unique": r.n_unique}
                for m, r in self.run_thresholds.items()
            },
            "steady": {
                "window_steps": self.steady.window_steps,
                "quantile": self.steady.quantile,
                "roles": self.steady.roles,
                "absolute_thresholds_running_only": self.steady.absolute_thresholds,
                "absolute_thresholds_whole_record":
                    self.steady.absolute_thresholds_whole_record,
            },
        }


def steps_for(window: str, interval: pd.Timedelta) -> int:
    """把時間長度換算成網格步數。取樣間隔改變時,所有視窗自動跟著調整。"""
    return max(int(duration_seconds(window) / interval.total_seconds()), 1)


def infer_steady_thresholds(
    df: pd.DataFrame,
    machines: list[str],
    run_mask: dict[str, pd.Series],
    window_steps: int,
    quantile: float,
    roles: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    """§4.2 穩態門檻:滾動標準差自身的百分位。回傳 (運轉中門檻, 全期間門檻)。

    ⚠️ 百分位必須只在「運轉中」的樣本上取。停機時訊號是常數,滾動標準差恆為 0;
    若機台運轉率偏低(本批資料某台僅 17%),0 會佔掉分布的大半,任何百分位都會落在 0,
    門檻變成「標準差必須恰好為 0」→ 穩態判定完全失效。
    兩個版本都輸出,差距本身就是這件事的證據。
    """
    thr_run: dict[str, float] = {}
    thr_all: dict[str, float] = {}
    for m in machines:
        for r in roles:
            col = f"{m}.{r}"
            if col not in df.columns:
                continue
            sd = df[col].rolling(window_steps).std()
            thr_all[col] = float(sd.quantile(quantile))
            sd_run = sd[run_mask[m]]
            thr_run[col] = float(sd_run.quantile(quantile)) if sd_run.notna().any() else float("nan")
    return thr_run, thr_all
