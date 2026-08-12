"""SPEC.md §6.2 落後相關掃描。

shift 不可跨越機台切換或缺少的時間戳；本模組先切成「同機台且時間連續」的區段，
只在區段內形成配對。
本模組先把序列切成「同一台機、連續無中斷」的區段,只在區段內部配對,
再把所有區段的配對**併成一個母體**計算相關(等同於以樣本數加權,但不需要
Fisher z 轉換,也不會被短區段的極端 r 拉走)。

效率:遮罩只與 lag 有關、與變數配對無關,所以每個 lag 只做一次遮罩,
再用標準化後的矩陣乘法一次得到 10×10 的交叉相關,同時涵蓋兩個方向。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .prepare import MACHINE_COL


@dataclass(frozen=True)
class LagScan:
    curves: pd.DataFrame       # 長表:var_x, var_y, lag_min, r, n
    optimal: pd.DataFrame      # 每個配對的最佳落後
    lag0: pd.DataFrame         # lag=0 的相關矩陣,供不變量比對
    n_segments: int
    segment_lengths: pd.Series


def segment_ids(plant: pd.DataFrame) -> np.ndarray:
    """把序列切成「同一台機、時間戳連續」的區段。無機台列標為 -1。"""
    if not isinstance(plant.index, pd.DatetimeIndex):
        raise TypeError("lag scan requires a DatetimeIndex")
    m = plant[MACHINE_COL]
    valid = m.notna().to_numpy()
    key = m.fillna("__OFF__")
    differences = pd.Series(plant.index, index=plant.index).diff()
    positive = differences[differences > pd.Timedelta(0)]
    base = positive.mode().iloc[0] if not positive.empty else pd.NaT
    discontinuity = differences.ne(base)
    discontinuity.iloc[0] = True
    new_segment = key.ne(key.shift()) | discontinuity | ~m.notna()
    seg = new_segment.cumsum().to_numpy()
    return np.where(valid, seg, -1)


def _cross_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """回傳 C[i, j] = corr(a[:, i], b[:, j])。標準化後做矩陣乘法。"""
    az = (a - a.mean(0)) / np.where(a.std(0) > 0, a.std(0), np.nan)
    bz = (b - b.mean(0)) / np.where(b.std(0) > 0, b.std(0), np.nan)
    return az.T @ bz / a.shape[0]


def scan_lags(plant: pd.DataFrame, variables: list[str], max_lag_min: int,
              base_minutes: int = 1, center_by_machine: bool = True) -> LagScan:
    """center_by_machine:計算前先把每個變數在「各機台內」去平均。

    不去平均等於沒有控制 machine。若不同機台的運轉期不重疊，直接合併時，
    機台之間的平均差會被算成共變 —— 那是季節效應不是物理關係。
    去平均後的合併等價於以 machine dummy 為共變量的偏相關,
    但仍保有「同一台機內部」的時間結構,落後掃描才有意義。
    """
    seg = segment_ids(plant)
    # 落後相關需要「t 與 t+lag 都有值」。缺值只有 2 格(BTU/PCD 比 CH 晚一個週期),
    # 在此用 listwise 丟棄以便一次算出整個交叉相關矩陣;影響僅 2 列。
    v = plant[variables]
    ok_row = v.notna().all(axis=1).to_numpy() & (seg >= 0)
    V = v.to_numpy(dtype=float).copy()
    if center_by_machine:
        mach = plant[MACHINE_COL]
        # 用 pandas 的比較再 fillna:machine 欄含 pd.NA(停機列),
        # 直接以 numpy 做 `mach == m` 會得到 NA,再進 `&` 就會 raise。
        for m in mach.dropna().unique():
            sel = mach.eq(m).fillna(False).to_numpy() & ok_row
            V[sel] -= V[sel].mean(axis=0)
    n_all = len(V)

    rows = []
    lag0 = None
    for lag in range(0, max_lag_min + 1, base_minutes):
        if lag == 0:
            pair_ok = ok_row
            a, b = V, V
        else:
            pair_ok = ok_row[:-lag] & ok_row[lag:] & (seg[:-lag] == seg[lag:])
            a, b = V[:n_all - lag], V[lag:]
        m = int(pair_ok.sum())
        if m < 3:
            continue
        C = _cross_corr(a[pair_ok], b[pair_ok])
        if lag == 0:
            lag0 = pd.DataFrame(C, index=variables, columns=variables)
        for i, x in enumerate(variables):
            for j, y in enumerate(variables):
                if i == j:
                    continue
                rows.append({"var_x": x, "var_y": y, "lag_min": lag,
                             "r": float(C[i, j]), "n": m})
    curves = pd.DataFrame(rows)

    # 每個「無序配對」取兩個方向中 |r| 最大者。lag 的符號代表誰領先:
    #   +L  var_x 領先 var_y L 分鐘      -L  var_y 領先 var_x
    best = []
    for x, y in combinations(variables, 2):
        fwd = curves[(curves.var_x == x) & (curves.var_y == y)]
        rev = curves[(curves.var_x == y) & (curves.var_y == x)]
        cand = pd.concat([
            fwd.assign(signed_lag=fwd.lag_min),
            rev.assign(signed_lag=-rev.lag_min),
        ])
        r0 = float(fwd.loc[fwd.lag_min == 0, "r"].iloc[0])
        top = cand.loc[cand.r.abs().idxmax()]
        # 反方向在同一個 |lag| 的值。兩者接近就代表方向不可辨識 ——
        # 落後曲線近乎對稱時,「誰領先」是資料支持不了的宣稱。
        L = abs(int(top.signed_lag))
        other = rev if top.signed_lag > 0 else fwd
        r_rev = float(other.loc[other.lag_min == L, "r"].iloc[0]) if L else r0
        best.append({
            "var_x": x, "var_y": y,
            "r_lag0": r0,
            "best_lag_min": int(top.signed_lag),
            "lagged_r": float(top.r),
            "gain": abs(float(top.r)) - abs(r0),
            "gain_ratio": abs(float(top.r)) / abs(r0) if abs(r0) > 1e-12 else np.inf,
            "n": int(top.n),
            "leader": x if top.signed_lag > 0 else (y if top.signed_lag < 0 else "-"),
            "r_reverse": r_rev,
            "direction_margin": abs(abs(float(top.r)) - abs(r_rev)),
        })
    optimal = pd.DataFrame(best).sort_values("gain", ascending=False)

    lengths = pd.Series(seg[seg >= 0]).value_counts().sort_values(ascending=False)
    return LagScan(curves=curves, optimal=optimal, lag0=lag0,
                   n_segments=int(lengths.size), segment_lengths=lengths)


def check_lag0_matches(scan: LagScan, contemporaneous: pd.DataFrame,
                       variables: list[str], rep, tol: float = 1e-3) -> float:
    """不變量：落後相關在 lag=0 處等於同時刻相關。

    兩者的缺值處理不同(此處 listwise、basic 用 pairwise),所以比對允許微小差異,
    但實際偏差應該遠小於容差 —— 缺值只有 2 格。
    """
    a = scan.lag0.loc[variables, variables].to_numpy()
    b = contemporaneous.loc[variables, variables].to_numpy()
    dev = np.nanmax(np.abs(a - b))
    if dev > tol:
        rep.fail(f"lag=0 的相關與同時刻相關不符,最大偏差 {dev:.2e} > {tol}")
    return float(dev)


def scan_populations(plant: pd.DataFrame, variables: list[str], max_lag_min: int,
                     machines: list[str]) -> dict[str, LagScan]:
    """三個母體各掃一次:合併去平均、合併未去平均(供不變量比對)、各機台單獨。"""
    out = {
        "pooled_centered": scan_lags(plant, variables, max_lag_min,
                                     center_by_machine=True),
        "pooled_raw": scan_lags(plant, variables, max_lag_min,
                                center_by_machine=False),
    }
    for m in machines:
        sel = plant[MACHINE_COL].eq(m).fillna(False)
        out[m] = scan_lags(plant[sel], variables, max_lag_min,
                           center_by_machine=False)
    return out


def select_population(scans: dict[str, LagScan], machines: list[str], policy: str) -> str:
    """把設定政策解析成實際母體名稱。"""
    if policy == "largest_coverage":
        return max(machines, key=lambda m: int(scans[m].segment_lengths.sum()))
    if policy == "per_machine_max":
        return policy
    if policy not in scans:
        raise ValueError(f"unknown lag population policy: {policy}")
    return policy


def combine_optimal(
    scans: dict[str, LagScan],
    machines: list[str],
    policy: str,
    direction_eps: float,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """依 policy 選出判定用的落後結果,並標註方向是否可辨識。"""
    frames = []
    for pop, sc in scans.items():
        frames.append(sc.optimal.assign(population=pop))
    allpop = pd.concat(frames, ignore_index=True)

    selected = select_population(scans, machines, policy)
    if selected == "per_machine_max":
        sub = allpop[allpop.population.isin(machines)]
        idx = sub.groupby(["var_x", "var_y"]).gain_ratio.idxmax()
        chosen = sub.loc[idx].copy()
    else:
        chosen = allpop[allpop.population == selected].copy()
    chosen["direction_identifiable"] = chosen.direction_margin >= direction_eps
    chosen.loc[chosen.best_lag_min == 0, "direction_identifiable"] = False
    chosen.loc[~chosen.direction_identifiable, "leader"] = "unidentifiable"
    return (
        chosen.sort_values("gain_ratio", ascending=False).reset_index(drop=True),
        allpop,
        selected,
    )
