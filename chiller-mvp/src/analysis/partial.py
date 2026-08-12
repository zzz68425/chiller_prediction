"""SPEC.md §6.3 偏相關與分箱交叉驗證。

原始相關會把透過第三個變數的間接效果算進去；本模組用最小平方殘差與分箱法提供
兩種控制方式，但不把統計控制解讀為因果辨識。

**純 numpy 實作,不引入 pingouin。** 偏相關就是「以最小平方剝除共變量後的殘差相關」,
    與標準殘差偏相關定義等價，且不需要增加另一個統計套件。

兩個必要的實作細節：

1. **共變量含 x 或 y 時自動剝除。** config 的 covariates 是 [cwrt, machine],
   但 elec_kw~cwrt 這個配對本身就含 cwrt —— 無法控制自己。
   自動拿掉同名者(此例只剩 machine),並在輸出表加 covars_used 欄記錄實際用了什麼,
   否則讀者會以為每一列的控制條件都一樣。

2. **machine 一律 dummy 編碼後納入。** 不同機台可能只涵蓋部分季節或負載區間；
   若不控制機台身分，跨機台與季節差異可能被誤認為變數間的直接關聯。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .prepare import MACHINE_COL


def machine_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """machine 的 dummy 編碼,丟掉第一類避免與截距共線。"""
    d = pd.get_dummies(df[MACHINE_COL].astype("string"), prefix="mach",
                       drop_first=True, dtype=float)
    d.index = df.index
    return d


def _residual(v: np.ndarray, A: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ beta


def partial_corr(df: pd.DataFrame, x: str, y: str,
                 covars: list[str]) -> tuple[float, int, list[str]]:
    """以最小平方剝除共變量後計算殘差相關。回傳 (r, n, 實際使用的共變量)。"""
    used = [c for c in covars if c not in (x, y) and c in df.columns]
    cols = [x, y] + used
    d = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < len(used) + 3:
        return float("nan"), len(d), used
    A = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in used])
    rx = _residual(d[x].to_numpy(float), A)
    ry = _residual(d[y].to_numpy(float), A)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan"), len(d), used
    return float(np.corrcoef(rx, ry)[0, 1]), len(d), used


def build_covariate_frame(pf_data: pd.DataFrame, covariates: list[str]) -> tuple[
    pd.DataFrame, list[str]
]:
    """把 config 的共變量名稱展開成實際欄位(machine → dummy)。"""
    out = pf_data.copy()
    names: list[str] = []
    for c in covariates:
        if c == MACHINE_COL:
            dm = machine_dummies(pf_data)
            for col in dm.columns:
                out[col] = dm[col]
            names.extend(dm.columns.tolist())
        else:
            names.append(c)
    return out, names


def partial_table(pf_data: pd.DataFrame, variables: list[str],
                  covariates: list[str], raw_pearson: pd.DataFrame,
                  cfg: dict) -> pd.DataFrame:
    frame, covar_cols = build_covariate_frame(pf_data, covariates)
    ind_thr = float(cfg["verdict"]["indirect_partial_abs"])
    neg = float(cfg["verdict"]["negligible_abs"])
    coll_thr = float(cfg["correlation"]["partial_collinearity_warn"])
    # 只取「本身也是分析變數」的共變量:machine 是類別欄,不在相關矩陣裡
    numeric_covars = [c for c in covariates if c in raw_pearson.columns]

    rows = []
    for x, y in combinations(variables, 2):
        r, n, used = partial_corr(frame, x, y, covar_cols)
        r0 = float(raw_pearson.loc[x, y])
        rows.append({
            "var_x": x, "var_y": y, "raw_r": r0, "partial_r": r, "n": n,
            # 欄名不可用 drop:DataFrame 有同名方法,r.drop 會取到方法而不是欄位
            "drop_abs": abs(r0) - abs(r) if np.isfinite(r) else np.nan,
            "covars_used": "+".join(used) if used else "(none)",
            "indirect": bool(abs(r0) >= neg and np.isfinite(r) and abs(r) < ind_thr),
            # 與共變量近乎共線時,線性偏相關會過度剝除 -> 該值不可解讀為「沒有關係」
            "collinear_with_covar": max(
                [abs(float(raw_pearson.loc[v, c]))
                 for v in (x, y) for c in numeric_covars if c not in (x, y)],
                default=0.0) >= coll_thr,
        })
    return pd.DataFrame(rows).sort_values("drop_abs", ascending=False).reset_index(drop=True)


def partial_matrix(pf_data: pd.DataFrame, variables: list[str],
                   covariates: list[str]) -> pd.DataFrame:
    frame, covar_cols = build_covariate_frame(pf_data, covariates)
    m = pd.DataFrame(np.eye(len(variables)), index=variables, columns=variables)
    for x, y in combinations(variables, 2):
        r, _, _ = partial_corr(frame, x, y, covar_cols)
        m.loc[x, y] = m.loc[y, x] = r
    return m


# ---------------------------------------------------------------------------
# 第二種控制法:同分箱內計算相關,交叉驗證
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BinnedResult:
    r_pooled: float
    n_total: int
    n_bins_used: int
    per_bin: pd.DataFrame


def binned_corr(df: pd.DataFrame, x: str, y: str, bin_col: str,
                edges: np.ndarray, min_per_bin: int = 30,
                also_by_machine: bool = True) -> BinnedResult:
    """在 bin_col 的每個分箱內各算一次相關,再以 Fisher z 依 (n-3) 加權合併。

    與偏相關的差別:偏相關假設共變量的效果是線性的,分箱法不假設任何函數形式。
    兩法結論一致才代表「控制住了」而不是「模型設定剛好如此」。

    ⚠️ 分箱必須含 machine。第一版只分 cwrt,等於拿「控制 cwrt+machine」的偏相關
    去比「只控制 cwrt」的分箱值,兩者本來就不該相等 —— 36 個配對只有 21 個一致,
    而不一致的正好都是 machine 效應大的那些(含 oa_t 的配對)。
    """
    cols = [x, y, bin_col] + ([MACHINE_COL] if also_by_machine else [])
    d = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    d = d.assign(_bin=pd.cut(d[bin_col], edges))
    keys = ["_bin", MACHINE_COL] if also_by_machine else ["_bin"]
    rows, zs, ws = [], [], []
    for b, g in d.groupby(keys, observed=True):
        if len(g) < min_per_bin:
            continue
        r = float(g[x].corr(g[y]))
        if not np.isfinite(r):
            continue
        rows.append({"bin": str(b), "n": len(g), "r": r})
        # 完全相關是合法結果；只在 Fisher z 轉換時避開無限大，不能丟掉整個分箱。
        bounded = float(np.clip(r, -1.0 + 1e-12, 1.0 - 1e-12))
        zs.append(np.arctanh(bounded))
        ws.append(len(g) - 3)
    if not zs:
        return BinnedResult(float("nan"), len(d), 0, pd.DataFrame(rows))
    z = float(np.average(zs, weights=ws))
    return BinnedResult(float(np.tanh(z)), len(d), len(zs), pd.DataFrame(rows))


def cross_validate(
    pf_data: pd.DataFrame,
    table: pd.DataFrame,
    bin_col: str,
    cfg: dict,
    tol: float | None = None,
) -> pd.DataFrame:
    """對每個配對同時給偏相關與分箱相關,標出兩法不一致者。"""
    s = cfg["stratify"]
    if tol is None:
        tol = float(cfg["correlation"]["binned_agreement_tolerance"])
    lo, hi = s["cwrt_bin_range"]
    edges = np.arange(lo, hi + s["cwrt_bin_width"], s["cwrt_bin_width"])
    out = []
    for _, r in table.iterrows():
        if bin_col in (r.var_x, r.var_y):
            out.append({"binned_r": np.nan, "n_bins": 0, "agree": None})
            continue
        b = binned_corr(
            pf_data,
            r.var_x,
            r.var_y,
            bin_col,
            edges,
            min_per_bin=int(s["min_rows"]),
        )
        agree = (np.isfinite(r.partial_r) and np.isfinite(b.r_pooled)
                 and abs(r.partial_r - b.r_pooled) <= tol)
        out.append({"binned_r": b.r_pooled, "n_bins": b.n_bins_used,
                    "agree": agree})
    return pd.concat([table.reset_index(drop=True), pd.DataFrame(out)], axis=1)
