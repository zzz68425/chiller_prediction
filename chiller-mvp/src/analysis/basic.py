"""P4 §6.1 Pearson 與 Spearman 相關矩陣。

由 `src/preprocess/direction.py` 移植並擴充:原版只做「對單一 target 排序」,
這裡改成完整的 10×10 矩陣 + 45 個配對的長表,並保留原版的方向標記邏輯
(以 Spearman 判正負、低於中性門檻者不標方向)。

**優先看 Spearman**(陷阱 #11、#14):資料含量化訊號 —— `l_p` 僅 10 個相異值、
50.2% 集中在同一個值。Pearson 對量化與離群值都敏感,而本階段不做離群篩除。

相關一律用 **pairwise dropna**(pandas `.corr()` 的預設行為),不做補值:
補值是「用鄰居猜」,而相關性量測的正是共變關係,合成值會人為提高係數。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CorrResult:
    freq: str
    pearson: pd.DataFrame
    spearman: pd.DataFrame
    n_pairwise: pd.DataFrame
    variables: list[str]


def corr_matrices(df: pd.DataFrame, variables: list[str], freq: str) -> CorrResult:
    sub = df[variables]
    pearson = sub.corr(method="pearson")
    spearman = sub.corr(method="spearman")
    # pairwise 有效筆數:兩欄同時非缺的列數
    ok = sub.notna().astype(int)
    n = pd.DataFrame(ok.T.to_numpy() @ ok.to_numpy(), index=variables, columns=variables)
    return CorrResult(freq=freq, pearson=pearson, spearman=spearman,
                      n_pairwise=n, variables=list(variables))


def sign_label(r: float, negligible_abs: float) -> str:
    """|r| < negligible_abs 時符號不穩定,換個分層可能翻轉 —— 標為中性,不敘述方向。"""
    if r is None or not np.isfinite(r) or abs(r) < negligible_abs:
        return "~"
    return "+" if r > 0 else "-"


def strength_label(r: float, cfg: dict) -> str:
    """§5 的敘述分級。這是呈現時的用語,不是資料篩選門檻。"""
    v = cfg["verdict"]
    a = abs(r) if r is not None and np.isfinite(r) else 0.0
    if a >= float(v["strong_abs"]):
        return "strong"
    if a >= float(v["moderate_abs"]):
        return "moderate"
    if a >= float(v["negligible_abs"]):
        return "weak"
    return "negligible"


def pair_table(res: CorrResult, cfg: dict) -> pd.DataFrame:
    """45 個配對的長表。方向以 Spearman 判定(對量化與離群值穩健)。"""
    neg = float(cfg["verdict"]["negligible_abs"])
    rows = []
    for x, y in combinations(res.variables, 2):
        pe = float(res.pearson.loc[x, y])
        sp = float(res.spearman.loc[x, y])
        rows.append({
            "freq": res.freq, "var_x": x, "var_y": y,
            "n": int(res.n_pairwise.loc[x, y]),
            "pearson_r": pe, "spearman_r": sp,
            "abs_diff": abs(sp - pe),
            "sign": sign_label(sp, neg),
            "strength_spearman": strength_label(sp, cfg),
        })
    return pd.DataFrame(rows).sort_values("spearman_r", key=abs, ascending=False)


def divergent_pairs(table: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Pearson 與 Spearman 差異大的配對。

    差異大代表關係非線性、或被離群值主導 —— 兩種情況都表示不能只看 Pearson。
    """
    d = table[table["abs_diff"] > threshold].copy()
    return d.sort_values("abs_diff", ascending=False)


def check_matrix_invariants(res: CorrResult, rep) -> None:
    """§11:矩陣對稱、對角線為 1、係數皆在 [-1, 1]。"""
    for name, m in (("pearson", res.pearson), ("spearman", res.spearman)):
        a = m.to_numpy()
        if not np.allclose(a, a.T, equal_nan=True):
            rep.fail(f"{res.freq} {name} 矩陣不對稱")
        if not np.allclose(np.diag(a), 1.0):
            rep.fail(f"{res.freq} {name} 對角線不為 1")
        finite = a[np.isfinite(a)]
        if finite.size and (finite.min() < -1.0 - 1e-9 or finite.max() > 1.0 + 1e-9):
            rep.fail(f"{res.freq} {name} 係數超出 [-1, 1]:"
                     f"[{finite.min():.4f}, {finite.max():.4f}]")
