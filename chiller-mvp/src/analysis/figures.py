"""P4 圖表。沿用 `src/viz/style.py` 的統一樣式。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ..viz.style import PALETTE, apply_style, savefig


def _annot_fmt(m: pd.DataFrame) -> np.ndarray:
    return m.round(2).astype(object).to_numpy()


def heatmap(matrix: pd.DataFrame, title: str, out_dir: Path, name: str) -> Path:
    apply_style()
    n = len(matrix)
    fig, ax = plt.subplots(figsize=(0.85 * n + 2.5, 0.72 * n + 2))
    sns.heatmap(
        matrix, ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"size": 7.5},
        square=True, linewidths=0.5, linecolor="white",
        cbar_kws={"shrink": 0.7, "label": "r"},
    )
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.grid(False)
    return savefig(fig, out_dir, name)


def clustermap(matrix: pd.DataFrame, title: str, out_dir: Path, name: str) -> Path:
    """以 1 - |r| 為距離做階層分群,看變數家族結構。

    用 |r| 而非 r:反相關一樣代表「同一個物理機制」,只是方向相反,
    分群時應視為近鄰。
    """
    apply_style()
    dist = 1.0 - matrix.abs()
    np.fill_diagonal(dist.values, 0.0)
    g = sns.clustermap(
        matrix, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        row_linkage=None, col_linkage=None,
        metric="euclidean", method="average",
        annot=True, fmt=".2f", annot_kws={"size": 7},
        figsize=(0.95 * len(matrix) + 3, 0.85 * len(matrix) + 3),
        linewidths=0.5, linecolor="white",
        cbar_pos=(0.02, 0.83, 0.03, 0.14),
    )
    g.ax_heatmap.set_title(title, pad=60)
    g.ax_heatmap.tick_params(axis="x", rotation=45)
    g.ax_heatmap.tick_params(axis="y", rotation=0)
    for lbl in g.ax_heatmap.get_xticklabels():
        lbl.set_ha("right")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    g.savefig(p, bbox_inches="tight")
    plt.close(g.figure)
    return p


def r_vs_timescale(by_freq: pd.DataFrame, freqs: list[str], out_dir: Path,
                   name: str, top: int = 10) -> Path:
    """r 隨取樣頻率的變化。相關係數會隨時間尺度系統性改變,不是隨機波動。"""
    apply_style()
    primary = by_freq[by_freq.freq == freqs[len(freqs) // 2]]
    keep = (primary.reindex(primary.spearman_r.abs().sort_values(ascending=False).index)
            .head(top)[["var_x", "var_y"]].apply(tuple, axis=1).tolist())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for x, y in keep:
        sub = by_freq[(by_freq.var_x == x) & (by_freq.var_y == y)]
        sub = sub.set_index("freq").reindex(freqs)
        ax.plot(range(len(freqs)), sub.spearman_r, marker="o", ms=3.5, lw=1.2,
                label=f"{x}~{y}")
    ax.set_xticks(range(len(freqs)))
    ax.set_xticklabels(freqs)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xlabel("resample frequency")
    ax.set_ylabel("Spearman r")
    ax.set_title("Correlation vs time scale (top pairs at primary frequency)")
    ax.legend(ncol=2, fontsize=7, loc="best")
    return savefig(fig, out_dir, name)


def lag_curves(curves: pd.DataFrame, optimal: pd.DataFrame, out_dir: Path,
               name: str, top: int = 6) -> Path:
    """落後相關曲線。挑「靠落後獲益最大」的配對 —— 那些正是同時刻比對會誤判的。"""
    apply_style()
    sel = optimal.head(top)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for _, row in sel.iterrows():
        x, y = row.var_x, row.var_y
        fwd = curves[(curves.var_x == x) & (curves.var_y == y)].copy()
        rev = curves[(curves.var_x == y) & (curves.var_y == x)].copy()
        fwd["signed"] = fwd.lag_min
        rev["signed"] = -rev.lag_min
        c = pd.concat([rev, fwd]).sort_values("signed")
        line, = ax.plot(c.signed, c.r, lw=1.3, label=f"{x} -> {y}")
        ax.plot([row.best_lag_min], [row.lagged_r], "o", ms=5,
                color=line.get_color())
    ax.axvline(0, color="0.35", lw=0.9, ls="--")
    ax.axhline(0, color="0.35", lw=0.9)
    ax.set_xlabel("lag [min]   (positive: var_x leads var_y)")
    ax.set_ylabel("Pearson r")
    ax.set_title("Lagged correlation (1-min data, within contiguous running segments)")
    ax.legend(fontsize=7.5, ncol=2)
    return savefig(fig, out_dir, name)


def partial_vs_raw(table: pd.DataFrame, out_dir: Path, name: str,
                   indirect_thr: float = 0.15,
                   negligible_thr: float = 0.3) -> Path:
    """原始相關 vs 偏相關。落在對角線下方越遠,代表越多是間接效果。"""
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 6))
    t = table.dropna(subset=["partial_r"])
    ax.plot([-1, 1], [-1, 1], color="0.6", lw=1, ls="--", zorder=1)
    ind = t[t.indirect]
    rest = t[~t.indirect]
    ax.scatter(rest.raw_r, rest.partial_r, s=26, alpha=0.75,
               color=PALETTE["blue"], label="direct / other", zorder=2)
    ax.scatter(ind.raw_r, ind.partial_r, s=46, color=PALETTE["red"],
               label="indirect (confounded)", zorder=3)
    for _, r in ind.iterrows():
        ax.annotate(f"{r.var_x}~{r.var_y}", (r.raw_r, r.partial_r),
                    textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.axhspan(-indirect_thr, indirect_thr, color=PALETTE["red"], alpha=0.06, zorder=0)
    ax.axvline(negligible_thr, color="0.75", lw=0.8)
    ax.axvline(-negligible_thr, color="0.75", lw=0.8)
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("raw Pearson r")
    ax.set_ylabel("partial r (controlling cwrt + machine)")
    ax.set_title("Raw vs partial correlation")
    ax.legend(loc="upper left")
    return savefig(fig, out_dir, name)
