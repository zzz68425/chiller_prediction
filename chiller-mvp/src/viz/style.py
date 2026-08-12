"""繪圖統一樣式(中文字型 fallback + 一致配色)。"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

PALETTE = {
    "blue": "#2f6f9f",
    "orange": "#e08a2e",
    "green": "#3e8f6d",
    "red": "#c0453a",
    "purple": "#7a5ba8",
    "grey": "#7a7f87",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 130,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            # 圖表標題/標籤一律使用英文(§8:變數命名用英文),避免中文缺字方框
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
        }
    )


def savefig(fig, out_dir: str | Path, name: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p
