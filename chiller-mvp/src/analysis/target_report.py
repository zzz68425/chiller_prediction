"""將 YAML 預設動態目標模型輸出成可稽核的中文 Markdown。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .target import TargetAnalysisResult


def _value(value: object, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "—" if not np.isfinite(number) else f"{number:.{digits}f}"


def generate_target_report(
    path: str | Path,
    result: TargetAnalysisResult,
    frequency: str,
    target: str,
    predictors: list[str],
    controls: list[str],
    grouping: str,
    hac_hours: int,
) -> Path:
    """寫入預設模型結果；臨界值不參與模型，因此不在此生成超限結論。"""
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 動態目標變數分析：預設模型",
        "",
        f"> 產生時間：{datetime.now().isoformat(timespec='seconds')}",
        "> 本報告描述觀察資料中的條件關聯，不代表因果或控制效果。",
        "",
        "## 模型設定",
        "",
        f"- 目標 Y：`{target}`",
        f"- 候選 X：`{', '.join(predictors)}`",
        f"- 控制變數：`{', '.join(controls) if controls else '(none)'}`",
        f"- 分組：`{grouping}`",
        f"- 頻率：`{frequency}`",
        f"- HAC 時間窗：{hac_hours} 小時",
        "- 所有係數使用各模型群組內相同的 complete-case 資料列。",
        "- Tagname threshold 只用於 OLS 圖表虛線，不參與清洗、排除或模型估計。",
        "",
        "## 模型摘要",
        "",
        "| 群組 | n | Adjusted R² | MAE | RMSE | 殘差 lag-1 | 狀態 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in result.summaries.itertuples(index=False):
        lines.append(
            f"| {row.group} | {row.n:,} | {_value(row.adjusted_r_squared)} | "
            f"{_value(row.mae)} | {_value(row.rmse)} | {_value(row.residual_lag1)} | "
            f"{row.status} |"
        )

    lines.extend(
        [
            "",
            "## 候選變數結果",
            "",
            "| 群組 | X | 類型 | 標準化 β | HAC 95% CI | VIF | Spearman | Partial | 穩定性 |",
            "|---|---|---|---:|---|---:|---:|---:|---|",
        ]
    )
    for row in result.coefficients.itertuples(index=False):
        interval = f"[{_value(row.hac_ci_low)}, {_value(row.hac_ci_high)}]"
        lines.append(
            f"| {row.group} | `{row.predictor}` | {row.category} | "
            f"{_value(row.standardized_coefficient)} | {interval} | {_value(row.vif, 2)} | "
            f"{_value(row.spearman_r)} | {_value(row.partial_r)} | {row.stability} |"
        )

    lines.extend(["", "## 警告與限制", ""])
    if result.warnings:
        lines.extend(f"- {warning}" for warning in result.warnings)
    else:
        lines.append("- 本次模型沒有額外程式警告；仍不可解讀為因果。")
    lines.extend(
        [
            "- `thermal_kw` 來源只說明為製冷量，未提供計算公式。",
            "- `H_P`／`L_P` 的來源單位與參考值單位不一致，未進行數值比較。",
            "- 互動式自訂模型請使用 Streamlit 的「目標驅動分析」分頁。",
            "",
        ]
    )
    target_path.write_text("\n".join(lines), encoding="utf-8")
    return target_path
