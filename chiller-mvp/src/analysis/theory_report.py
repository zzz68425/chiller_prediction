"""把理論方向檢驗結果輸出成可稽核的中文 Markdown。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .theory_check import (
    ROLE_CONDITIONING,
    ROLE_DOWNSTREAM,
    ROLE_IDENTITY,
    SCOPE_FULL,
    TheoryCheckResult,
)

_ARROW = {
    "up": "↑",
    "down": "↓",
    "optimum": "∩",
    "ambiguous": "±",
}


def _value(value: object, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—" if value is None else str(value)
    return "—" if not np.isfinite(number) else f"{number:.{digits}f}"


def _text(value: object) -> str:
    """缺值一律顯示破折號；pandas 的 NaN 是 truthy，不能靠 ``or`` 兜底。"""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    text = str(value).strip()
    return text if text and text.lower() != "nan" else "—"


def _theory_symbol(row: pd.Series) -> str:
    symbol = _ARROW.get(str(row.get("theory_direction", "")), "—")
    return f"{symbol}*" if bool(row.get("theory_conditional", False)) else symbol


def _interval(row: pd.Series) -> str:
    low, high = row.get("ci95_low"), row.get("ci95_high")
    if not np.isfinite(pd.to_numeric(low, errors="coerce")):
        return "—"
    return f"[{_value(low, 3)}, {_value(high, 3)}]"


def _q(row: pd.Series) -> str:
    value = pd.to_numeric(row.get("q_value"), errors="coerce")
    if not np.isfinite(value):
        return "—"
    return "<1e-10" if value < 1e-10 else f"{value:.2e}"


def _target_section(result: TheoryCheckResult, target: str, unit: str) -> list[str]:
    rows = result.comparison[result.comparison["target"] == target]
    if rows.empty:
        return []
    lines = [
        "",
        f"| 參數 | 理論 | 實測方向 | 每 SD 效果（{unit}） | 每單位效果 | 95% CI | FDR q | GAM 曲線 | 轉折點 | 判定 |",
        "|---|:--:|:--:|---:|---:|---|---:|---|---:|---|",
    ]
    for _, row in rows.iterrows():
        label = str(row["predictor_label"])
        variable = str(row["predictor"])
        role = str(row.get("role", ""))
        mark = {ROLE_CONDITIONING: " ⓒ", ROLE_IDENTITY: " ⓘ", ROLE_DOWNSTREAM: " ⓓ"}.get(role, "")
        per_unit = row.get("effect_per_unit")
        predictor_unit = _text(row.get("unit"))
        if not np.isfinite(pd.to_numeric(per_unit, errors="coerce")):
            per_unit_text = "—"
        elif predictor_unit == "—":
            per_unit_text = _value(per_unit, 3)
        else:
            per_unit_text = f"{_value(per_unit, 3)} / {predictor_unit}"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{label}{mark}<br>`{variable}`",
                    _theory_symbol(row),
                    _text(row.get("observed_direction")),
                    _value(row.get("effect_per_sd"), 3),
                    per_unit_text,
                    _interval(row),
                    _q(row),
                    _text(row.get("gam_trend")),
                    _value(row.get("gam_turning_point"), 2),
                    _text(row.get("verdict")),
                ]
            )
            + " |"
        )
    return lines


def _load_curve_section(result: TheoryCheckResult, load: str) -> list[str]:
    """製冷量本身的 GAM 曲線；∩ 只有在夠寬的負載範圍上才看得出來。"""
    rows = result.gam[(result.gam["predictor"] == load) & (result.gam["status"] == "ok")]
    if rows.empty:
        return ["", "- 負載曲線不可用。"]
    lines = [
        "",
        "製冷量在條件式 MLR 裡是被控制的條件變數，估不出條件關聯，但 docx 對它有明確"
        "理論方向（對 kW 為 ↑、對 COP 為 ∩）。以下曲線刻意用**全部資料**而非共同支撐，"
        "因為最佳區間只有在夠寬的負載範圍上才可能出現；同時分機台各跑一次，"
        "確認 pooled 的形狀不是兩台混合造成的。",
        "",
        "| 目標 | 規格 | n | 觀察區間（kW） | 曲線 | 轉折點（kW） | 曲線幅度 |",
        "|---|---|---:|---|---|---:|---:|",
    ]
    for _, row in rows.iterrows():
        scope = "pooled（含機台因子）" if str(row["scope"]) == SCOPE_FULL else str(row["scope"])
        window = f"{_value(row.get('predictor_p05'), 1)} – {_value(row.get('predictor_p95'), 1)}"
        lines.append(
            f"| `{row['target']}` | {scope} | {int(row['n']):,} | {window} | "
            f"{_text(row.get('trend'))} | {_value(row.get('turning_point'), 1)} | "
            f"{_value(row.get('effect_range'), 3)} |"
        )
    return lines


def _machine_section(result: TheoryCheckResult) -> list[str]:
    """每台機台的標準化係數；「符合」的判定實際上有多依賴單一機台，看這裡。"""
    fitted = result.mlr[result.mlr["status"] == "ok"]
    machines = sorted(result.support.rows_by_machine)
    available = [name for name in machines if name in set(fitted["scope"])]
    if not available:
        return ["", "- 沒有可用的分機台估計。"]
    effects = fitted.pivot_table(
        index=["target", "predictor"], columns="scope", values="effect_per_sd"
    )
    directions = fitted.pivot_table(
        index=["target", "predictor"], columns="scope", values="direction", aggfunc="first"
    )
    lines = [
        "",
        "每台機台在共同支撐內各自估一次（標準化係數，單位為目標的 1 個標準差）。"
        "符號相同才算方向一致；不顯著的機台不計入一致性判定。",
        "",
        "| 目標 | 參數 | " + " | ".join(f"{name} 每 SD 效果" for name in available)
        + " | " + " | ".join(f"{name} 判定" for name in available) + " | 同號 |",
        "|---|---|" + "---:|" * len(available) + "---|" * len(available) + "---|",
    ]
    for (target, predictor), row in effects.iterrows():
        values = [row.get(name, np.nan) for name in available]
        labels = [
            _text(directions.loc[(target, predictor)].get(name)) for name in available
        ]
        finite = [value for value in values if np.isfinite(pd.to_numeric(value, errors="coerce"))]
        same = "—" if len(finite) < 2 else ("是" if len({np.sign(v) for v in finite}) == 1 else "**否**")
        lines.append(
            f"| `{target}` | `{predictor}` | "
            + " | ".join(_value(value, 2) for value in values)
            + " | "
            + " | ".join(labels)
            + f" | {same} |"
        )
    return lines


def generate_theory_report(path: str | Path, result: TheoryCheckResult, cfg: dict) -> Path:
    """寫入 docx 理論方向表的逐列比對結果。"""
    settings = cfg["theory_check"]
    support = result.support
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    counts = (
        result.comparison.groupby(["target", "verdict"], observed=True)
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["target", "n"], ascending=[True, False])
    )

    lines = [
        "# 理論方向檢驗：docx 方向表與觀測資料的逐列比對",
        "",
        f"> 產生時間：{datetime.now().isoformat(timespec='seconds')}",
        "> 本報告描述觀察資料中的**條件關聯**，不代表因果效果，也不是節能量保證。",
        "> 來源方向表：「資料分析後，整理出下列三個結論.docx」，已編碼於 "
        "`config/analysis.yaml` 的 `theory_directions`。",
        "",
        "## 檢驗設定",
        "",
        f"- 分析頻率：`{result.frequency}`（每台機台各自降頻後併表，不跨機台平均）",
        f"- 負載控制：`{support.load_control}`，以 {settings['load_bin_width_kw']} kW 分箱做固定效果",
        "- 模型：一次一個參數的 `目標 ~ z(參數) + 製冷量分箱 + 機台` OLS",
        "- 標準誤：「機台×日期」群聚穩健，容許同一天內任意自相關與異質變異",
        f"- 多重比較：{settings['fdr_method']}，α = {settings['fdr_alpha']}（同一 target × scope 內校正）",
        "- GAM：`statsmodels` GLMGam，`目標 ~ s(製冷量) + s(參數) + 機台`，"
        f"曲線只在參數 p05–p95 觀察區間判讀",
        f"- 主規格：`{settings['primary_scope']}`；一致性規格：`{', '.join(settings['consistency_scopes'])}`",
        "- 不清洗資料、不用 Tagname threshold 篩樣本、不做百分位截尾。",
        "",
        "## 跨機台共同負載支撐",
        "",
        "兩台主機的運轉負載範圍不同，直接比較等於用各自的區間互相外推。"
        "以下取各機台製冷量分位數的交集，所有 `common`／`CH4`／`CH5`／`load_*` 規格都在此區間內估計。",
        "",
        "| 機台 | p05 (kW) | p95 (kW) | 共同支撐內列數 |",
        "|---|---:|---:|---:|",
    ]
    for machine, row in support.per_machine.iterrows():
        lines.append(
            f"| {machine} | {_value(row['p_low'], 2)} | {_value(row['p_high'], 2)} | "
            f"{support.rows_by_machine.get(str(machine), 0):,} |"
        )
    lines += [
        "",
        f"- 共同支撐區間：**{_value(support.lower, 2)} – {_value(support.upper, 2)} kW**",
        f"- 共同支撐列數：{support.rows_common:,} ／ 全部 {support.rows_total:,} 列",
        "",
    ]
    if result.warnings:
        lines.append("### 警告")
        lines.append("")
        lines.extend(f"- {message}" for message in result.warnings)
        lines.append("")

    lines += [
        "## 判定總覽",
        "",
        "| 目標 | 判定 | 參數數 |",
        "|---|---|---:|",
    ]
    for _, row in counts.iterrows():
        lines.append(f"| `{row['target']}` | {row['verdict']} | {int(row['n'])} |")

    lines += [
        "",
        "標記：ⓒ 條件變數（本檢驗用來定義相同製冷條件）、ⓘ 與目標互為恆等式、"
        "ⓓ 目標的下游變數（方向只能讀成伴隨關係）。理論欄的 `*` 代表原表註明"
        "「相同冷量或相同負載條件下才成立」，本檢驗已用製冷量分箱控制。",
        "",
        "## 問題一：哪些變數使冰水主機功率上升或下降",
    ]
    lines += _target_section(result, "elec_kw", "kW")
    lines += ["", "## 問題二：哪些變數使 COP 提高或降低"]
    lines += _target_section(result, "cop", "COP")

    lines += ["", "## 問題三的前提：製冷量與 COP 的最佳區間"]
    lines += _load_curve_section(result, str(settings["load_control"]))

    lines += ["", "## 跨機台一致性"]
    lines += _machine_section(result)

    cautions = result.comparison[result.comparison["caution"].fillna("") != ""]
    lines += ["", "## 需要注意的項目", ""]
    if cautions.empty:
        lines.append("- 本次沒有額外註記。")
    else:
        for _, row in cautions.iterrows():
            lines.append(
                f"- `{row['target']}` ← `{row['predictor']}`（{row['predictor_label']}）：{row['caution']}"
            )

    lines += [
        "",
        "## 方法限制",
        "",
        "- 本檢驗一次只放一個參數，控制變數只有製冷量與機台，因此估到的是該參數的"
        "**總條件關聯**（含經由下游變數的路徑），不是扣掉下游後的直接效果。"
        "要看直接效果與可調建議請用 `robustness` 的規格曲線與建議卡。",
        "- 冷卻水溫、冷媒高壓、壓差、壓縮比、冷凝飽和溫度與 Lift 高度共線，"
        "屬於同一條冷凝負擔路徑；各列的效果**不可相加**當成獨立節能量。",
        "- GAM 轉折點是探索性結果，只說明觀察區間內曲線的形狀，不可直接當控制設定值。",
        "- 同製冷量下 COP 與功率的負向關係有一部分來自 `COP = 製冷量 / 功率` 的定義，"
        "不是獨立的機理證據；BMS COP 的來源公式目前仍未確認。",
        "- 判定為「符合」只代表方向與理論一致且在敏感度規格下不翻轉，"
        "不代表該參數可調、調整幅度可行，或效益已經量化。",
        "",
    ]
    target_path.write_text("\n".join(lines), encoding="utf-8")
    return target_path
