"""依實際輸出表自動產生中文相關性分析報告。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .collinear import CollinearityResult


def _number(value, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{float(value):+.{digits}f}"


def _table(headers: list[str], rows: list[list[object]]) -> str:
    if not rows:
        return "_無_"
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def generate_correlation_report(
    output: Path,
    analysis: pd.DataFrame,
    primary_frequency: str,
    primary_pairs: pd.DataFrame,
    verdicts: pd.DataFrame,
    collinearity: CollinearityResult,
    generated_files: list[Path],
) -> Path:
    """報告只從本次計算結果生成，不引用舊 P3 quality report。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    machines = analysis["machine"].value_counts().to_dict()
    counts = verdicts["verdict"].value_counts().to_dict()
    top = primary_pairs.reindex(primary_pairs["spearman_r"].abs().sort_values(ascending=False).index)

    top_rows = [
        [
            f"`{row.var_x} ~ {row.var_y}`",
            f"{int(row.n):,}",
            _number(row.pearson_r),
            _number(row.spearman_r),
            row.strength_spearman,
        ]
        for row in top.head(12).itertuples(index=False)
    ]
    robust_rows = [
        [
            f"`{row.var_x} ~ {row.var_y}`",
            row.direction,
            _number(row.spearman_r),
            f"[{_number(row.spearman_ci_low)}, {_number(row.spearman_ci_high)}]",
            _number(row.partial_r),
        ]
        for row in verdicts[verdicts["verdict"] == "robust"].itertuples(index=False)
    ]
    special_rows = [
        [
            f"`{row.var_x} ~ {row.var_y}`",
            row.verdict,
            _number(row.spearman_r),
            _number(row.partial_r),
            row.reason_zh,
        ]
        for row in verdicts[
            verdicts["verdict"].isin(
                ["lag_hidden", "indirect", "nonlinear", "scale_dependent", "sign_unstable"]
            )
        ].itertuples(index=False)
    ]
    vif_rows = [
        [
            f"`{row.variable}`",
            "∞" if not np.isfinite(row.vif) else f"{row.vif:,.2f}",
            "是" if row.display_high else "否",
        ]
        for row in collinearity.table.itertuples(index=False)
    ]
    has_requested_derived = {
        "chw_delta_t",
        "cw_delta_t",
        "load_ratio",
        "refrigerant_compression_ratio",
        "refrigerant_pressure_delta",
        "refrigerant_lift",
    }.issubset(analysis.columns)
    derived_contract = (
        [
            "- 同機台、同分鐘衍生：`chw_delta_t = chrt - chst`、",
            "  `cw_delta_t = cwst - cwrt`、`load_ratio = elec_kw / 118`（1.0 = 100%）。",
            "- 冷媒衍生：`refrigerant_compression_ratio = h_p / l_p`、",
            "  `refrigerant_pressure_delta = h_p - l_p`、",
            "  `refrigerant_lift = cond_sat_t - evap_sat_t`；來源無效時不補值。",
        ]
        if has_requested_derived
        else []
    )
    derived_collinearity = (
        [
            "本資料包含多組精確恆等式：功率／負載率，以及原始兩欄／差值三元組。把同組的",
            "全部成員放入設計矩陣時必然 rank deficient／VIF 無限大；這不代表資料毀損，",
            "未來多元迴歸須依問題選擇原始量測或衍生量，不能把同一資訊重複放入模型。",
            "",
        ]
        if has_requested_derived
        else []
    )

    lines = [
        "# 冰水主機 value 相關性分析報告",
        "",
        f"> 產生時間：{datetime.now().isoformat(timespec='seconds')}",
        "> 本報告描述統計關聯，不代表因果，也不提供預測模型。",
        "",
        "## 1. 資料與清洗契約",
        "",
        f"- 分析資料：`data/analysis_1min.parquet`，{len(analysis):,} 列。",
        f"- 時間範圍：{analysis.index.min()} ～ {analysis.index.max()}。",
        f"- 機台列數：{machines}。",
        "- 運轉判定只有 `elec_kw > 0`；停機列整台排除。",
        "- 未內插，未套用溫度、壓力、COP、流量或穩態門檻。",
        "- NaN／inf／型別溢位以缺值處理，各配對採 pairwise dropna。",
        *derived_contract,
        "",
        "## 2. 方法",
        "",
        f"主頻率為 **{primary_frequency}**，另掃描 1min～6h。分析包含 Pearson、Spearman、",
        "lag、偏相關、cwrt×machine 分箱、Mutual Information、VIF、分層、有效樣本數與",
        "stationary block bootstrap。Verdict 是上述結果的彙整，不參與清洗。",
        "",
        "## 3. 主頻率的主要相關",
        "",
        _table(["配對", "n", "Pearson", "Spearman", "強度"], top_rows),
        "",
        "## 4. Verdict 摘要",
        "",
        f"{len(verdicts)} 個配對的分類數量：`{counts}`。只有 `robust` 可直接描述穩健正／反相關。",
        "",
        _table(["穩健配對", "方向", "Spearman", "95% CI", "Partial"], robust_rows),
        "",
        "### 需要附帶限制的配對",
        "",
        _table(["配對", "Verdict", "Spearman", "Partial", "原因"], special_rows),
        "",
        "## 5. 共線性",
        "",
        f"標準化設計矩陣條件數為 **{collinearity.condition_number:,.2f}**，",
        f"矩陣 rank 為 {collinearity.rank}/{len(collinearity.table)}。VIF 只作診斷，不自動刪欄。",
        "",
        _table(["變數", "VIF", "高 VIF 顯示"], vif_rows),
        "",
        "高 VIF 代表同一批解釋變數可互相預測，若未來加入多元線性回歸，係數可能變號、",
        "信賴區間膨脹或對樣本期間敏感；不能把高 VIF 直接當成刪除某個物理量的理由。",
        "",
        *derived_collinearity,
        "## 6. 資料限制",
        "",
        "- 缺少 HPC 排程、冷卻水塔頻率、濕球溫度及完整系統輔機功率。",
        "- 機台與季節可能重疊，因此合併結果必須搭配分機台／月份結果閱讀。",
        "- 偏相關控制變數近乎共線時不具可辨識性，已由 `collinear_with_covar` 標示。",
        "- Lag 峰值可能受到 BMS 塊狀寫入與量化影響，方向差距不足時不宣稱領先關係。",
        "- 目前結果只適用於本批資料涵蓋的運轉區間。",
        "",
        "## 7. 產出",
        "",
    ]
    lines.extend(f"- `{path.as_posix()}`" for path in generated_files)
    lines.extend(
        [
            "",
            "完整逐配對結果請看 `outputs/tables/verdict.csv`；互動篩選請啟動 Streamlit。",
            "",
        ]
    )
    output.write_text("\n".join(lines), encoding="utf-8")
    return output
