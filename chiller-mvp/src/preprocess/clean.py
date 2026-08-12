"""§6.1–6.2 清洗與缺值處理。

資料處理三原則(見 config/preprocess.yaml 的 `clean:` 區塊,全流程一致):

  A 分層不可逆性遞增 —— raw 不動值;clean 可動值但每一處都有旗標可回推。
  B 標記優先於刪除 —— 只有「該讀值本身不可能成立」才清成 NaN(哨兵值、溫度寫 0、
    運轉中 thermal<=0、COP 超出範圍)。跨欄位的一致性違反(ΔT、壓力、揚程)
    **只標記、不動值**,因為不知道是哪一支感測器錯,清掉等於憑空選一邊。
  C 補值不得以無效值為錨點 —— 內插兩端必須通過所有有效性檢查。

輸出兩個檔:
  clean_{interval}.parquet   值層(21 欄,與 raw 同形狀)
  flags_{interval}.parquet   旗標層(每一處修改、每一條規則都在這裡)
以 timestamp 索引 join。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .align import contiguous_runs
from .state import count_transitions, mark_running, mark_steady, mark_transient


@dataclass
class CleanResult:
    values: pd.DataFrame
    flags: pd.DataFrame
    report: dict[str, Any] = field(default_factory=dict)


def _role_of(column: str) -> str:
    return column.split(".")[-1]


def _machine_of(column: str) -> str | None:
    parts = column.split(".")
    return parts[0] if len(parts) > 1 else None


# ---------------------------------------------------------------------------
# 步驟 1:值層有效性 —— 哪些「單一讀值」在物理上不可能成立
# ---------------------------------------------------------------------------


def cell_validity(
    raw: pd.DataFrame, machines: list[str], derived: dict, cfg: dict
) -> tuple[pd.DataFrame, dict[str, pd.Series], dict[str, Any]]:
    """回傳 (invalid_cell 布林表, §6.1 規則旗標, 統計)。

    兩者刻意分開:
      invalid_cell —— 「這一格被清成 NaN」,用於值層追溯,理由可能是哨兵值、
                      溫度寫 0、停機時 COP 無定義等,不一定代表設備異常。
      規則旗標     —— 規格 §6.1 逐條列出的缺陷,語意是「這是一筆有問題的量測」。
    混在一起會讓「停機時 COP 無定義」(設計行為)被算進 invalid_cop 的違反率,
    分母又是運轉列數,結果算出 473% 這種數字。
    """
    c = cfg["clean"]
    invalid = pd.DataFrame(False, index=raw.index, columns=raw.columns)
    rules: dict[str, pd.Series] = {}
    stats: dict[str, Any] = {}

    # 1a 非有限值與 int64 溢位/哨兵值。務必用 isfinite 與範圍雙重檢查(§6.1)。
    limit = float(c["sentinel_abs_limit"])
    nonfinite = ~np.isfinite(raw.to_numpy(dtype=float))
    sentinel = raw.abs().to_numpy(dtype=float) > limit
    bad = nonfinite | sentinel
    invalid |= pd.DataFrame(bad, index=raw.index, columns=raw.columns)
    stats["nonfinite_cells"] = int(nonfinite.sum())
    stats["sentinel_cells"] = int(np.nansum(sentinel))

    # 1b 溫度點位的 0.0 = BMS 的無效寫入,不是量測值。
    # 這條是原則 C 的關鍵:不排除掉,它會變成內插的錨點(實測造成 27.5°C → 0°C 的假斜坡)。
    zero_roles = set(c["zero_is_invalid_roles"])
    zero_cols = [col for col in raw.columns if _role_of(col) in zero_roles]
    zero_hit = raw[zero_cols].eq(0.0)
    invalid[zero_cols] |= zero_hit
    stats["zero_temperature_cells"] = {
        col: int(zero_hit[col].sum()) for col in zero_cols if zero_hit[col].any()
    }

    # 1c 全欄位同時為 0 → 擷取失效
    all_zero = raw.notna().all(axis=1) & raw.eq(0).all(axis=1)
    invalid.loc[all_zero, :] = True
    stats["all_zero_rows"] = int(all_zero.sum())

    # 1d 以「目前仍有效」的電功率做初判運轉,再套運轉中才成立的規則
    prelim = raw.mask(invalid)
    running_prelim = {
        m: mark_running(prelim[f"{m}.elec_kw"],
                        float(derived["run_thresholds"][m]["threshold"]))
        for m in machines
    }

    # 運轉中 thermal_kw <= 0:冷凍能力不可能為零或負 → 該讀值本身無效
    thermal_hit = {}
    for m in machines:
        col = f"{m}.thermal_kw"
        if col not in raw:
            continue
        hit = running_prelim[m] & prelim[col].le(0)
        invalid[col] |= hit
        rules[f"{m}.invalid_thermal"] = hit          # §6.1:運轉中 thermal_kw <= 0
        thermal_hit[col] = int(hit.sum())
    stats["nonpositive_thermal_cells"] = thermal_hit

    # COP 超出 [cop_min, cop_max] → 無效;停機時 COP 無定義 → 亦視為無效格
    cop_hit, cop_off = {}, {}
    lo, hi = float(c["cop_min"]), float(c["cop_max"])
    for m in machines:
        col = f"{m}.cop"
        if col not in raw:
            continue
        out_of_range = prelim[col].le(lo) | prelim[col].gt(hi)
        hit = running_prelim[m] & out_of_range
        off = ~running_prelim[m] & prelim[col].notna()
        invalid[col] |= hit | off
        rules[f"{m}.invalid_cop"] = hit              # §6.1:運轉中 COP 超出範圍
        rules[f"{m}.cop_undefined_off"] = off        # 停機時無定義,非缺陷
        cop_hit[col], cop_off[col] = int(hit.sum()), int(off.sum())
    stats["cop_out_of_range_cells"] = cop_hit
    stats["cop_undefined_when_off_cells"] = cop_off

    # 1e 原則 C 的保護:真實中斷前後 gap_guard_steps 步內,只要出現任何無效格,
    #    整列的該欄位一併排除在錨點之外(BMS 重連時常連寫數列 0 或殘值)。
    guard = int(c["gap_guard_steps"])
    gap_all = raw.isna().all(axis=1).to_numpy()
    guard_hit = 0
    if guard > 0 and gap_all.any():
        n = len(raw)
        near_gap = np.zeros(n, dtype=bool)
        for a, b in contiguous_runs(gap_all):
            near_gap[max(a - guard, 0):min(b + guard + 1, n)] = True
        near = pd.Series(near_gap, index=raw.index)
        already = invalid.any(axis=1)
        extend = near & already
        # 只把「已經有無效格」的那幾列中,仍為 0 的欄位一併標為無效
        zero_now = raw.eq(0.0)
        add = zero_now.loc[extend]
        guard_hit = int(add.sum().sum() - invalid.loc[extend][add].sum().sum())
        invalid.loc[extend] |= add
    stats["gap_guard_extra_cells"] = guard_hit

    stats["invalid_cells_total"] = int(invalid.sum().sum())
    return invalid, rules, stats


# ---------------------------------------------------------------------------
# 步驟 2:補值 —— 只補「兩端錨點都有效」的短缺值段
# ---------------------------------------------------------------------------


def impute_short_gaps(
    values: pd.DataFrame, max_steps: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐欄補值,回傳 (補值後的值, 逐格 is_imputed)。

    只補「完整長度 <= max_steps 且不碰資料邊界」的缺值段。長中斷完整保留 ——
    只補兩端會把通訊中斷偽造成真實量測。
    因為呼叫前已把所有無效格清成 NaN,錨點必然是有效值(原則 C)。
    """
    out = values.copy()
    imputed = pd.DataFrame(False, index=values.index, columns=values.columns)
    n = len(values)
    for col in values.columns:
        s = values[col]
        missing = s.isna().to_numpy()
        if not missing.any():
            continue
        sel = np.zeros(n, dtype=bool)
        for a, b in contiguous_runs(missing):
            if (b - a + 1) <= max_steps and a > 0 and b < n - 1:
                sel[a:b + 1] = True
        if not sel.any():
            continue
        filled = s.interpolate(method="time", limit_area="inside")
        mask = pd.Series(sel, index=s.index) & filled.notna()
        out.loc[mask, col] = filled.loc[mask]
        imputed[col] = mask
    return out, imputed


# ---------------------------------------------------------------------------
# 步驟 3:一致性規則 —— 只標記、不動值
# ---------------------------------------------------------------------------


def consistency_flags(
    values: pd.DataFrame, machine: str, running: pd.Series, cfg: dict
) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    c = cfg["clean"]
    flags: dict[str, pd.Series] = {}
    detail: dict[str, Any] = {}

    for name, spec in c["consistency_rules"].items():
        left, right = f"{machine}.{spec['left']}", f"{machine}.{spec['right']}"
        if left not in values or right not in values:
            continue
        both = values[[left, right]].notna().all(axis=1)
        scope = running & both
        violated = scope & ~(values[left] > values[right])
        flags[name] = violated
        n = int(scope.sum())
        detail[name] = {
            "rule": f"{spec['left']} > {spec['right']} while running",
            "n_checked": n,
            "n_violated": int(violated.sum()),
            "violation_rate": float(violated.sum() / n) if n else None,
        }

    # flow_low:低於運轉中位數的一定比例(§6.1)。中位數由資料推導,不是常數。
    col = f"{machine}.flow"
    if col in values:
        med = float(values.loc[running, col].median())
        frac = float(c["flow_low_fraction"])
        low = running & values[col].notna() & values[col].lt(frac * med)
        flags["flow_low"] = low
        detail["flow_low"] = {
            "rule": f"flow < {frac} x running median",
            "running_median": med,
            "threshold": frac * med,
            "n_violated": int(low.sum()),
            "violation_rate": float(low.sum() / max(int(running.sum()), 1)),
        }
    return flags, detail


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def clean_and_flag(
    raw: pd.DataFrame, machines: list[str], derived: dict, cfg: dict
) -> CleanResult:
    c = cfg["clean"]
    report: dict[str, Any] = {
        "input_shape": [int(raw.shape[0]), int(raw.shape[1])],
        "input_missing_cells": int(raw.isna().sum().sum()),
        "input_missing_rows_all": int(raw.isna().all(axis=1).sum()),
    }

    # --- 1. 值層有效性 ---
    invalid, rules, vstats = cell_validity(raw, machines, derived, cfg)
    report["validity"] = vstats

    # 真實中斷:在「清洗之前」就記錄,否則補值後會消失(這是舊版遺失 2/25 事件的原因)
    gap_all_raw = raw.isna().all(axis=1)

    values = raw.mask(invalid)

    # --- 2. 補值 ---
    max_steps = int(derived["interp_limit_steps"])
    if c["impute_invalid"]:
        values, imputed = impute_short_gaps(values, max_steps)
    else:
        imputed = pd.DataFrame(False, index=raw.index, columns=raw.columns)
    report["imputation"] = {
        "max_steps": max_steps,
        "cells": int(imputed.sum().sum()),
        "cells_by_column": {k: int(v) for k, v in imputed.sum().items() if v},
        "rows_any": int(imputed.any(axis=1).sum()),
    }

    # --- 3. 旗標層 ---
    flags = pd.DataFrame(index=raw.index)
    flags["gap.all_columns"] = gap_all_raw
    flags["quality.invalid_cell_any"] = invalid.any(axis=1)
    flags["quality.imputed_any"] = imputed.any(axis=1)
    for col in raw.columns:
        flags[f"imputed.{col}"] = imputed[col]        # 逐欄補值追溯
        flags[f"cell_invalid.{col}"] = invalid[col]   # 逐欄「被清成 NaN」追溯

    req_globals = [g for g in c["required_globals"] if g in values]
    report["machines"] = {}
    for m in machines:
        elec = values[f"{m}.elec_kw"]
        thr = float(derived["run_thresholds"][m]["threshold"])
        running = mark_running(elec, thr)
        valid_sig = elec.notna()
        transient = mark_transient(running, valid_sig, int(derived["transient_steps"]))
        sd_cfg = derived["steady"]
        steady = mark_steady(
            values, m, running, transient, list(sd_cfg["roles"]),
            int(sd_cfg["window_steps"]), sd_cfg["absolute_thresholds_running_only"],
        )
        cons, detail = consistency_flags(values, m, running, cfg)

        flags[f"{m}.is_run"] = running
        flags[f"{m}.is_gap"] = ~valid_sig          # §6.2:該機沒有有效電功率讀值
        flags[f"{m}.is_transient"] = transient
        flags[f"{m}.is_steady"] = steady
        for name, s in cons.items():
            flags[f"{m}.{name}"] = s

        # §6.1 的規則旗標(語意 = 這是一筆有問題的量測),與 cell_invalid 分開
        for name, mask in rules.items():
            if name.startswith(f"{m}."):
                flags[name] = mask

        # any_invalid 只彙總「缺陷」,不含 cop_undefined_off 這種設計行為
        inv_cols = [c_ for c_ in flags.columns
                    if c_.startswith(f"{m}.invalid_") or c_ == f"{m}.flow_low"]
        flags[f"{m}.any_invalid"] = flags[inv_cols].any(axis=1) if inv_cols else False

        req = [f"{m}.{r}" for r in c["required_roles"] if f"{m}.{r}" in values] + req_globals
        complete = values[req].notna().all(axis=1)
        imputed_req = imputed[req].any(axis=1)
        # ⚠️ analysis_ready 必須排除補值列:補過的點必然看起來正常,
        #    拿去做異常偵測等於先把要找的東西抹掉(§6.2)
        ready = running & steady & complete & ~imputed_req & ~flags[f"{m}.any_invalid"]
        flags[f"{m}.analysis_ready"] = ready

        report["machines"][m] = {
            "run_threshold": thr,
            "running_rows": int(running.sum()),
            "running_rate": float(running.mean()),
            "gap_rows": int((~valid_sig).sum()),
            "transitions": count_transitions(running, valid_sig),
            "transient_rows": int(transient.sum()),
            "steady_rows": int(steady.sum()),
            "steady_rate_of_running": float(steady.sum() / max(int(running.sum()), 1)),
            "analysis_ready_rows": int(ready.sum()),
            "analysis_ready_rate": float(ready.mean()),
            "consistency": detail,
            "imputed_required_rows": int(imputed_req.sum()),
        }

    report["output_missing_cells"] = int(values.isna().sum().sum())
    report["output_missing_by_column"] = {
        k: int(v) for k, v in values.isna().sum().items() if v
    }
    return CleanResult(values=values, flags=flags, report=report)
