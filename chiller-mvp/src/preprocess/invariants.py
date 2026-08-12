"""§7 不變量檢查 —— 違反即 FAIL 中止。

與 §8 參考輪廓的差別(規格 §0 原則三,兩者混在一起是前一版最大的錯誤):
  不變量   = 物理與邏輯上永遠成立的約束        → FAIL,中止
  參考輪廓 = 上一批資料的統計特徵              → WARN,繼續執行並記錄
「運轉率 82.5%」不是不變量,新資料的運轉率本來就會不同;
「運轉中 chrt > chst」才是。

允許少量違反的項目設**比例上限**而非零容忍,因為感測器雜訊會造成偶發違反。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Report


def check_all(
    values: pd.DataFrame,
    flags: pd.DataFrame,
    machines: list[str],
    derived: dict,
    cfg: dict,
    rep: Report,
) -> list[dict]:
    """跑完所有不變量,結果寫進 rep(FAIL/WARN),並回傳逐項明細。"""
    inv = cfg["invariants"]
    limits = inv["max_violation_rate"]
    rows: list[dict] = []

    def record(name: str, n_bad: int, n_scope: int, limit: float, note: str = ""):
        rate = (n_bad / n_scope) if n_scope else 0.0
        ok = rate <= limit
        rows.append({"invariant": name, "violations": n_bad, "scope": n_scope,
                     "rate": rate, "limit": limit, "pass": ok, "note": note})
        if not ok:
            rep.fail(f"{name}: {n_bad:,}/{n_scope:,} = {rate:.4%} > 上限 {limit:.4%}  {note}")
        return ok

    # --- 時間索引 ---
    strictly_increasing = values.index.is_monotonic_increasing and not values.index.has_duplicates
    rows.append({"invariant": "time index strictly increasing & unique", "violations": 0,
                 "scope": len(values), "rate": 0.0, "limit": 0.0,
                 "pass": bool(strictly_increasing), "note": ""})
    if not strictly_increasing:
        rep.fail("時間索引不是嚴格遞增或有重複")

    # --- 取樣間隔可穩定推導(階段 2 已檢查,這裡確認 derived 有落地) ---
    step = pd.Series(values.index).diff().dt.total_seconds().dropna()
    uniform = bool((step == float(derived["interval_s"])).all())
    rows.append({"invariant": "grid is uniform", "violations": int((step != derived["interval_s"]).sum()),
                 "scope": len(step), "rate": 0.0, "limit": 0.0, "pass": uniform, "note": ""})
    if not uniform:
        rep.fail("網格不是等間隔")

    # --- 對齊後的 NaN 只出現在真實中斷區段(連續且各點位一致) ---
    partial = flags["gap.all_columns"].eq(False) & values.isna().any(axis=1)
    # COP 停機時無定義屬設計行為,排除後再看
    cop_cols = [f"{m}.cop" for m in machines if f"{m}.cop" in values]
    non_cop = values.drop(columns=cop_cols)
    partial_non_cop = flags["gap.all_columns"].eq(False) & non_cop.isna().any(axis=1)
    record("NaN outside real gaps (excl. COP-when-off)",
           int(partial_non_cop.sum()), len(values), 0.01,
           "殘餘多為中斷邊界與被清掉的無效格,已各有旗標")

    # --- 逐機台的物理不變量 ---
    for m in machines:
        running = flags[f"{m}.is_run"]
        n_run = int(running.sum())
        for name, limit in limits.items():
            col = f"{m}.{name}"
            if col not in flags:
                continue
            record(f"{m}.{name}", int(flags[col].sum()), n_run, float(limit))

        # 停機時「可加總量」應為 0 或 NaN。
        # ⚠️ 規格 §7 原文是「所有欄位」,但溫度與壓力停機後仍回報殘留值
        #    (管內水溫、冷媒平衡壓力),那是物理正確的,納入檢查會 100% FAIL。
        #    範圍由 config 的 zero_when_off_roles 決定。
        off = ~running & flags[f"{m}.is_gap"].eq(False)
        cols = [f"{m}.{r}" for r in inv["zero_when_off_roles"]
                if f"{m}.{r}" in values.columns]
        if int(off.sum()) and cols:
            sub = values.loc[off, cols]
            nonzero = (sub.notna() & sub.ne(0)).any(axis=1)
            record(f"{m}: {inv['zero_when_off_roles']} are 0/NaN when off",
                   int(nonzero.sum()), int(off.sum()),
                   float(inv["max_nonzero_when_off_rate"]))

        # 停機時的流量零點漂移:只 WARN,不 FAIL(感測器特性,非資料缺陷)
        fcol = f"{m}.flow"
        if fcol in values.columns and int(off.sum()):
            offset = float(values.loc[off, fcol].median())
            if abs(offset) > float(inv["max_off_flow_offset"]):
                rep.warn(f"{m}.flow 停機時中位數 {offset:+.2f}(零點漂移),"
                         f"若後續要用流量做熱平衡需先扣掉此偏移")

    # --- n_running 為非負整數(廠級合併在階段 4,這裡先查旗標一致性) ---
    n_running = sum(flags[f"{m}.is_run"].astype(int) for m in machines)
    bad = int(((n_running < 0) | (n_running != n_running.round())).sum())
    record("n_running is a non-negative integer", bad, len(values), 0.0)

    return rows


def format_table(rows: list[dict]) -> str:
    out = [f"{'invariant':<52} {'viol':>9} {'scope':>9} {'rate':>9} {'limit':>8}  result"]
    for r in rows:
        out.append(
            f"{r['invariant']:<52} {r['violations']:>9,} {r['scope']:>9,} "
            f"{r['rate']:>8.4%} {r['limit']:>7.2%}  {'PASS' if r['pass'] else 'FAIL'}"
        )
    return "\n".join(out)
