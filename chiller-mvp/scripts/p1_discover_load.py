"""P1：盤點真實 CSV、辨識點位並驗證可載入性。

現行依據：SPEC.md 第 2–3 章。

回報:發現的機台、點位、各點位筆數、未識別的 TagName。
用法: python -m scripts.p1_discover_load
"""

from __future__ import annotations

import pandas as pd

from src.preprocess.common import Report, load_config, resolve, tee_output
from src.preprocess.discover import check_completeness, discover
from src.preprocess.load import load_all


def _run() -> None:
    cfg = load_config()
    raw_dir = resolve(cfg, "raw_dir")
    prefix = cfg["discovery"]["tag_dir_prefix"]
    rep = Report()

    print(f"raw dir: {raw_dir}")
    inv = discover(raw_dir, cfg)

    # ---------------- 1. 發現結果 ----------------
    print(f"\n1) discovered {len(inv.points)} point directories, "
          f"machines = {inv.machines}")
    print(f"{'machine':<10} {'role':<12} {'files':>5}  tag")
    for p in inv.points:
        print(f"{(p.machine or '-'):<10} {p.role:<12} {len(p.files):>5}  "
              f"{p.short_tag(prefix)}")

    if inv.unmatched:
        # 未識別的 TagName 一律 WARN 並列出，避免漏掉新點位。
        for tag, d in inv.unmatched:
            rep.warn(f"unrecognised TagName: {tag}  ({d})")
    else:
        print("\n  all tag directories matched a known point pattern")
    for d in inv.empty_dirs:
        rep.warn(f"tag directory contains no CSV: {d}")

    # ---------------- 2. 完整性 ----------------
    comp = check_completeness(inv, cfg)
    print("\n2) point completeness")
    for m in inv.machines:
        present = sorted(inv.roles_present(m))
        print(f"   {m}: {len(present)} points -> {present}")
    print(f"   global: {sorted(inv.globals())}")

    for m, miss in comp.missing_required.items():
        rep.fail(f"{m} missing REQUIRED points: {miss}")
    for m, miss in comp.missing_optional.items():
        rep.warn(f"{m} missing optional points: {miss}")
    if comp.missing_global:
        rep.fail(f"missing REQUIRED global points: {comp.missing_global}")
    for k, tags in comp.duplicated.items():
        rep.fail(f"point {k} maps to multiple tag directories: {tags}")

    rep.raise_if_failed("discover")

    # ---------------- 3. 載入 ----------------
    print("\n3) loading CSV files")
    series, stats = load_all(inv, cfg)

    rows = []
    for st in stats:
        span = (st.t_end - st.t_start) if st.t_start is not None else None
        rows.append({
            "key": st.key, "files": st.n_files, "rows_raw": st.n_rows_raw,
            "bad_dt": st.n_bad_datetime, "bad_val": st.n_bad_value,
            "dup_ts": st.n_duplicate_ts, "rows_final": st.n_rows_final,
            "start": st.t_start, "end": st.t_end,
            "span_days": round(span.total_seconds() / 86400, 1) if span else None,
            "nunique": st.n_unique_values,
            "min": st.value_min, "max": st.value_max,
        })
    tbl = pd.DataFrame(rows).set_index("key")
    with pd.option_context("display.width", 220, "display.max_columns", 30,
                           "display.float_format", lambda v: f"{v:,.4g}"):
        print("\n" + tbl.to_string())

    for st in stats:
        if st.n_bad_datetime:
            rep.warn(f"{st.key}: {st.n_bad_datetime} unparseable timestamps dropped")
        if st.n_bad_value:
            rep.warn(f"{st.key}: {st.n_bad_value} non-numeric values coerced to NaN")
        if st.n_duplicate_ts:
            rep.warn(f"{st.key}: {st.n_duplicate_ts} duplicate timestamps "
                     f"({st.n_duplicate_ts / max(st.n_rows_raw, 1):.3%}) dropped, "
                     f"keeping '{cfg['csv']['duplicate_policy']}'")
        if st.tag_mismatch:
            rep.warn(f"{st.key}: CSV TagName differs from directory: {st.tag_mismatch}")

    # 各點位的時間範圍是否一致(不同步會影響後續對齊)
    starts, ends = tbl["start"].dropna(), tbl["end"].dropna()
    print(f"\n4) coverage: {starts.min()} .. {ends.max()}")
    print(f"   start spread {(starts.max() - starts.min())}, "
          f"end spread {(ends.max() - ends.min())}")
    print(f"   rows per point: min {tbl.rows_final.min():,}  "
          f"median {int(tbl.rows_final.median()):,}  max {tbl.rows_final.max():,}")

    print(f"\nstage 1 result: {rep.summary()}")


def main() -> None:
    with tee_output(load_config(), "p1_discover_load"):
        _run()


if __name__ == "__main__":
    main()
