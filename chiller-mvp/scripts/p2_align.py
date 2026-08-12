"""P2：載入真實 CSV 並對齊共同時間網格。

只做 SPEC.md 第 3–4 章允許的處理：排序、去重、nearest 網格對齊與中斷統計。
不推導運轉／穩態門檻，不內插，也不改寫量測值。
"""

from __future__ import annotations

import pandas as pd

from src.preprocess.align import align_all, build_grid, find_gaps, infer_intervals
from src.preprocess.common import (
    Report,
    load_config,
    resolve,
    tee_output,
    write_json_atomic,
    write_parquet_atomic,
)
from src.preprocess.discover import check_completeness, discover
from src.preprocess.load import load_all


def format_interval(interval: pd.Timedelta) -> str:
    """把資料推導出的間隔轉成檔名片段。"""
    seconds = int(interval.total_seconds())
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    if seconds % 60 == 0:
        return f"{seconds // 60}min"
    return f"{seconds}s"


def _run() -> None:
    cfg = load_config()
    rep = Report()
    raw_dir = resolve(cfg, "raw_dir")

    inventory = discover(raw_dir, cfg)
    completeness = check_completeness(inventory, cfg)
    for machine, missing in completeness.missing_required.items():
        rep.fail(f"{machine} 缺少必要點位：{missing}")
    for machine, missing in completeness.missing_optional.items():
        rep.warn(f"{machine} 缺少選配點位：{missing}")
    if completeness.missing_global:
        rep.fail(f"缺少全場必要點位：{completeness.missing_global}")
    for key, tags in completeness.duplicated.items():
        rep.fail(f"{key} 對應多個點位目錄：{tags}")
    rep.raise_if_failed("P2 discovery")

    print(f"1) loading {len(inventory.points)} points from {raw_dir}")
    series, stats = load_all(inventory, cfg, verbose=False)
    print(f"   machines: {inventory.machines}")
    print(f"   source files: {sum(s.n_files for s in stats):,}")
    print(f"   source rows : {sum(s.n_rows_raw for s in stats):,}")

    interval, interval_infos = infer_intervals(series, cfg)
    tolerance = interval * float(cfg["align"]["grid_tolerance_intervals"])
    grid = build_grid(series, interval)
    print("\n2) inferred time grid")
    print(f"   interval : {interval}")
    print(f"   tolerance: {tolerance}")
    print(f"   range    : {grid[0]} .. {grid[-1]}")
    print(f"   rows     : {len(grid):,}")

    distinct = sorted({float(info.mode_s) for info in interval_infos})
    if len(distinct) > 1:
        rep.warn(f"點位推導出多種取樣間隔：{distinct} 秒；採整體眾數 {interval}")

    aligned = align_all(series, grid, tolerance)
    aligned.index.name = "timestamp"
    if not aligned.index.is_monotonic_increasing or not aligned.index.is_unique:
        rep.fail("對齊後 timestamp 必須單調遞增且唯一")

    all_nan = aligned.isna().all(axis=1)
    partial_nan = aligned.isna().any(axis=1) & ~all_nan
    gaps = find_gaps(aligned, min_steps=int(cfg["align"]["gap_min_steps"]))

    print("\n3) alignment result")
    print(f"   shape               : {aligned.shape[0]:,} x {aligned.shape[1]}")
    print(f"   missing cells       : {int(aligned.isna().sum().sum()):,}")
    print(f"   all-column gaps     : {int(all_nan.sum()):,} rows in {len(gaps)} segments")
    print(f"   partial-missing rows: {int(partial_nan.sum()):,}")
    for gap in gaps:
        print(f"     {gap.start} .. {gap.end} ({gap.n_steps} steps)")

    suffix = format_interval(interval)
    expected_name = f"raw_{suffix}.parquet"
    configured_name = str(cfg["output"]["aligned_file"])
    if configured_name != expected_name:
        rep.fail(
            f"output.aligned_file={configured_name!r} 與資料推導的 {expected_name!r} 不一致"
        )
    rep.raise_if_failed("P2 output contract")

    data_path = resolve(cfg, "data_dir") / configured_name
    report_path = resolve(cfg, "artifacts_dir") / cfg["output"]["alignment_report"]
    report = {
        "source": {
            "raw_dir": str(raw_dir),
            "machines": inventory.machines,
            "points": len(inventory.points),
            "files": sum(s.n_files for s in stats),
            "rows_raw": sum(s.n_rows_raw for s in stats),
        },
        "interval_s": interval.total_seconds(),
        "tolerance_s": tolerance.total_seconds(),
        "grid": {"start": str(grid[0]), "end": str(grid[-1]), "rows": len(grid)},
        "output": {"file": configured_name, "shape": list(aligned.shape)},
        "missing": {
            "cells": int(aligned.isna().sum().sum()),
            "all_columns_rows": int(all_nan.sum()),
            "partial_rows": int(partial_nan.sum()),
            "by_column": {k: int(v) for k, v in aligned.isna().sum().items()},
        },
        "gaps": [
            {"start": str(g.start), "end": str(g.end), "steps": g.n_steps}
            for g in gaps
        ],
        "warnings": rep.warns,
    }
    write_parquet_atomic(aligned, data_path)
    write_json_atomic(report, report_path)

    print("\n4) written")
    print(f"   {data_path} ({data_path.stat().st_size / 1024**2:.2f} MiB)")
    print(f"   {report_path}")
    print(f"\nP2 result: {rep.summary()}")


def main() -> None:
    with tee_output(load_config(), "p2_align"):
        _run()


if __name__ == "__main__":
    main()
