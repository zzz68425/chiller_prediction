"""前處理階段 2(§15):align + params。

對應規格:資料前處理開發規格_可重複套用版.md

回報:推導的間隔、容差、運轉門檻;對齊後 NaN 數與分布。
產出:data/raw_{interval}.parquet(對齊後全欄位,旗標於階段 3 追加)
      artifacts/derived_params.json
用法: python -m scripts.p2_align_params
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.preprocess.align import (align_all, build_grid, contiguous_runs,
                                  find_gaps, infer_intervals)
from src.preprocess.common import Report, load_config, resolve, tee_output
from src.preprocess.discover import check_completeness, discover
from src.preprocess.load import load_all
from src.preprocess.params import (DerivedParams, SteadyParams,
                                   infer_run_threshold, infer_steady_thresholds,
                                   steps_for)


def fmt_interval(td: pd.Timedelta) -> str:
    """把 Timedelta 轉成檔名用的字串。檔名中的 interval 必須動態產生(§12)。"""
    s = int(td.total_seconds())
    if s % 3600 == 0:
        return f"{s // 3600}h"
    if s % 60 == 0:
        return f"{s // 60}min"
    return f"{s}s"


def _run() -> None:
    cfg = load_config()
    rep = Report()

    inv = discover(resolve(cfg, "raw_dir"), cfg)
    comp = check_completeness(inv, cfg)
    if not comp.ok:
        rep.fail(f"point completeness failed: {comp}")
        rep.raise_if_failed("discover")
    print(f"machines = {inv.machines}, {len(inv.points)} points")
    print("\nloading ...")
    series, _ = load_all(inv, cfg, verbose=False)

    # ---------------- 1. 取樣間隔推導 ----------------
    interval, infos = infer_intervals(series, cfg)
    print(f"\n1) sampling interval inference (per point)")
    print(f"{'key':<16} {'mode_s':>7} {'median_s':>9} {'ratio':>7}  {'diffs':>9}")
    for i in infos:
        print(f"{i.key:<16} {i.mode_s:>7.0f} {i.median_s:>9.1f} {i.ratio:>7.3f}  "
              f"{i.n_diffs:>9,}")
    distinct = sorted({i.interval for i in infos})
    print(f"\n   -> plant interval = {interval}  ({fmt_interval(interval)})")
    if len(distinct) > 1:
        rep.warn(f"points disagree on sampling interval: {distinct} "
                 f"-> 後續所有時間相關參數以眾數 {interval} 為準")

    tolerance = interval * float(cfg["align"]["grid_tolerance_intervals"])
    print(f"   -> grid tolerance = {tolerance} "
          f"({cfg['align']['grid_tolerance_intervals']}x interval)")

    # 時間戳漂移的量化:相鄰時間差不等於名目間隔的比例。
    # 秒數偏移在 212 天內會繞完 0-59 一圈以上,看 min/max 沒有意義,要看逐筆差值分布。
    probe = pd.DatetimeIndex(series[next(iter(series))].index)
    d = pd.Series(probe).diff().dt.total_seconds().dropna()
    vc = d.value_counts().sort_index()
    nominal = interval.total_seconds()
    print(f"   -> timestamp drift: {(d != nominal).mean():.2%} of intervals differ "
          f"from the nominal {nominal:.0f}s")
    print(f"      diff distribution (top 5): "
          f"{ {int(k): int(v) for k, v in vc.nlargest(5).items()} }")
    print(f"      second-of-minute walks {probe.second[0]} -> {probe.second[-1]} "
          f"(wraps around; this is exactly why resample() would misbucket)")

    # ---------------- 2. 網格對齊 ----------------
    grid = build_grid(series, interval)
    df = align_all(series, grid, tolerance)
    print(f"\n2) grid alignment: {len(grid):,} steps "
          f"[{grid[0]} .. {grid[-1]}]")

    nan_cnt = df.isna().sum()
    print(f"{'key':<16} {'NaN':>8} {'NaN %':>8}")
    for k, n in nan_cnt.items():
        print(f"{k:<16} {n:>8,} {n / len(df):>8.4%}")
    print(f"{'ALL columns NaN':<16} {int(df.isna().all(axis=1).sum()):>8,}")

    # 容差敏感度:證明 1× 間隔是對的,而不是隨便挑的(§3.3)
    print("\n   tolerance sensitivity (remaining NaN across all columns):")
    probe_key = f"{inv.machines[0]}.{cfg['params']['run_threshold']['source_role']}"
    for mult in (0.25, 0.5, 0.75, 1.0):
        tol = interval * mult
        n = int(series[probe_key].reindex(grid, method="nearest",
                                          tolerance=tol).isna().sum())
        mark = "  <- selected" if mult == 1.0 else ""
        print(f"     {mult:>5.2f}x interval -> {n:>9,} NaN in {probe_key}{mark}")

    # ---------------- 3. 真實中斷 ----------------
    gaps = find_gaps(df, min_steps=int(cfg["align"]["gap_min_steps"]))
    total_gap = sum(g.n_steps for g in gaps)
    print(f"\n3) real communication gaps (all columns NaN simultaneously): "
          f"{len(gaps)} segments, {total_gap:,} steps "
          f"({total_gap / len(df):.4%} of record)")
    for g in sorted(gaps, key=lambda x: -x.n_steps)[:10]:
        print(f"     {g.start} .. {g.end}  {g.n_steps:,} steps "
              f"({g.n_steps * interval.total_seconds() / 60:.0f} min)")

    # §7 不變量:對齊後的 NaN 應只出現在真實中斷區段(連續且各點位一致)
    isolated = df.isna().any(axis=1) & ~df.isna().all(axis=1)
    n_iso = int(isolated.sum())
    if n_iso:
        runs = contiguous_runs(isolated.to_numpy())
        sub = df.loc[isolated]
        cols = sub.columns[sub.isna().any(axis=0)].tolist()
        edge = sum(1 for a, b in runs if a < 5 or b > len(df) - 6)
        rep.warn(f"{n_iso:,} steps ({n_iso / len(df):.4%}) have partial NaN in "
                 f"{len(runs)} runs ({edge} at the record edges); affected columns: "
                 f"{cols} -> BTU/PCD 點位比 CH 點位晚一個取樣週期起算,屬邊緣效應")
        for a, b in runs[:5]:
            miss = df.columns[df.iloc[a:b + 1].isna().any(axis=0)].tolist()
            print(f"     {df.index[a]} .. {df.index[b]}  missing: {miss}")

    # ---------------- 4. 運轉門檻 ----------------
    print("\n4) run threshold inference (max-gap method)")
    role = cfg["params"]["run_threshold"]["source_role"]
    thresholds = {}
    print(f"{'machine':<10} {'gap_low':>9} {'gap_high':>9} {'width':>8} "
          f"{'max':>8} {'frac':>7} {'threshold':>10} {'run rate':>9}")
    for m in inv.machines:
        rt = infer_run_threshold(df[f"{m}.{role}"], cfg, m)
        thresholds[m] = rt
        run_rate = float((df[f"{m}.{role}"] > rt.threshold).mean())
        print(f"{m:<10} {rt.gap_low:>9.2f} {rt.gap_high:>9.2f} {rt.gap_width:>8.2f} "
              f"{rt.value_max:>8.1f} {rt.gap_fraction:>7.1%} {rt.threshold:>10.3f} "
              f"{run_rate:>9.2%}")

    # ---------------- 5. 其他推導參數 ----------------
    pcfg = cfg["params"]
    interp_limit = steps_for(pcfg["interp_limit_window"], interval)
    transient = steps_for(pcfg["transient_window"], interval)
    steady_w = steps_for(pcfg["steady"]["window"], interval)
    q = float(pcfg["steady"]["quantile"])

    # §4.2 同時輸出絕對門檻供人工檢視;運轉中 vs 全期間兩版對照
    run_mask = {m: df[f"{m}.{role}"] > thresholds[m].threshold for m in inv.machines}
    abs_thr, abs_thr_all = infer_steady_thresholds(
        df, inv.machines, run_mask, steady_w, q, list(pcfg["steady"]["roles"]))
    print(f"\n5) other derived parameters")
    print(f"   interp limit   : {interp_limit} steps ({pcfg['interp_limit_window']})")
    print(f"   transient      : {transient} steps ({pcfg['transient_window']})")
    print(f"   steady window  : {steady_w} steps ({pcfg['steady']['window']}), q={q}")
    print(f"   steady absolute thresholds (rolling-std at q={q}):")
    print(f"     {'column':<18} {'running-only':>13} {'whole record':>13}")
    for k in abs_thr:
        print(f"     {k:<18} {abs_thr[k]:>13.4f} {abs_thr_all[k]:>13.4f}")
        if abs_thr_all[k] == 0 and abs_thr[k] > 0:
            rep.warn(f"{k}: 全期間百分位門檻為 0(停機時滾動標準差恆為 0,且該機運轉率偏低)"
                     f" -> 穩態百分位必須只在運轉中取樣,否則判定全滅")

    derived = DerivedParams(
        interval_s=interval.total_seconds(),
        tolerance_s=tolerance.total_seconds(),
        grid_start=str(grid[0]), grid_end=str(grid[-1]), n_grid=len(grid),
        interp_limit_steps=interp_limit,
        run_thresholds=thresholds,
        steady=SteadyParams(window_steps=steady_w, quantile=q,
                            roles=list(pcfg["steady"]["roles"]),
                            absolute_thresholds=abs_thr,
                            absolute_thresholds_whole_record=abs_thr_all),
        transient_steps=transient,
    )

    # ---------------- 6. 輸出 ----------------
    art = resolve(cfg, "artifacts_dir")
    art.mkdir(parents=True, exist_ok=True)
    pj = art / "derived_params.json"
    pj.write_text(json.dumps(derived.to_json_dict(), indent=2, ensure_ascii=False),
                  encoding="utf-8")

    data_dir = resolve(cfg, "data_dir")
    data_dir.mkdir(parents=True, exist_ok=True)
    out = data_dir / f"raw_{fmt_interval(interval)}.parquet"
    df.index.name = "timestamp"
    df.to_parquet(out, engine="pyarrow", compression="zstd")

    print(f"\n6) written")
    print(f"   {pj}")
    print(f"   {out}  ({out.stat().st_size / 1e6:.1f} MB, "
          f"{df.shape[0]:,} x {df.shape[1]})")
    print(f"\nstage 2 result: {rep.summary()}")


def main() -> None:
    with tee_output(load_config(), "p2_align_params"):
        _run()


if __name__ == "__main__":
    main()
