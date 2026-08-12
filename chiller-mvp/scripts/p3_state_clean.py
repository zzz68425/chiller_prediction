"""前處理階段 3(§15):state + clean。

對應規格:資料前處理開發規格_可重複套用版.md

回報:運轉率、啟停次數、各清洗規則命中率,並對照 §7 不變量清單。
產出:data/p3/clean_{interval}.parquet  值層(移入 p3/ 子目錄:P4 相關性分析
                                       明令不使用清洗版,內插的合成值會人為提高相關係數)
      data/flags_{interval}.parquet    旗標層
      artifacts/quality_report.json
用法: python -m scripts.p3_state_clean
"""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from src.preprocess.clean import clean_and_flag
from src.preprocess.common import Report, load_config, resolve, tee_output
from src.preprocess.discover import discover
from src.preprocess.invariants import check_all, format_table


def _run() -> None:
    cfg = load_config()
    c = cfg["clean"]
    rep = Report()
    data_dir, art_dir = resolve(cfg, "data_dir"), resolve(cfg, "artifacts_dir")

    src = data_dir / c["input_file"]
    params_path = art_dir / "derived_params.json"
    for p in (src, params_path):
        if not p.is_file():
            raise FileNotFoundError(f"找不到 {p};請先執行 python -m scripts.p2_align_params")

    machines = discover(resolve(cfg, "raw_dir"), cfg).machines
    derived = json.loads(params_path.read_text(encoding="utf-8"))
    raw = pd.read_parquet(src)
    print(f"input    : {src.name}  {raw.shape[0]:,} x {raw.shape[1]}")
    print(f"machines : {machines}")

    result = clean_and_flag(raw, machines, derived, cfg)
    values, flags, rpt = result.values, result.flags, result.report

    # ---------------- 1. 值層清洗 ----------------
    v = rpt["validity"]
    print(f"\n1) cell-level validity (值層:只清「該讀值本身不可能成立」的格子)")
    print(f"   non-finite cells           : {v['nonfinite_cells']:,}")
    print(f"   sentinel  |x|>1e12         : {v['sentinel_cells']:,}")
    print(f"   temperature written as 0.0 : {sum(v['zero_temperature_cells'].values()):,}"
          f"  {v['zero_temperature_cells']}")
    print(f"   all-zero rows              : {v['all_zero_rows']:,}")
    print(f"   thermal_kw <= 0 running    : {sum(v['nonpositive_thermal_cells'].values()):,}"
          f"  {v['nonpositive_thermal_cells']}")
    print(f"   cop out of [{cfg['clean']['cop_min']}, {cfg['clean']['cop_max']}] "
          f"running : {sum(v['cop_out_of_range_cells'].values()):,}")
    print(f"   cop undefined when off     : {sum(v['cop_undefined_when_off_cells'].values()):,}")
    print(f"   gap-guard extra cells      : {v['gap_guard_extra_cells']:,}")
    print(f"   TOTAL invalid cells        : {v['invalid_cells_total']:,} "
          f"({v['invalid_cells_total'] / (raw.shape[0] * raw.shape[1]):.3%} of all cells)")

    # ---------------- 2. 補值 ----------------
    im = rpt["imputation"]
    print(f"\n2) imputation (only complete interior gaps <= {im['max_steps']} steps, "
          f"both anchors valid)")
    print(f"   imputed cells : {im['cells']:,} in {im['rows_any']:,} rows "
          f"({im['rows_any'] / len(raw):.4%})")
    print(f"   by column     : {im['cells_by_column']}")
    print(f"   real gaps preserved: {int(flags['gap.all_columns'].sum()):,} steps "
          f"still flagged (旗標在清洗前記錄,補值不會抹掉紀錄)")

    # ---------------- 3. 狀態與規則命中率 ----------------
    print("\n3) state & consistency rules")
    for m in machines:
        r = rpt["machines"][m]
        print(f"   {m}: run={r['running_rows']:,} ({r['running_rate']:.2%})  "
              f"gap={r['gap_rows']:,}  transitions={r['transitions']}  "
              f"transient={r['transient_rows']:,}")
        print(f"       steady={r['steady_rows']:,} "
              f"({r['steady_rate_of_running']:.1%} of running)  "
              f"analysis_ready={r['analysis_ready_rows']:,} ({r['analysis_ready_rate']:.2%})")
        for name, d in r["consistency"].items():
            rate = d.get("violation_rate")
            print(f"       {name:<18} {d['n_violated']:>7,} violations  "
                  f"{'-' if rate is None else f'{rate:.4%}'}   ({d['rule']})")

    # ---------------- 4. §7 不變量 ----------------
    print("\n4) §7 invariants (violation => FAIL, abort)")
    rows = check_all(values, flags, machines, derived, cfg, rep)
    print(format_table(rows))
    rpt["invariants"] = rows

    # ---------------- 5. 輸出 ----------------
    suffix = c["input_file"].replace("raw_", "").replace(".parquet", "")
    vdir = data_dir / c.get("values_subdir", "")
    vdir.mkdir(parents=True, exist_ok=True)
    vpath = vdir / f"clean_{suffix}.parquet"
    fpath = data_dir / f"flags_{suffix}.parquet"
    rpath = art_dir / c["report_file"]
    values.to_parquet(vpath, engine="pyarrow", compression="zstd")
    flags.to_parquet(fpath, engine="pyarrow", compression="zstd")
    rpt["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    rpath.write_text(json.dumps(rpt, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n5) written")
    print(f"   {vpath.name:<24} {values.shape[0]:,} x {values.shape[1]}  "
          f"({vpath.stat().st_size / 1e6:.1f} MB)  值層")
    print(f"   {fpath.name:<24} {flags.shape[0]:,} x {flags.shape[1]}  "
          f"({fpath.stat().st_size / 1e6:.1f} MB)  旗標層")
    print(f"   {rpath.name}")

    print(f"\nstage 3 result: {rep.summary()}")
    rep.raise_if_failed("state+clean")


def main() -> None:
    with tee_output(load_config(), "p3_state_clean"):
        _run()


if __name__ == "__main__":
    main()
