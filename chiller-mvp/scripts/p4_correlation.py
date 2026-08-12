"""P4 相關性分析。

對應規格:P4_相關性分析開發規格_最終版.md

第 1 段(prepare):篩選漏斗、廠級合併、各頻率降頻、不完整桶診斷。
第 2 段(basic)  :Pearson / Spearman 矩陣、差異大的配對。
第 3 段(lag)    :落後相關掃描(區段內配對)。
第 4 段(partial):偏相關 + 分箱交叉驗證。
用法: python -m scripts.p4_correlation
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.basic import (check_matrix_invariants, corr_matrices,
                                divergent_pairs, pair_table)
from src.analysis.figures import (clustermap, heatmap, lag_curves,
                                  partial_vs_raw, r_vs_timescale)
from src.analysis.lag import (check_lag0_matches, combine_optimal,
                              scan_populations)
from src.analysis.partial import (cross_validate, partial_matrix,
                                  partial_table)
from src.analysis.prepare import (COMPLETENESS_COL, MACHINE_COL, N_SAMPLES_COL,
                                  PlantFrame, build_plant_series,
                                  diagnose_buckets, downsample)
from src.preprocess.common import (PROJECT_ROOT, Report, load_config, resolve,
                                   tee_output)
from src.preprocess.discover import discover

CONFIG_PATH = PROJECT_ROOT / "config" / "analysis.yaml"

# §11 不變量:P4 的原始碼中不得出現 P3 產物的檔名字樣。
# 比「未讀取該檔」更嚴 —— 能擋掉「把路徑組在 config 裡再讀進來」這種間接引用。
# 字樣以拼接方式定義,否則這一行自己就會被掃到。
_FORBIDDEN_TOKENS = ("clea" + "n_", "flag" + "s_")


def check_isolation(rep: Report) -> None:
    """只掃字串與識別字,不掃註解與 docstring。

    註解不會讀檔案,把它們納入會讓「說明這條規則」本身觸發違反(第一版就踩到了)。
    用 tokenize 而非逐行 substring,才不會被 `#` 出現在字串裡誤導。
    """
    import io
    import tokenize

    targets = [Path(__file__)] + sorted((PROJECT_ROOT / "src" / "analysis").glob("*.py"))
    scanned = 0
    for f in targets:
        text = f.read_text(encoding="utf-8")
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type not in (tokenize.STRING, tokenize.NAME):
                continue
            if tok.type == tokenize.STRING and tok.line.strip().startswith(('"""', "'''")):
                continue                                   # docstring
            for bad in _FORBIDDEN_TOKENS:
                if bad in tok.string:
                    rep.fail(f"{f.name}:{tok.start[0]} 出現禁用字樣 "
                             f"'{bad}' -> P4 只能讀 raw")
        scanned += 1
    print(f"   scanned {scanned} P4 source files (strings + identifiers only): "
          f"{'PASS' if not rep.fails else 'VIOLATION'}")


def _fmt(n) -> str:
    return f"{n:,}"


def _run() -> None:
    cfg = load_config(CONFIG_PATH)
    rep = Report()
    data_dir = resolve(cfg, "data_dir")
    variables = list(cfg["variables"]["primary"])

    print("0) isolation check")
    check_isolation(rep)
    rep.raise_if_failed("isolation")

    src = data_dir / cfg["input_file"]
    raw = pd.read_parquet(src)
    machines = discover(resolve(cfg, "raw_dir"), load_config()).machines
    print(f"\ninput    : {src.name}  {raw.shape[0]:,} x {raw.shape[1]}")
    print(f"machines : {machines}")
    print(f"variables: {len(variables)} -> {variables}"
          f"   ({len(variables) * (len(variables) - 1) // 2} pairs)")

    # ---------------- 1. 廠級合併與篩選漏斗 ----------------
    plant, funnel = build_plant_series(raw, machines, variables, cfg, rep)
    rep.raise_if_failed("build_plant_series")

    n = funnel["raw_rows"]
    print("\n1) filtering funnel (structural criteria only)")
    print(f"   {'step':<44} {'rows':>10} {'removed':>9} {'% of raw':>9}")
    print(f"   {'raw_1min rows':<44} {_fmt(n):>10} {'-':>9} {'100.00%':>9}")
    for m in machines:
        r, o, na = funnel[f"running_{m}"], funnel[f"off_{m}"], funnel[f"nan_{m}"]
        ok = "OK" if r + o + na == n else "MISMATCH"
        print(f"   {f'{m}: elec_kw > 0':<44} {_fmt(r):>10} {'-':>9} {r / n:>9.2%}")
        print(f"   {f'  + off (== 0) {o:,} + NaN {na:,}':<44} {_fmt(r + o + na):>10} "
              f"{'-':>9}  conservation {ok}")
    rm = funnel["no_machine_running"]
    print(f"   {'no machine running (removed)':<44} {'-':>10} {_fmt(rm):>9} {rm / n:>9.2%}")
    print(f"   {'merged usable rows':<44} {_fmt(funnel['merged_usable_rows']):>10} "
          f"{'-':>9} {funnel['merged_usable_rows'] / n:>9.2%}")
    print(f"   {'structurally invalid cells (sentinel/inf)':<44} "
          f"{'-':>10} {_fmt(funnel['structurally_invalid_cells']):>9}")
    print(f"   {'  of which real comm gaps (all-NaN rows)':<44} "
          f"{'-':>10} {_fmt(funnel['real_gap_rows']):>9}")

    print("\n   per-machine usable rows in merged series:")
    vc = plant[MACHINE_COL].value_counts()
    for m in machines:
        print(f"     {m}: {_fmt(int(vc.get(m, 0)))}")

    # 缺值分布(pairwise dropna 會用到,不補值)
    usable = plant[plant[MACHINE_COL].notna()]
    print(f"\n   missing cells per variable (of {_fmt(len(usable))} usable rows):")
    miss = usable[variables].isna().sum()
    for v in variables:
        print(f"     {v:<12} {_fmt(int(miss[v])):>8}  {miss[v] / len(usable):>7.4%}")

    # ---------------- 2. 各頻率降頻 ----------------
    print("\n2) resampling scan")
    frames: dict[str, PlantFrame] = {}
    print(f"   {'freq':<8} {'expected/bucket':>16} {'rows':>10} {'dropped':>9} "
          f"{'CH per machine':>28}")
    for freq in cfg["resample"]["scan"]:
        pf = downsample(plant, freq, variables, machines, cfg)
        frames[freq] = pf
        per = pf.data[MACHINE_COL].value_counts().to_dict()
        marker = "  <- primary" if freq == cfg["resample"]["primary"] else ""
        print(f"   {freq:<8} {pf.expected_per_bucket:>16} {_fmt(len(pf.data)):>10} "
              f"{_fmt(pf.dropped_incomplete):>9} {str(per):>28}{marker}")

    primary = frames[cfg["resample"]["primary"]]
    dup = int(primary.data.index.duplicated().sum())
    print(f"\n   primary({primary.freq}): {len(primary.data):,} rows, "
          f"{dup} duplicated timestamps (機台切換桶被拆成兩列)")
    print(f"   unique-index version for time-series methods: "
          f"{len(primary.unique_index):,} rows")

    # ---------------- 3. 不完整桶診斷 ----------------
    print("\n3) incomplete buckets at primary frequency "
          f"({primary.freq}, expected {primary.expected_per_bucket}/bucket)")
    diag = diagnose_buckets(raw, plant, primary, primary.freq,
                            float(cfg["filter"]["min_completeness"]))
    if diag.empty:
        print("   none")
    else:
        print(diag.to_string(index=False))
        print(f"\n   cause breakdown: {diag['cause'].value_counts().to_dict()}")
        print(f"   dropped by completeness < {cfg['filter']['min_completeness']}: "
              f"{primary.dropped_incomplete}")

    tables = resolve(cfg, "outputs_dir") / "tables"
    figures = resolve(cfg, "outputs_dir") / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([funnel]).T.rename(columns={0: "value"}).to_csv(tables / "funnel.csv")
    if not diag.empty:
        diag.to_csv(tables / "incomplete_buckets.csv", index=False)

    # ================= 第 2 段:basic =================
    print("\n4) Pearson / Spearman matrices (pairwise dropna, no imputation)")
    corr = {f: corr_matrices(pf.data, variables, f) for f, pf in frames.items()}
    for res in corr.values():
        check_matrix_invariants(res, rep)
    rep.raise_if_failed("corr matrices")
    print(f"   invariants (symmetry / diagonal=1 / r in [-1,1]) checked for "
          f"{len(corr)} frequencies: PASS")

    by_freq = pd.concat([pair_table(res, cfg) for res in corr.values()],
                        ignore_index=True)
    ptab = by_freq[by_freq.freq == primary.freq].reset_index(drop=True)

    print(f"\n   primary {primary.freq}: {len(ptab)} pairs ranked by |Spearman|")
    print(f"   {'pair':<26} {'n':>7} {'pearson':>9} {'spearman':>9} "
          f"{'diff':>7} {'sign':>5}  strength")
    for _, r in ptab.iterrows():
        print(f"   {r.var_x + '~' + r.var_y:<26} {r.n:>7,} {r.pearson_r:>9.3f} "
              f"{r.spearman_r:>9.3f} {r.abs_diff:>7.3f} {r['sign']:>5}  "
              f"{r.strength_spearman}")

    print(f"\n   strength breakdown: "
          f"{ptab.strength_spearman.value_counts().to_dict()}")
    print(f"   neutral (|r| < {cfg['verdict']['negligible_abs']}): "
          f"{int((ptab['sign'] == '~').sum())} pairs -> 不敘述方向")

    # §11 參考值比對:WARN 級,不是驗收標準 —— 新資料數值本來就會不同
    ref = cfg.get("reference") or {}
    if ref:
        rf, tol = ref["freq"], float(ref["tolerance"])
        rtab = by_freq[by_freq.freq == rf]
        print(f"\n   reference check @ {rf} (WARN only, tolerance {tol})")
        for pair, expected in ref["pearson"].items():
            x, y = pair.split("~")
            hit = rtab[((rtab.var_x == x) & (rtab.var_y == y))
                       | ((rtab.var_x == y) & (rtab.var_y == x))]
            got = float(hit.pearson_r.iloc[0])
            mark = "ok" if abs(got - float(expected)) <= tol else "DEVIATES"
            line = f"     {pair:<22} spec {float(expected):>+7.3f}  got {got:>+7.3f}  {mark}"
            print(line)
            if mark != "ok":
                rep.warn(f"reference {pair}: spec {expected} vs got {got:.3f}")

    thr = float(cfg["correlation"]["divergence_threshold"])
    div = divergent_pairs(ptab, thr)
    print(f"\n5) pairs with |Spearman - Pearson| > {thr}  ({len(div)} of {len(ptab)})")
    if div.empty:
        print("   none")
    else:
        for _, r in div.iterrows():
            print(f"   {r.var_x + '~' + r.var_y:<26} pearson {r.pearson_r:>+7.3f}  "
                  f"spearman {r.spearman_r:>+7.3f}  diff {r.abs_diff:.3f}")

    # ================= 第 3 段:lag =================
    max_lag = int(cfg["correlation"]["lag_max_minutes"])
    print(f"\n6) lagged correlation scan (1min data, 0-{max_lag} min, "
          f"pairs formed only inside contiguous same-machine segments)")
    scans = scan_populations(plant, variables, max_lag, machines)
    policy = cfg["correlation"]["lag_population"]
    eps = float(cfg["correlation"]["lag_direction_eps"])
    opt, allpop = combine_optimal(scans, machines, policy, eps)
    base = scans["pooled_centered"]
    print(f"   segments: {base.n_segments}  "
          f"(longest {int(base.segment_lengths.iloc[0]):,} min, "
          f"shortest {int(base.segment_lengths.iloc[-1]):,} min)")
    dev = check_lag0_matches(scans["pooled_raw"], corr["1min"].pearson,
                             variables, rep)
    print(f"   invariant: r at lag=0 == contemporaneous r  "
          f"(max deviation {dev:.2e}) PASS")
    print(f"   populations scanned: {list(scans)}   verdict policy: {policy}")

    print(f"\n   pairs ranked by gain ratio (top 12 of {len(opt)})")
    print(f"   {'pair':<24} {'pop':>6} {'r@lag0':>8} {'lag':>5} {'r@best':>8} "
          f"{'ratio':>6}  direction")
    for _, r in opt.head(12).iterrows():
        ratio = "inf" if not np.isfinite(r.gain_ratio) else f"{r.gain_ratio:.2f}"
        d = r.leader if r.direction_identifiable else "unidentifiable"
        print(f"   {r.var_x + '~' + r.var_y:<24} {r.population:>6} "
              f"{r.r_lag0:>+8.3f} {r.best_lag_min:>+5d} {r.lagged_r:>+8.3f} "
              f"{ratio:>6}  {d}")

    ratio_thr = float(cfg["verdict"]["lag_gain_ratio"])
    neg = float(cfg["verdict"]["negligible_abs"])
    min_abs = float(cfg["verdict"]["lag_hidden_min_abs"])
    hidden = opt[(opt.r_lag0.abs() < neg) & (opt.gain_ratio >= ratio_thr)
                 & (opt.lagged_r.abs() >= min_abs)]
    print(f"\n   lag_hidden candidates (|r@lag0| < {neg}, gain ratio >= "
          f"{ratio_thr}, |r@best| >= {min_abs}): {len(hidden)}")
    for _, r in hidden.iterrows():
        print(f"     {r.var_x + '~' + r.var_y:<22} [{r.population}] "
              f"{r.r_lag0:>+7.3f} -> {r.lagged_r:>+7.3f} at {abs(r.best_lag_min)} min "
              f"({r.gain_ratio:.1f}x)  direction: "
              f"{r.leader if r.direction_identifiable else 'unidentifiable'}")
    print(f"\n   direction unidentifiable (both directions within {eps}): "
          f"{int((~opt.direction_identifiable).sum())} of {len(opt)}")

    opt.to_csv(tables / "lag_optimal.csv", index=False)
    allpop.to_csv(tables / "lag_optimal_all_populations.csv", index=False)
    scans[policy if policy in scans else "pooled_centered"].curves.to_csv(
        tables / "lag_curves.csv", index=False)
    scan = scans["CH4"] if "CH4" in scans else base

    # ---------------- 輸出 ----------------
    corr[primary.freq].pearson.to_csv(tables / "corr_pearson.csv")
    corr[primary.freq].spearman.to_csv(tables / "corr_spearman.csv")
    by_freq.to_csv(tables / "corr_pairs_by_freq.csv", index=False)
    div.to_csv(tables / "corr_divergent.csv", index=False)

    # ================= 第 4 段:partial =================
    covars = list(cfg["correlation"]["covariates"])
    print(f"\n7) partial correlation (pure numpy, controlling {covars})")
    ptab_partial = partial_table(primary.data, variables, covars,
                                 corr[primary.freq].pearson, cfg)
    ptab_partial = cross_validate(primary.data, ptab_partial, "cwrt", cfg)
    pmat = partial_matrix(primary.data, variables, covars)

    print(f"\n   biggest drops from raw to partial (top 12)")
    print(f"   {'pair':<24} {'raw':>7} {'partial':>8} {'binned':>8} {'drop':>7} {'agree':>6}  covars_used")
    for _, r in ptab_partial.head(12).iterrows():
        bv = "  n/a" if not np.isfinite(r.binned_r) else f"{r.binned_r:>+8.3f}"
        ag = "-" if r.agree is None else ("yes" if r.agree else "NO")
        print(f"   {r.var_x + '~' + r.var_y:<24} {r.raw_r:>+7.3f} "
              f"{r.partial_r:>+8.3f} {bv} {r.drop_abs:>+7.3f} {ag:>6}  {r.covars_used}")

    ind = ptab_partial[ptab_partial.indirect]
    print(f"\n   indirect candidates (raw |r| >= "
          f"{cfg['verdict']['negligible_abs']}, partial |r| < "
          f"{cfg['verdict']['indirect_partial_abs']}): {len(ind)}")
    for _, r in ind.iterrows():
        print(f"     {r.var_x + '~' + r.var_y:<22} {r.raw_r:>+7.3f} -> "
              f"{r.partial_r:>+7.3f}   透過共變量的間接效果")

    coll = ptab_partial[ptab_partial.collinear_with_covar]
    print(f"\n   near-collinear with a covariate (|r| >= "
          f"{cfg['correlation']['partial_collinearity_warn']}): {len(coll)} pairs")
    print(f"     {sorted(set(coll.var_x) | set(coll.var_y))} -> "
          f"這些配對的 partial_r 不可解讀為「沒有關係」")

    checked = ptab_partial[ptab_partial.agree.notna()]
    n_dis = int((~checked.agree.astype(bool)).sum())
    print(f"\n   cross-validation (partial vs binned-by-cwrt): "
          f"{len(checked) - n_dis}/{len(checked)} agree within 0.15")
    if n_dis:
        dis = checked[~checked.agree.astype(bool)]
        n_coll = int(dis.collinear_with_covar.sum())
        print(f"     {n_coll}/{n_dis} of the disagreements involve a variable "
              f"near-collinear with the covariate")
        for _, r in dis.iterrows():
            tag = " [collinear]" if r.collinear_with_covar else ""
            print(f"     DISAGREE {r.var_x + '~' + r.var_y:<20} "
                  f"partial {r.partial_r:>+7.3f} vs binned {r.binned_r:>+7.3f}"
                  f"{tag}")

    ptab_partial.to_csv(tables / "partial_corr.csv", index=False)
    pmat.to_csv(tables / "partial_matrix.csv")

    figs = [
        heatmap(corr[primary.freq].pearson,
                f"Pearson r ({primary.freq}, n={len(primary.data):,})",
                figures, "heatmap_pearson.png"),
        heatmap(corr[primary.freq].spearman,
                f"Spearman r ({primary.freq}, n={len(primary.data):,})",
                figures, "heatmap_spearman.png"),
        clustermap(corr[primary.freq].spearman,
                   f"Variable families (Spearman, {primary.freq})",
                   figures, "clustermap.png"),
        r_vs_timescale(by_freq, list(cfg["resample"]["scan"]), figures,
                       "r_vs_timescale.png"),
        lag_curves(scan.curves, opt, figures, "lag_correlation.png"),
        partial_vs_raw(ptab_partial, figures, "partial_vs_raw.png",
                       float(cfg["verdict"]["indirect_partial_abs"]),
                       float(cfg["verdict"]["negligible_abs"])),
    ]

    print("\n6) written")
    for f in [tables / "funnel.csv", tables / "incomplete_buckets.csv",
              tables / "corr_pearson.csv", tables / "corr_spearman.csv",
              tables / "corr_pairs_by_freq.csv", tables / "corr_divergent.csv",
              tables / "lag_optimal.csv", tables / "lag_curves.csv",
              tables / "partial_corr.csv", tables / "partial_matrix.csv"]:
        print(f"   {f.relative_to(PROJECT_ROOT)}")
    for f in figs:
        print(f"   {Path(f).relative_to(PROJECT_ROOT)}")

    print(f"\nP4 stages 1-4 result: {rep.summary()}")
    rep.raise_if_failed("partial")


def main() -> None:
    with tee_output(load_config(CONFIG_PATH), "p4_correlation"):
        _run()


if __name__ == "__main__":
    main()
