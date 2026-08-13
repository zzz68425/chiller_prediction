"""P4：完整 value 相關性分析、verdict、圖表與中文報告。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analysis.basic import (
    check_matrix_invariants,
    corr_matrices,
    divergent_pairs,
    pair_table,
)
from src.analysis.collinear import collinearity_diagnostics
from src.analysis.figures import (
    bootstrap_intervals,
    clustermap,
    heatmap,
    lag_curves,
    mi_vs_linear,
    partial_vs_raw,
    r_vs_timescale,
    verdict_counts,
)
from src.analysis.lag import check_lag0_matches, combine_optimal, scan_populations
from src.analysis.nonlinear import mutual_information_table
from src.analysis.partial import cross_validate, partial_matrix, partial_table
from src.analysis.prepare import MACHINE_COL, downsample, validate_analysis_frame
from src.analysis.report import generate_correlation_report
from src.analysis.stratify import stratification_summary, stratified_correlations
from src.analysis.target import fit_target_analysis
from src.analysis.target_report import generate_target_report
from src.analysis.uncertainty import bootstrap_correlations, effective_sample_table
from src.analysis.verdict import frequency_summary, verdict_table
from src.preprocess.common import PROJECT_ROOT, Report, load_config, resolve, tee_output

CONFIG_PATH = PROJECT_ROOT / "config" / "analysis.yaml"


def _require_rows(name: str, table: pd.DataFrame, expected: int, rep: Report) -> None:
    if len(table) != expected:
        rep.fail(f"{name} 應有 {expected} 列，實際 {len(table)} 列")


def _run() -> None:
    cfg = load_config(CONFIG_PATH)
    rep = Report()
    variables = list(cfg["variables"]["primary"])
    pair_count = len(variables) * (len(variables) - 1) // 2
    source = resolve(cfg, "data_dir") / cfg["input"]["analysis_file"]

    print("1) analysis data contract")
    analysis = pd.read_parquet(source)
    machines = validate_analysis_frame(analysis, variables, cfg)
    print(f"   input    : {source.relative_to(PROJECT_ROOT)}")
    print(f"   shape    : {analysis.shape[0]:,} x {analysis.shape[1]}")
    print(f"   time     : {analysis.index.min()} .. {analysis.index.max()}")
    print(f"   machines : {analysis[MACHINE_COL].value_counts().to_dict()}")
    print(f"   variables: {len(variables)} ({pair_count} pairs)")

    print("\n2) resampling by (bucket, machine)")
    frames = {
        frequency: downsample(analysis, frequency, variables, machines, cfg)
        for frequency in cfg["resample"]["scan"]
    }
    for frequency, frame in frames.items():
        per_machine = frame.data[MACHINE_COL].value_counts().to_dict()
        marker = " <- primary" if frequency == cfg["resample"]["primary"] else ""
        print(
            f"   {frequency:<6} rows={len(frame.data):>7,} "
            f"expected={frame.expected_per_bucket:>3} "
            f"dropped={frame.dropped_incomplete:>2} {per_machine}{marker}"
        )
    primary = frames[str(cfg["resample"]["primary"])]

    print("\n3) Pearson / Spearman and frequency sensitivity")
    correlations = {
        frequency: corr_matrices(frame.data, variables, frequency)
        for frequency, frame in frames.items()
    }
    for result in correlations.values():
        check_matrix_invariants(result, rep)
    by_frequency = pd.concat(
        [pair_table(result, cfg) for result in correlations.values()], ignore_index=True
    )
    primary_pairs = by_frequency[
        by_frequency["freq"] == primary.freq
    ].reset_index(drop=True)
    divergent = divergent_pairs(
        primary_pairs, float(cfg["correlation"]["divergence_threshold"])
    )
    _require_rows("primary pair table", primary_pairs, pair_count, rep)
    print(f"   primary pairs: {len(primary_pairs)}")
    print(f"   Pearson/Spearman divergent: {len(divergent)}")

    print("\n4) lagged correlation")
    scans = scan_populations(
        analysis,
        variables,
        int(cfg["correlation"]["lag_max_minutes"]),
        machines,
    )
    lag_optimal, lag_all, selected_population = combine_optimal(
        scans,
        machines,
        str(cfg["correlation"]["lag_population"]),
        float(cfg["correlation"]["lag_direction_eps"]),
    )
    if selected_population == "per_machine_max":
        rep.fail("per_machine_max 無法提供單一一致曲線母體，禁止作為正式輸出")
    lag_scan = scans[selected_population]
    lag_curve_table = lag_scan.curves.assign(population=selected_population)
    lag_deviation = check_lag0_matches(
        scans["pooled_raw"], correlations["1min"].pearson, variables, rep
    )
    _require_rows("lag optimal", lag_optimal, pair_count, rep)
    if set(lag_optimal["population"]) != {selected_population}:
        rep.fail("lag_optimal 與選定曲線母體不一致")
    print(f"   populations: {list(scans)}")
    print(f"   selected   : {selected_population}")
    print(f"   segments   : {lag_scan.n_segments}")
    print(f"   lag0 invariant max deviation: {lag_deviation:.2e}")

    print("\n5) partial correlation and binned cross-check")
    partial = partial_table(
        primary.data,
        variables,
        list(cfg["correlation"]["covariates"]),
        correlations[primary.freq].pearson,
        cfg,
    )
    partial = cross_validate(primary.data, partial, "cwrt", cfg)
    partial_mat = partial_matrix(
        primary.data, variables, list(cfg["correlation"]["covariates"])
    )
    _require_rows("partial table", partial, pair_count, rep)
    print(f"   indirect candidates       : {int(partial['indirect'].sum())}")
    print(f"   collinear with covariate  : {int(partial['collinear_with_covar'].sum())}")
    checked = partial[partial["agree"].notna()]
    print(f"   binned agreement          : {int(checked['agree'].sum())}/{len(checked)}")

    print("\n6) nonlinear dependence and collinearity")
    mutual_information = mutual_information_table(primary.data, variables, cfg)
    collinearity = collinearity_diagnostics(primary.data, variables, cfg)
    _require_rows("mutual information", mutual_information, pair_count, rep)
    print(f"   MI pairs                  : {len(mutual_information)}")
    print(f"   design condition number   : {collinearity.condition_number:,.2f}")
    print(f"   design rank               : {collinearity.rank}/{len(variables)}")
    print(
        f"   display-high VIF          : "
        f"{int(collinearity.table['display_high'].sum())}/{len(variables)}"
    )

    print("\n7) stratification")
    stratified = stratified_correlations(primary.data, variables, cfg)
    strata_summary = stratification_summary(stratified)
    _require_rows("stratification summary", strata_summary, pair_count, rep)
    print(f"   detailed rows: {len(stratified):,}")
    print(
        "   stratum types: "
        f"{stratified.groupby('stratum_type')['stratum'].nunique().to_dict()}"
    )

    print("\n8) temporal uncertainty")
    effective_n = effective_sample_table(primary_pairs, primary.data, variables, cfg)
    print(f"   effective-n low flags: {int(effective_n['n_eff_low'].sum())}/{pair_count}")
    print(
        f"   stationary bootstrap: {cfg['bootstrap']['reps']} reps, "
        f"{cfg['bootstrap']['block_hours']}h blocks"
    )
    uncertainty = bootstrap_correlations(
        primary.data, variables, cfg, point_table=primary_pairs
    )
    _require_rows("bootstrap uncertainty", uncertainty, pair_count, rep)
    print(f"   CI crossing zero: {int(uncertainty['ci_crosses_zero'].sum())}/{pair_count}")

    print("\n9) verdict")
    scales = frequency_summary(by_frequency, cfg)
    verdicts = verdict_table(
        primary_pairs,
        lag_optimal,
        partial,
        mutual_information,
        uncertainty,
        effective_n,
        strata_summary,
        scales,
        cfg,
    )
    _require_rows("verdict", verdicts, pair_count, rep)
    print(f"   {verdicts['verdict'].value_counts().to_dict()}")

    print("\n10) default dynamic target model")
    target_settings = cfg["target_analysis"]
    default_target = str(target_settings["default_target"])
    default_predictors = list(target_settings["default_predictors"])
    default_controls = list(target_settings["default_controls"])
    default_grouping = str(target_settings["default_grouping"])
    default_hac_hours = int(target_settings["default_hac_hours"])
    target_result = fit_target_analysis(
        primary.data,
        default_target,
        default_predictors,
        default_controls,
        default_grouping,
        primary.freq,
        default_hac_hours,
        cfg,
    )
    if target_result.coefficients.empty:
        rep.fail("預設動態目標模型沒有產生係數")
    for warning in target_result.warnings:
        rep.warn(f"target model: {warning}")
    print(
        f"   {default_target} ~ {' + '.join(default_predictors)}; "
        f"groups={len(target_result.summaries)}, "
        f"coefficients={len(target_result.coefficients)}, "
        f"stability_rows={len(target_result.stability)}"
    )
    rep.raise_if_failed("P4 invariants")

    print("\n11) write tables, figures and report")
    outputs = resolve(cfg, "outputs_dir")
    tables = outputs / "tables"
    figures = outputs / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    table_outputs: dict[str, pd.DataFrame] = {
        "corr_pearson.csv": correlations[primary.freq].pearson,
        "corr_spearman.csv": correlations[primary.freq].spearman,
        "corr_pair_counts.csv": correlations[primary.freq].n_pairwise,
        "corr_pairs_by_freq.csv": by_frequency,
        "corr_divergent.csv": divergent,
        "lag_optimal.csv": lag_optimal,
        "lag_optimal_all_populations.csv": lag_all,
        "lag_curves.csv": lag_curve_table,
        "partial_corr.csv": partial,
        "partial_matrix.csv": partial_mat,
        "mutual_information.csv": mutual_information,
        "vif.csv": collinearity.table,
        "collinearity_summary.csv": pd.DataFrame(
            [
                {
                    "condition_number": collinearity.condition_number,
                    "rank": collinearity.rank,
                    "variables": len(variables),
                    "n_rows": collinearity.n_rows,
                }
            ]
        ),
        "stratified_corr.csv": stratified,
        "stratification_summary.csv": strata_summary,
        "effective_sample_size.csv": effective_n,
        "bootstrap_ci.csv": uncertainty,
        "verdict.csv": verdicts,
        "target_model_coefficients.csv": target_result.coefficients,
        "target_model_diagnostics.csv": target_result.summaries,
        "target_model_stability.csv": target_result.stability,
    }
    written: list[Path] = []
    matrix_names = {
        "corr_pearson.csv",
        "corr_spearman.csv",
        "corr_pair_counts.csv",
        "partial_matrix.csv",
    }
    for name, table in table_outputs.items():
        path = tables / name
        table.to_csv(path, index=name not in matrix_names)
        written.append(path)

    mi_figure_data = primary_pairs.merge(
        mutual_information[["var_x", "var_y", "mi_rank_pct"]],
        on=["var_x", "var_y"],
    )
    figure_outputs = [
        heatmap(
            correlations[primary.freq].pearson,
            f"Pearson r ({primary.freq}, n={len(primary.data):,})",
            figures,
            "heatmap_pearson.png",
        ),
        heatmap(
            correlations[primary.freq].spearman,
            f"Spearman r ({primary.freq}, n={len(primary.data):,})",
            figures,
            "heatmap_spearman.png",
        ),
        clustermap(
            correlations[primary.freq].spearman,
            f"Variable families (Spearman, {primary.freq})",
            figures,
            "clustermap.png",
        ),
        r_vs_timescale(
            by_frequency,
            list(cfg["resample"]["scan"]),
            primary.freq,
            figures,
            "r_vs_timescale.png",
        ),
        lag_curves(lag_scan.curves, lag_optimal, figures, "lag_correlation.png"),
        partial_vs_raw(
            partial,
            figures,
            "partial_vs_raw.png",
            float(cfg["verdict"]["indirect_partial_abs"]),
            float(cfg["verdict"]["negligible_abs"]),
        ),
        mi_vs_linear(mi_figure_data, figures, "mi_vs_linear.png"),
        bootstrap_intervals(uncertainty, figures, "bootstrap_intervals.png"),
        verdict_counts(verdicts, figures, "verdict_counts.png"),
    ]
    written.extend(Path(path) for path in figure_outputs)

    relative_outputs = [path.relative_to(PROJECT_ROOT) for path in written]
    report_path = outputs / "CORRELATION_REPORT.md"
    generate_correlation_report(
        report_path,
        analysis,
        primary.freq,
        primary_pairs,
        verdicts,
        collinearity,
        relative_outputs,
    )
    target_report_path = generate_target_report(
        outputs / "TARGET_DRIVER_REPORT.md",
        target_result,
        primary.freq,
        default_target,
        default_predictors,
        default_controls,
        default_grouping,
        default_hac_hours,
    )
    print(f"   tables : {len(table_outputs)}")
    print(f"   figures: {len(figure_outputs)}")
    print(f"   report : {report_path.relative_to(PROJECT_ROOT)}")
    print(f"   target : {target_report_path.relative_to(PROJECT_ROOT)}")
    print(f"\nP4 result: {rep.summary()}")


def main() -> None:
    with tee_output(load_config(CONFIG_PATH), "p4_correlation"):
        _run()


if __name__ == "__main__":
    main()
