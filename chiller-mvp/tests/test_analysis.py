"""現行分析資料契約與 P4 核心方法測試。"""

from __future__ import annotations

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.analysis.basic import corr_matrices, pair_table
from src.analysis.collinear import collinearity_diagnostics
from src.analysis.explore import pair_metrics
from src.analysis.figures import bootstrap_intervals
from src.analysis.lag import combine_optimal, scan_lags, scan_populations, segment_ids
from src.analysis.nonlinear import mutual_information_table
from src.analysis.partial import cross_validate, partial_table
from src.analysis.prepare import (
    MACHINE_COL,
    build_analysis_frame,
    downsample,
    validate_analysis_frame,
)
from src.analysis.regression import fit_pair_regression
from src.analysis.stratify import stratification_summary, stratified_correlations
from src.analysis.target import (
    fit_target_analysis,
    hac_maxlags,
    reference_table,
    validate_target_selection,
)
from src.analysis.uncertainty import bootstrap_correlations, effective_sample_table
from src.analysis.verdict import verdict_table
from src.preprocess.common import InvariantError, Report, load_config

CFG = load_config("config/analysis.yaml")
VARIABLES = list(CFG["variables"]["primary"])
DERIVED_VARIABLES = set(CFG["preparation"]["derived_features"])


def aligned_frame(periods: int = 12) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=periods, freq="1min", name="timestamp")
    frame = pd.DataFrame(index=index)
    split = periods // 2
    bases = {
        "thermal_kw": 100.0,
        "flow": 50.0,
        "chst": 6.0,
        "chrt": 12.0,
        "cwst": 28.0,
        "cwrt": 25.0,
        "h_p": 10.0,
        "l_p": 4.0,
        "cop": 6.0,
        "cond_sat_t": 30.0,
        "evap_sat_t": 8.0,
    }
    for machine, active_first in (("UNIT_A", True), ("UNIT_B", False)):
        running = np.r_[
            np.full(split, 1.0 if active_first else 0.0),
            np.full(periods - split, 0.0 if active_first else 2.0),
        ]
        frame[f"{machine}.elec_kw"] = running
        for variable in (
            v
            for v in VARIABLES
            if v not in {"elec_kw", "oa_t", *DERIVED_VARIABLES}
        ):
            rate = 1 / 50 if variable == "cond_sat_t" else 1 / 200 if variable == "evap_sat_t" else 1 / 100
            frame[f"{machine}.{variable}"] = bases[variable] + np.arange(periods) * rate
    frame["oa_t"] = 25 + np.arange(periods) / 20
    return frame


class PreparationTests(unittest.TestCase):
    def test_machine_discovery_and_zero_power_contract(self) -> None:
        raw = aligned_frame()
        raw.iloc[0, raw.columns.get_loc("UNIT_A.elec_kw")] = 0.01
        result = build_analysis_frame(raw, VARIABLES, CFG, Report())
        self.assertEqual(result.machines, ["UNIT_A", "UNIT_B"])
        self.assertEqual(len(result.analysis), len(raw))
        self.assertTrue(result.analysis["elec_kw"].gt(0).all())
        self.assertEqual(result.analysis[MACHINE_COL].tolist()[:6], ["UNIT_A"] * 6)
        self.assertEqual(result.analysis[MACHINE_COL].tolist()[6:], ["UNIT_B"] * 6)

    def test_missing_values_are_not_interpolated(self) -> None:
        raw = aligned_frame()
        raw.loc[raw.index[2], "UNIT_A.thermal_kw"] = np.nan
        result = build_analysis_frame(raw, VARIABLES, CFG, Report())
        self.assertTrue(np.isnan(result.analysis.loc[raw.index[2], "thermal_kw"]))

    def test_structural_sentinel_becomes_missing_without_dropping_row(self) -> None:
        raw = aligned_frame()
        raw.loc[raw.index[2], "UNIT_A.flow"] = 1e15
        result = build_analysis_frame(raw, VARIABLES, CFG, Report())
        self.assertEqual(len(result.analysis), len(raw))
        self.assertTrue(np.isnan(result.analysis.loc[raw.index[2], "flow"]))
        self.assertEqual(result.funnel["structurally_invalid_cells"], 1)

    def test_physical_consistency_is_recorded_not_filtered(self) -> None:
        raw = aligned_frame()
        timestamp = raw.index[2]
        raw.loc[timestamp, "UNIT_A.cwst"] = raw.loc[timestamp, "UNIT_A.cwrt"] - 1
        result = build_analysis_frame(raw, VARIABLES, CFG, Report())
        self.assertIn(timestamp, result.analysis.index)
        self.assertEqual(result.consistency["cw_dt"]["violated"], 1)

    def test_refrigerant_lift_is_same_minute_difference(self) -> None:
        raw = aligned_frame()
        timestamp = raw.index[2]
        raw.loc[timestamp, "UNIT_A.cond_sat_t"] = 35.0
        raw.loc[timestamp, "UNIT_A.evap_sat_t"] = 7.0
        result = build_analysis_frame(raw, VARIABLES, CFG, Report())
        self.assertEqual(result.analysis.loc[timestamp, "refrigerant_lift"], 28.0)

    def test_requested_derived_features_use_same_minute_values(self) -> None:
        raw = aligned_frame()
        timestamp = raw.index[2]
        values = {
            "UNIT_A.elec_kw": 59.0,
            "UNIT_A.chrt": 12.0,
            "UNIT_A.chst": 6.0,
            "UNIT_A.cwst": 30.0,
            "UNIT_A.cwrt": 25.0,
            "UNIT_A.h_p": 9.0,
            "UNIT_A.l_p": 3.0,
            "UNIT_A.cond_sat_t": 35.0,
            "UNIT_A.evap_sat_t": 7.0,
        }
        for column, value in values.items():
            raw.loc[timestamp, column] = value
        row = build_analysis_frame(raw, VARIABLES, CFG, Report()).analysis.loc[timestamp]
        self.assertEqual(row["chw_delta_t"], 6.0)
        self.assertEqual(row["cw_delta_t"], 5.0)
        self.assertEqual(row["load_ratio"], 0.5)
        self.assertEqual(row["refrigerant_compression_ratio"], 3.0)
        self.assertEqual(row["refrigerant_pressure_delta"], 6.0)
        self.assertEqual(row["refrigerant_lift"], 28.0)

    def test_zero_low_pressure_only_invalidates_compression_ratio(self) -> None:
        raw = aligned_frame()
        timestamp = raw.index[2]
        raw.loc[timestamp, "UNIT_A.h_p"] = 9.0
        raw.loc[timestamp, "UNIT_A.l_p"] = 0.0
        row = build_analysis_frame(raw, VARIABLES, CFG, Report()).analysis.loc[timestamp]
        self.assertTrue(np.isnan(row["refrigerant_compression_ratio"]))
        self.assertEqual(row["refrigerant_pressure_delta"], 9.0)

    def test_refrigerant_lift_missing_is_not_imputed(self) -> None:
        raw = aligned_frame()
        timestamp = raw.index[2]
        raw.loc[timestamp, "UNIT_A.evap_sat_t"] = np.nan
        result = build_analysis_frame(raw, VARIABLES, CFG, Report())
        self.assertTrue(np.isnan(result.analysis.loc[timestamp, "refrigerant_lift"]))

    def test_refrigerant_lift_rejects_invalid_source_before_subtraction(self) -> None:
        raw = aligned_frame()
        timestamp = raw.index[2]
        raw.loc[timestamp, "UNIT_A.cond_sat_t"] = 1e15
        raw.loc[timestamp, "UNIT_A.evap_sat_t"] = 1e15
        result = build_analysis_frame(raw, VARIABLES, CFG, Report())
        self.assertTrue(np.isnan(result.analysis.loc[timestamp, "cond_sat_t"]))
        self.assertTrue(np.isnan(result.analysis.loc[timestamp, "evap_sat_t"]))
        self.assertTrue(np.isnan(result.analysis.loc[timestamp, "refrigerant_lift"]))

    def test_refrigerant_temperature_violation_is_only_recorded(self) -> None:
        raw = aligned_frame()
        timestamp = raw.index[2]
        raw.loc[timestamp, "UNIT_A.cond_sat_t"] = 5.0
        raw.loc[timestamp, "UNIT_A.evap_sat_t"] = 7.0
        result = build_analysis_frame(raw, VARIABLES, CFG, Report())
        self.assertIn(timestamp, result.analysis.index)
        self.assertEqual(
            result.consistency["refrigerant_temperature_lift"]["violated"], 1
        )

    def test_simultaneous_running_aborts(self) -> None:
        raw = aligned_frame()
        raw.loc[raw.index[1], "UNIT_B.elec_kw"] = 1.0
        with self.assertRaises(InvariantError):
            build_analysis_frame(raw, VARIABLES, CFG, Report())

    def test_persisted_contract_rejects_off_rows(self) -> None:
        result = build_analysis_frame(aligned_frame(), VARIABLES, CFG, Report())
        broken = result.analysis.copy()
        broken.loc[broken.index[0], "elec_kw"] = 0.0
        with self.assertRaises(InvariantError):
            validate_analysis_frame(broken, VARIABLES, CFG)

    def test_downsample_keeps_machine_switch_separate(self) -> None:
        result = build_analysis_frame(aligned_frame(), VARIABLES, CFG, Report())
        cfg = deepcopy(CFG)
        cfg["resample"]["min_completeness"] = 0.0
        five = downsample(result.analysis, "5min", VARIABLES, result.machines, cfg)
        switch_bucket = result.analysis.index[6].floor("5min")
        rows = five.data.loc[[switch_bucket]]
        self.assertEqual(set(rows[MACHINE_COL]), {"UNIT_A", "UNIT_B"})
        self.assertEqual(len(rows), 2)


class LagTests(unittest.TestCase):
    def test_segment_ids_break_on_timestamp_gap(self) -> None:
        index = pd.to_datetime(
            ["2026-01-01 00:00", "2026-01-01 00:01", "2026-01-01 00:03", "2026-01-01 00:04"]
        )
        frame = pd.DataFrame({MACHINE_COL: ["A"] * 4}, index=index)
        segments = segment_ids(frame)
        self.assertEqual(segments[0], segments[1])
        self.assertNotEqual(segments[1], segments[2])
        self.assertEqual(segments[2], segments[3])

    def test_lag_pairs_do_not_cross_gap(self) -> None:
        index = pd.to_datetime(
            [
                "2026-01-01 00:00",
                "2026-01-01 00:01",
                "2026-01-01 00:02",
                "2026-01-01 00:03",
                "2026-01-01 00:05",
                "2026-01-01 00:06",
                "2026-01-01 00:07",
                "2026-01-01 00:08",
            ]
        )
        frame = pd.DataFrame(
            {MACHINE_COL: ["A"] * 8, "x": np.arange(8), "y": np.arange(8) ** 2},
            index=index,
        )
        scan = scan_lags(frame, ["x", "y"], 1, center_by_machine=False)
        lag_one = scan.curves[
            (scan.curves["var_x"] == "x")
            & (scan.curves["var_y"] == "y")
            & (scan.curves["lag_min"] == 1)
        ].iloc[0]
        self.assertEqual(int(lag_one["n"]), 6)

    def test_largest_coverage_population_is_data_driven(self) -> None:
        index = pd.date_range("2026-01-01", periods=15, freq="1min")
        frame = pd.DataFrame(
            {
                MACHINE_COL: ["LONG"] * 10 + ["SHORT"] * 5,
                "x": np.arange(15, dtype=float),
                "y": np.arange(15, dtype=float) ** 2,
            },
            index=index,
        )
        scans = scan_populations(frame, ["x", "y"], 2, ["LONG", "SHORT"])
        chosen, _, population = combine_optimal(
            scans, ["LONG", "SHORT"], "largest_coverage", 0.02
        )
        self.assertEqual(population, "LONG")
        self.assertEqual(set(chosen["population"]), {"LONG"})


class MethodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        prepared = build_analysis_frame(aligned_frame(120), VARIABLES, CFG, Report())
        cls.analysis = prepared.analysis
        cls.primary = downsample(cls.analysis, "5min", VARIABLES, prepared.machines, CFG).data

    def test_basic_partial_and_mi_have_all_pairs(self) -> None:
        correlation = corr_matrices(self.primary, VARIABLES, "5min")
        pairs = pair_table(correlation, CFG)
        partial = partial_table(
            self.primary,
            VARIABLES,
            list(CFG["correlation"]["covariates"]),
            correlation.pearson,
            CFG,
        )
        partial = cross_validate(self.primary, partial, "cwrt", CFG)
        mutual_information = mutual_information_table(self.primary, VARIABLES, CFG)
        expected_pairs = len(VARIABLES) * (len(VARIABLES) - 1) // 2
        self.assertEqual(expected_pairs, 171)
        self.assertEqual(len(pairs), expected_pairs)
        self.assertEqual(len(partial), expected_pairs)
        self.assertEqual(len(mutual_information), expected_pairs)

    def test_interactive_metrics_include_dynamic_binned_crosscheck(self) -> None:
        cfg = deepcopy(CFG)
        cfg["stratify"]["min_rows"] = 3
        metrics = pair_metrics(self.primary, "flow", "oa_t", cfg)
        self.assertGreater(metrics.binned_bins, 0)
        self.assertTrue(np.isfinite(metrics.binned_r))
        self.assertIsInstance(metrics.binned_agrees_partial, bool)

    def test_vif_reports_exact_collinearity(self) -> None:
        index = pd.date_range("2026-01-01", periods=100, freq="1min")
        x = np.linspace(0, 1, 100)
        frame = pd.DataFrame({"x": x, "duplicate": x, "z": np.sin(x)}, index=index)
        result = collinearity_diagnostics(frame, ["x", "duplicate", "z"], CFG)
        self.assertTrue(result.table.loc[result.table.variable == "x", "display_high"].iloc[0])

    def test_stratification_and_bootstrap_schemas(self) -> None:
        cfg = deepcopy(CFG)
        cfg["stratify"]["min_rows"] = 3
        variables = ["elec_kw", "cwrt", "oa_t"]
        table = stratified_correlations(self.primary, variables, cfg)
        summary = stratification_summary(table)
        pairs = pair_table(corr_matrices(self.primary, variables, "5min"), cfg)
        effective = effective_sample_table(pairs, self.primary, variables, cfg)
        uncertainty = bootstrap_correlations(
            self.primary, variables, cfg, point_table=pairs, reps=10
        )
        self.assertEqual(len(summary), 3)
        self.assertEqual(len(effective), 3)
        self.assertEqual(len(uncertainty), 3)
        self.assertIn("spearman_ci_low", uncertainty.columns)

    def test_bootstrap_figure_allows_point_estimate_outside_percentile_ci(self) -> None:
        table = pd.DataFrame(
            [
                {
                    "var_x": "elec_kw",
                    "var_y": "load_ratio",
                    "spearman_r": 1.0,
                    "spearman_ci_low": 0.999999999999,
                    "spearman_ci_high": 0.9999999999999,
                }
            ]
        )
        with TemporaryDirectory() as temporary:
            output = bootstrap_intervals(table, Path(temporary), "bootstrap.png")
            self.assertTrue(output.is_file())

    def test_verdict_can_identify_robust_pair(self) -> None:
        keys = {"var_x": "x", "var_y": "y"}
        base = pd.DataFrame(
            [{**keys, "freq": "15min", "n": 100, "pearson_r": 0.7,
              "spearman_r": 0.72, "abs_diff": 0.02, "sign": "+",
              "strength_spearman": "moderate"}]
        )
        lag = pd.DataFrame(
            [{**keys, "r_lag0": 0.7, "best_lag_min": 0, "lagged_r": 0.7,
              "gain_ratio": 1.0, "leader": "unidentifiable", "population": "A",
              "direction_identifiable": False}]
        )
        partial = pd.DataFrame(
            [{**keys, "partial_r": 0.6, "binned_r": 0.58, "covars_used": "machine",
              "collinear_with_covar": False, "agree": True}]
        )
        mutual_information = pd.DataFrame([{**keys, "mi_mean": 0.3, "mi_rank_pct": 0.4}])
        uncertainty = pd.DataFrame(
            [{**keys, "pearson_ci_low": 0.5, "pearson_ci_high": 0.8,
              "spearman_ci_low": 0.52, "spearman_ci_high": 0.82,
              "ci_crosses_zero": False}]
        )
        effective = pd.DataFrame(
            [{**keys, "rho1_x": 0.2, "rho1_y": 0.2, "n_eff": 80,
              "n_eff_low": False}]
        )
        strata = pd.DataFrame(
            [{**keys, "machine_strata": 2, "machine_sign_stable": True,
              "machine_nonzero_signs": 1, "all_strata": 2,
              "strata_sign_stable": True, "strata_nonzero_signs": 1,
              "strata_spearman_min": 0.6, "strata_spearman_max": 0.75,
              "strata_spearman_range": 0.15}]
        )
        scales = pd.DataFrame(
            [{**keys, "scale_spearman_min": 0.65, "scale_spearman_max": 0.75,
              "scale_range": 0.1, "frequency_sign_stable": True,
              "frequency_nonzero_signs": 1}]
        )
        result = verdict_table(
            base, lag, partial, mutual_information, uncertainty, effective,
            strata, scales, CFG
        )
        self.assertEqual(result.loc[0, "verdict"], "robust")
        self.assertEqual(result.loc[0, "direction"], "positive")


class RegressionTests(unittest.TestCase):
    def test_ols_is_fitted_separately_by_machine_on_all_rows(self) -> None:
        index = pd.date_range("2026-01-01", periods=80, freq="15min")
        x = np.linspace(0, 10, 80)
        frame = pd.DataFrame(
            {
                MACHINE_COL: ["A"] * 40 + ["B"] * 40,
                "x": x,
                "y": np.r_[1 + 2 * x[:40], 30 - x[40:]],
            },
            index=index,
        )
        result = fit_pair_regression(frame, "x", "y", "ols", "per_machine", CFG)
        summary = result.summary.set_index("group")
        self.assertEqual(summary.loc["A", "n"], 40)
        self.assertEqual(summary.loc["B", "n"], 40)
        self.assertAlmostEqual(summary.loc["A", "slope"], 2.0, places=10)
        self.assertAlmostEqual(summary.loc["B", "slope"], -1.0, places=10)
        self.assertEqual(summary.loc["A", "formula"], "y = 2 × x + 1")
        self.assertEqual(len(result.residuals), len(frame))
        self.assertEqual(set(result.curves["group"]), {"A", "B"})

    def test_ols_formula_uses_tagname_label_and_original_units(self) -> None:
        index = pd.date_range("2026-01-01", periods=20, freq="15min")
        power = np.linspace(10, 30, len(index))
        frame = pd.DataFrame(
            {
                MACHINE_COL: "CH4",
                "elec_kw": power,
                "thermal_kw": 5 + 3 * power,
            },
            index=index,
        )
        result = fit_pair_regression(
            frame, "elec_kw", "thermal_kw", "ols", "per_machine", CFG
        )
        self.assertEqual(
            result.summary.loc[0, "formula"],
            "冰水主機製冷量 (kW) = 3 × 冰水主機電功率 (kW) + 5 kW",
        )

    def test_huber_is_less_sensitive_to_one_extreme_residual(self) -> None:
        index = pd.date_range("2026-01-01", periods=101, freq="15min")
        x = np.r_[np.linspace(0, 5, 100), 10.0]
        y = 1 + 2 * x
        y[-1] = 1000.0
        frame = pd.DataFrame(
            {MACHINE_COL: "A", "x": x, "y": y},
            index=index,
        )
        ols = fit_pair_regression(frame, "x", "y", "ols", "pooled", CFG)
        huber = fit_pair_regression(frame, "x", "y", "huber", "pooled", CFG)
        ols_error = abs(float(ols.summary.loc[0, "slope"]) - 2.0)
        huber_error = abs(float(huber.summary.loc[0, "slope"]) - 2.0)
        self.assertLess(huber_error, ols_error)
        self.assertLess(huber_error, 0.1)

    def test_lowess_keeps_nonparametric_formula_and_curved_fit(self) -> None:
        index = pd.date_range("2026-01-01", periods=120, freq="15min")
        x = np.linspace(-2, 2, 120)
        frame = pd.DataFrame(
            {MACHINE_COL: "A", "x": x, "y": x**2},
            index=index,
        )
        result = fit_pair_regression(frame, "x", "y", "lowess", "pooled", CFG)
        row = result.summary.iloc[0]
        self.assertTrue(np.isnan(row["slope"]))
        self.assertIn("LOWESS", row["formula"])
        self.assertGreater(row["r_squared"], 0.95)
        self.assertEqual(row["n"], len(frame))
        self.assertEqual(len(result.curves), CFG["regression"]["curve_points"])


class TargetAnalysisTests(unittest.TestCase):
    def test_common_complete_rows_and_dynamic_partial_controls(self) -> None:
        rng = np.random.default_rng(7)
        index = pd.date_range("2026-01-01", periods=240, freq="15min")
        x1 = rng.normal(size=len(index))
        x2 = rng.normal(size=len(index))
        y = 2.0 * x1 - 3.0 * x2 + rng.normal(scale=0.1, size=len(index))
        frame = pd.DataFrame(
            {MACHINE_COL: "A", "target": y, "x1": x1, "x2": x2},
            index=index,
        )
        frame.loc[index[5], "x2"] = np.nan
        result = fit_target_analysis(
            frame, "target", ["x1", "x2"], [MACHINE_COL],
            "per_machine", "15min", 4, CFG
        )
        coefficients = result.coefficients.set_index("predictor")
        self.assertEqual(set(coefficients.index), {"x1", "x2"})
        self.assertTrue(coefficients["n"].eq(239).all())
        self.assertGreater(coefficients.loc["x1", "standardized_coefficient"], 0)
        self.assertLess(coefficients.loc["x2", "standardized_coefficient"], 0)
        self.assertEqual(coefficients.loc["x1", "partial_controls"], "x2")
        self.assertEqual(coefficients.loc["x2", "partial_controls"], "x1")
        self.assertEqual(int(result.summaries.loc[0, "hac_maxlags"]), 16)

    def test_per_machine_model_keeps_opposite_directions_separate(self) -> None:
        index = pd.date_range("2026-01-01", periods=160, freq="15min")
        x = np.linspace(0, 10, 160)
        frame = pd.DataFrame(
            {
                MACHINE_COL: ["A"] * 80 + ["B"] * 80,
                "x": x,
                "target": np.r_[2 * x[:80], -x[80:]],
            },
            index=index,
        )
        result = fit_target_analysis(
            frame, "target", ["x"], [], "per_machine", "15min", 4, CFG
        )
        coefficients = result.coefficients.set_index("group")
        self.assertGreater(coefficients.loc["A", "standardized_coefficient"], 0.99)
        self.assertLess(coefficients.loc["B", "standardized_coefficient"], -0.99)
        self.assertEqual(set(coefficients.index), {"A", "B"})

    def test_high_vif_warns_but_keeps_both_predictors(self) -> None:
        rng = np.random.default_rng(11)
        index = pd.date_range("2026-01-01", periods=160, freq="15min")
        x1 = rng.normal(size=len(index))
        x2 = 2 * x1
        frame = pd.DataFrame(
            {
                MACHINE_COL: "A",
                "target": x1 + rng.normal(scale=0.05, size=len(index)),
                "x1": x1,
                "x2": x2,
            },
            index=index,
        )
        result = fit_target_analysis(
            frame, "target", ["x1", "x2"], [], "pooled", "15min", 4, CFG
        )
        self.assertEqual(set(result.coefficients["predictor"]), {"x1", "x2"})
        self.assertTrue(result.coefficients["vif_high"].all())
        self.assertTrue(any("高 VIF" in warning for warning in result.warnings))

    def test_reference_values_do_not_filter_model_rows(self) -> None:
        index = pd.date_range("2026-01-01", periods=80, freq="15min")
        frame = pd.DataFrame(
            {
                MACHINE_COL: "A",
                "thermal_kw": np.linspace(704, 900, len(index)),
                "oa_t": np.linspace(20, 40, len(index)),
            },
            index=index,
        )
        result = fit_target_analysis(
            frame, "thermal_kw", ["oa_t"], [], "pooled", "15min", 4, CFG
        )
        self.assertEqual(int(result.summaries.loc[0, "n"]), len(frame))
        references = reference_table(CFG, ["thermal_kw"])
        self.assertEqual(references.loc[0, "mode"], "plot_only")
        self.assertEqual(references.loc[0, "source_item"], "RF_CH4_kW")
        self.assertEqual(references.loc[0, "reference"], "703 kW")

    def test_invalid_dynamic_selection_is_rejected(self) -> None:
        frame = pd.DataFrame({MACHINE_COL: ["A"], "x": [1.0], "y": [2.0]})
        with self.assertRaisesRegex(ValueError, "目標變數"):
            validate_target_selection(frame, "y", ["x"], ["y"], "pooled")
        self.assertEqual(hac_maxlags("15min", 24, 1000), 96)


if __name__ == "__main__":
    unittest.main()
