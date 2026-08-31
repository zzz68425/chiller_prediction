"""多元 OLS / XGBoost 共用時間切分與固定負載情境測試。"""

from __future__ import annotations

import unittest
from copy import deepcopy

import numpy as np
import pandas as pd

from src.analysis.model_validation import (
    _comparison_rows,
    default_predictors,
    fit_model_validation,
    predict_fixed_load_scenario,
    selectable_predictors,
    validate_model_selection,
)
from src.preprocess.common import load_config


CFG = load_config("config/analysis.yaml")


def fast_cfg() -> dict:
    cfg = deepcopy(CFG)
    cfg["model_validation"]["minimum_rows_per_split"] = 20
    cfg["model_validation"]["permutation_repeats"] = 2
    cfg["model_validation"]["permutation_max_rows"] = 500
    cfg["model_validation"]["xgboost"].update(
        {
            "n_estimators": 180,
            "learning_rate": 0.06,
            "early_stopping_rounds": 20,
            "n_jobs": 1,
        }
    )
    return cfg


def linear_frame(rows: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    index = pd.date_range("2026-01-01", periods=rows, freq="15min")
    load = rng.uniform(350.0, 600.0, rows)
    cwrt = rng.uniform(25.0, 33.0, rows)
    oa_t = rng.uniform(18.0, 35.0, rows)
    power = 4.0 + 0.05 * load + 2.0 * cwrt - 0.4 * oa_t
    power += rng.normal(0.0, 0.15, rows)
    return pd.DataFrame(
        {
            "machine": "CH4",
            "elec_kw": power,
            "thermal_kw": load,
            "cwrt": cwrt,
            "oa_t": oa_t,
        },
        index=index,
    )


class SelectionTests(unittest.TestCase):
    def test_target_specific_leakage_columns_are_not_selectable(self) -> None:
        power_options = selectable_predictors(CFG, "elec_kw")
        self.assertNotIn("load_ratio", power_options)
        self.assertNotIn("cop", power_options)
        self.assertNotIn("thermal_kw", power_options)
        cop_options = selectable_predictors(CFG, "cop")
        self.assertNotIn("elec_kw", cop_options)
        self.assertNotIn("load_ratio", cop_options)
        self.assertNotIn("cw_delta_t", cop_options)
        self.assertEqual(
            default_predictors(CFG, "elec_kw"),
            ["cwrt", "chst", "flow", "oa_t", "refrigerant_lift"],
        )

    def test_exact_identity_and_leakage_are_rejected(self) -> None:
        frame = pd.DataFrame(
            columns=[
                "machine",
                "elec_kw",
                "thermal_kw",
                "load_ratio",
                "chrt",
                "chst",
                "chw_delta_t",
            ]
        )
        with self.assertRaisesRegex(ValueError, "資料洩漏"):
            validate_model_selection(frame, "elec_kw", ["load_ratio"], CFG)
        with self.assertRaisesRegex(ValueError, "確定性恆等式"):
            validate_model_selection(
                frame,
                "elec_kw",
                ["chrt", "chst", "chw_delta_t"],
                CFG,
            )


class ModelValidationTests(unittest.TestCase):
    def test_linear_model_uses_chronological_splits_and_hac_coefficients(self) -> None:
        result = fit_model_validation(
            linear_frame(),
            "elec_kw",
            ["cwrt", "oa_t"],
            "15min",
            4,
            fast_cfg(),
        )
        split = result.splits.iloc[0]
        self.assertLess(split["train_end"], split["validation_start"])
        self.assertLess(split["validation_end"], split["test_start"])
        self.assertEqual(
            set(result.metrics["model"]), {"MLR", "XGBoost"}
        )
        self.assertEqual(
            set(result.metrics["split"]), {"validation", "test"}
        )
        coefficients = result.coefficients.set_index("feature")
        self.assertAlmostEqual(
            coefficients.loc["thermal_kw", "raw_coefficient"], 0.05, delta=0.01
        )
        self.assertAlmostEqual(
            coefficients.loc["cwrt", "raw_coefficient"], 2.0, delta=0.1
        )
        self.assertLess(coefficients.loc["oa_t", "raw_coefficient"], 0)
        self.assertGreater(int(coefficients.loc["cwrt", "hac_maxlags"]), 0)
        self.assertIn("冰水主機電功率", result.formulas.loc[0, "formula"])

    def test_xgboost_detects_repeatable_nonlinearity(self) -> None:
        rng = np.random.default_rng(7)
        rows = 1200
        index = pd.date_range("2026-01-01", periods=rows, freq="15min")
        load = rng.uniform(350.0, 600.0, rows)
        cwrt = rng.uniform(24.0, 34.0, rows)
        oa_t = rng.uniform(18.0, 36.0, rows)
        power = 20.0 + 0.03 * load + 1.8 * (cwrt - 29.0) ** 2
        power += 5.0 * np.sin(oa_t / 2.5) + rng.normal(0.0, 0.3, rows)
        frame = pd.DataFrame(
            {
                "machine": "CH4",
                "elec_kw": power,
                "thermal_kw": load,
                "cwrt": cwrt,
                "oa_t": oa_t,
            },
            index=index,
        )
        result = fit_model_validation(
            frame, "elec_kw", ["cwrt", "oa_t"], "15min", 4, fast_cfg()
        )
        test = result.metrics[result.metrics["split"].eq("test")].set_index("model")
        self.assertLess(test.loc["XGBoost", "rmse"], test.loc["MLR", "rmse"] * 0.7)
        self.assertTrue(
            result.comparisons.loc[0, "interpretation"].startswith("XGBoost")
        )

    def test_scenario_keeps_load_exactly_fixed(self) -> None:
        cfg = fast_cfg()
        result = fit_model_validation(
            linear_frame(),
            "elec_kw",
            ["cwrt", "oa_t"],
            "15min",
            4,
            cfg,
        )
        scenario = predict_fixed_load_scenario(
            result,
            "CH4",
            fixed_load=450.0,
            parameter="cwrt",
            delta=-1.0,
            support_method="relative_band",
            cfg=cfg,
        )
        inputs = scenario.inputs.set_index("variable")
        self.assertEqual(inputs.loc["thermal_kw", "baseline"], 450.0)
        self.assertEqual(inputs.loc["thermal_kw", "scenario"], 450.0)
        self.assertTrue(bool(inputs.loc["thermal_kw", "fixed"]))
        mlr_change = scenario.predictions.set_index("model").loc["MLR", "change"]
        coefficient = result.coefficients.set_index("feature").loc[
            "cwrt", "raw_coefficient"
        ]
        self.assertAlmostEqual(mlr_change, -coefficient, places=8)
        self.assertGreater(int(scenario.support.loc[0, "support_rows"]), 0)


def rolling_cfg(segment_days: int = 6, n_segments: int = 5, **rolling) -> dict:
    """縮小段長讓測試跑得快，其餘沿用正式設定。"""
    cfg = fast_cfg()
    cfg["model_validation"]["validation_mode"] = "rolling"
    cfg["model_validation"]["rolling"].update(
        {
            "segment_days": segment_days,
            "n_segments": n_segments,
            "validation_days": 2,
            "minimum_train_rows": 100,
            "minimum_test_rows": 40,
            **rolling,
        }
    )
    return cfg


def long_frame(days: int = 80, machine: str = "CH4", seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = days * 24 * 4
    index = pd.date_range("2026-01-01", periods=rows, freq="15min")
    load = rng.uniform(350.0, 600.0, rows)
    cwrt = rng.uniform(25.0, 33.0, rows)
    oa_t = rng.uniform(18.0, 35.0, rows)
    power = 4.0 + 0.05 * load + 2.0 * cwrt - 0.4 * oa_t + rng.normal(0.0, 0.15, rows)
    return pd.DataFrame(
        {
            "machine": machine,
            "elec_kw": power,
            "thermal_kw": load,
            "cwrt": cwrt,
            "oa_t": oa_t,
        },
        index=index,
    )


class RollingSegmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = rolling_cfg()
        self.result = fit_model_validation(
            long_frame(), "elec_kw", ["cwrt", "oa_t"], "15min", 4, self.cfg
        )

    def test_multiple_segments_are_produced(self) -> None:
        self.assertEqual(len(self.result.splits), 5)
        self.assertEqual(
            list(self.result.splits["segment"]), ["S1", "S2", "S3", "S4", "S5"]
        )

    def test_每段都是訓練在前測試在後且不重疊(self) -> None:
        rows = self.result.splits.sort_values("segment")
        for _, row in rows.iterrows():
            self.assertLess(row["train_end"], row["validation_start"])
            self.assertLess(row["validation_end"], row["test_start"])
            self.assertLessEqual(row["test_start"], row["test_end"])
        starts = list(rows["test_start"])
        self.assertEqual(starts, sorted(starts))
        for earlier, later in zip(rows.iloc[:-1].itertuples(), rows.iloc[1:].itertuples()):
            self.assertLessEqual(earlier.test_end, later.test_start)

    def test_extrapolation_share_is_reported_per_segment(self) -> None:
        shares = self.result.splits["extrapolation_share"]
        self.assertEqual(len(shares), 5)
        self.assertTrue(((shares >= 0.0) & (shares <= 1.0)).all())

    def test_metrics_and_predictions_carry_the_segment(self) -> None:
        self.assertEqual(self.result.metrics["segment"].nunique(), 5)
        self.assertEqual(self.result.predictions["segment"].nunique(), 5)
        self.assertEqual(self.result.importance["segment"].nunique(), 5)

    def test_coefficients_come_from_the_last_segment_only(self) -> None:
        # 每台機台每個特徵只有一列，方便沿用既有的 set_index("feature")。
        self.assertEqual(len(self.result.formulas), 1)
        counts = self.result.coefficients.groupby("feature").size()
        self.assertTrue((counts == 1).all())
        last = self.result.splits.iloc[-1]
        self.assertEqual(
            int(self.result.formulas.loc[0, "n_train"]), int(last["train_rows"])
        )

    def test_cumulative_window_grows_but_fixed_window_does_not(self) -> None:
        growing = list(self.result.splits["train_rows"])
        self.assertEqual(growing, sorted(growing))
        self.assertGreater(growing[-1], growing[0])

        fixed = fit_model_validation(
            long_frame(),
            "elec_kw",
            ["cwrt", "oa_t"],
            "15min",
            4,
            rolling_cfg(training_window=10),
        )
        widths = list(fixed.splits["train_rows"])
        self.assertLess(max(widths) - min(widths), 0.1 * max(widths))


class RollingFallbackTests(unittest.TestCase):
    def test_short_period_falls_back_to_a_single_split_with_a_warning(self) -> None:
        result = fit_model_validation(
            linear_frame(), "elec_kw", ["cwrt", "oa_t"], "15min", 4, rolling_cfg()
        )
        self.assertEqual(list(result.splits["segment"]), ["single"])
        self.assertTrue(any("退回單次切分" in text for text in result.warnings))

    def test_missing_segments_are_reported_rather_than_dropped_silently(self) -> None:
        # 只有前半段有資料，後半段等同機台停機。
        frame = long_frame(days=40)
        result = fit_model_validation(
            frame,
            "elec_kw",
            ["cwrt", "oa_t"],
            "15min",
            4,
            rolling_cfg(segment_days=6, n_segments=8),
        )
        produced = len(result.splits)
        self.assertLess(produced, 8)
        self.assertTrue(
            any("資料不足" in text and "實際驗證" in text for text in result.warnings)
        )


class RollingComparisonTests(unittest.TestCase):
    def test_comparison_aggregates_across_segments(self) -> None:
        result = fit_model_validation(
            long_frame(), "elec_kw", ["cwrt", "oa_t"], "15min", 4, rolling_cfg()
        )
        row = result.comparisons.iloc[0]
        self.assertEqual(int(row["n_segments"]), 5)
        self.assertLessEqual(int(row["n_comparable_segments"]), int(row["n_segments"]))
        self.assertGreaterEqual(float(row["mean_extrapolation_share"]), 0.0)
        self.assertLessEqual(int(row["xgb_better_segments"]), int(row["n_segments"]))

    def test_all_segments_extrapolating_makes_the_comparison_invalid(self) -> None:
        result = fit_model_validation(
            long_frame(), "elec_kw", ["cwrt", "oa_t"], "15min", 4, rolling_cfg()
        )
        strict = deepcopy(result.splits)
        strict["extrapolation_share"] = 1.0
        comparisons = _comparison_rows(
            result.metrics, strict, rolling_cfg()
        )
        self.assertIn("比較不成立", comparisons.loc[0, "interpretation"])


if __name__ == "__main__":
    unittest.main()
