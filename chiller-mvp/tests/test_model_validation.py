"""多元 OLS / XGBoost 共用時間切分與固定負載情境測試。"""

from __future__ import annotations

import unittest
from copy import deepcopy

import numpy as np
import pandas as pd

from src.analysis.model_validation import (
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


if __name__ == "__main__":
    unittest.main()
