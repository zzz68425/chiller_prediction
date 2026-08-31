"""同製冷量 XGBoost 單參數趨勢測試。"""

from __future__ import annotations

import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.xgb_trend import (
    fit_parameter_xgb_trend,
    parameter_xgb_support,
)
from src.preprocess.common import load_config


ROOT = Path(__file__).resolve().parents[1]


def _fast_cfg() -> dict:
    cfg = deepcopy(load_config(ROOT / "config" / "analysis.yaml"))
    cfg["model_validation"]["validation_mode"] = "rolling"
    cfg["model_validation"]["rolling"].update(
        {
            "segment_days": 5,
            "n_segments": 4,
            "validation_days": 2,
            "minimum_train_rows": 200,
            "minimum_test_rows": 100,
            "minimum_segments": 2,
        }
    )
    cfg["model_validation"]["xgboost"].update(
        {
            "n_estimators": 120,
            "learning_rate": 0.08,
            "early_stopping_rounds": 15,
            "n_jobs": 1,
        }
    )
    cfg["robustness"]["xgb_trend"].update(
        {
            "minimum_rows": 300,
            "minimum_rows_per_split": 50,
            "minimum_comparable_segments": 2,
        }
    )
    return cfg


def _frame(days: int = 45) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = days * 24 * 4
    index = pd.date_range("2026-01-01", periods=rows, freq="15min")
    thermal = rng.uniform(360.0, 520.0, rows)
    cwrt = rng.uniform(20.0, 30.0, rows)
    power = 8.0 + 0.08 * thermal + 2.7 * cwrt
    power += 0.10 * (cwrt - 25.0) ** 2 + rng.normal(0.0, 0.25, rows)
    return pd.DataFrame(
        {
            "machine": "CH4",
            "thermal_kw": thermal,
            "elec_kw": power,
            # 故意放錯 BMS COP；此模型必須使用彙整後的 thermal_kw / elec_kw。
            "cop": -999.0,
            "cwrt": cwrt,
        },
        index=index,
    )


class XgbTrendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = _fast_cfg()
        cls.frame = _frame()
        cls.support = parameter_xgb_support(
            cls.frame,
            "elec_kw",
            "cwrt",
            "CH4",
            cls.cfg,
            frequency="15min",
        )
        cls.power_result = fit_parameter_xgb_trend(
            cls.frame,
            "elec_kw",
            "cwrt",
            "CH4",
            cls.support.load_median,
            cls.cfg,
            frequency="15min",
        )

    def test_curve_uses_only_supported_range_and_rolling_validation(self) -> None:
        result = self.power_result
        self.assertEqual(result.n_rows, self.support.n_rows)
        self.assertEqual(len(result.curve), 61)
        self.assertEqual(result.n_segments, 4)
        self.assertGreaterEqual(result.n_comparable_segments, 2)
        self.assertTrue(result.validated, result.validation_message)
        self.assertIn("rolling", result.validation_message)
        self.assertGreater(result.test_r_squared, 0.0)
        self.assertGreater(
            result.curve.iloc[-1]["predicted"],
            result.curve.iloc[0]["predicted"],
        )
        self.assertGreater(result.predictor_low, float(self.frame["cwrt"].min()))
        self.assertLess(result.predictor_high, float(self.frame["cwrt"].max()))

    def test_cop_is_derived_from_the_same_predicted_power_curve(self) -> None:
        result = fit_parameter_xgb_trend(
            self.frame,
            "cop",
            "cwrt",
            "CH4",
            self.support.load_median,
            self.cfg,
            frequency="15min",
        )
        expected = result.fixed_load_kw / result.curve["predicted_power"]
        np.testing.assert_allclose(result.curve["predicted"], expected)
        self.assertTrue(result.curve["predicted"].between(0.0, 30.0).all())
        self.assertIn("預測電功率", result.source_label)
        self.assertLess(result.net_change, 0.0)

    def test_fixed_load_outside_observed_support_is_rejected_before_fit(self) -> None:
        with self.assertRaisesRegex(ValueError, "訓練支撐"):
            fit_parameter_xgb_trend(
                self.frame,
                "elec_kw",
                "cwrt",
                "CH4",
                self.support.load_high + 1.0,
                self.cfg,
                frequency="15min",
            )


if __name__ == "__main__":
    unittest.main()
