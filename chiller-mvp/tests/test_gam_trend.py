from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.gam_trend import (
    fit_parameter_gam_trend,
    parameter_gam_support,
)
from src.preprocess.common import load_config


ROOT = Path(__file__).resolve().parents[1]


def _frame(rows: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    index = pd.date_range("2026-01-01", periods=rows, freq="1min")
    thermal = rng.uniform(360.0, 520.0, rows)
    cwrt = rng.uniform(20.0, 30.0, rows)
    power = 8.0 + 0.08 * thermal + 2.7 * cwrt + rng.normal(0.0, 0.35, rows)
    return pd.DataFrame(
        {
            "machine": "CH4",
            "thermal_kw": thermal,
            "elec_kw": power,
            # 故意放錯誤 BMS COP；看板用 GAM 必須改算 thermal_kw / elec_kw。
            "cop": -999.0,
            "cwrt": cwrt,
        },
        index=index,
    )


class GamTrendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config(ROOT / "config" / "analysis.yaml")
        cls.frame = _frame()

    def test_support_and_curve_use_the_same_complete_case(self) -> None:
        support = parameter_gam_support(
            self.frame, "elec_kw", "cwrt", "CH4", self.cfg, frequency="1min"
        )
        result = fit_parameter_gam_trend(
            self.frame,
            "elec_kw",
            "cwrt",
            "CH4",
            support.load_median,
            self.cfg,
            frequency="1min",
        )
        self.assertEqual(result.n_rows, support.n_rows)
        self.assertEqual(len(result.curve), 61)
        self.assertGreater(result.curve.iloc[-1]["predicted"], result.curve.iloc[0]["predicted"])
        self.assertEqual(result.trend, "單調上升")
        self.assertGreater(result.predictor_low, float(self.frame["cwrt"].min()))
        self.assertLess(result.predictor_high, float(self.frame["cwrt"].max()))

    def test_fixed_load_changes_the_absolute_prediction(self) -> None:
        support = parameter_gam_support(
            self.frame, "elec_kw", "cwrt", "CH4", self.cfg, frequency="1min"
        )
        low = fit_parameter_gam_trend(
            self.frame,
            "elec_kw",
            "cwrt",
            "CH4",
            support.load_low,
            self.cfg,
            frequency="1min",
        )
        high = fit_parameter_gam_trend(
            self.frame,
            "elec_kw",
            "cwrt",
            "CH4",
            support.load_high,
            self.cfg,
            frequency="1min",
        )
        self.assertGreater(high.reference_prediction, low.reference_prediction)

    def test_cop_uses_calculated_ratio_instead_of_bms_column(self) -> None:
        support = parameter_gam_support(
            self.frame, "cop", "cwrt", "CH4", self.cfg, frequency="1min"
        )
        result = fit_parameter_gam_trend(
            self.frame,
            "cop",
            "cwrt",
            "CH4",
            support.load_median,
            self.cfg,
            frequency="1min",
        )
        self.assertIn("thermal_kw / elec_kw", result.source_label)
        self.assertTrue(result.curve["predicted"].between(0.0, 30.0).all())

    def test_fixed_load_outside_observed_support_is_rejected(self) -> None:
        support = parameter_gam_support(
            self.frame, "elec_kw", "cwrt", "CH4", self.cfg, frequency="1min"
        )
        with self.assertRaisesRegex(ValueError, "資料支撐"):
            fit_parameter_gam_trend(
                self.frame,
                "elec_kw",
                "cwrt",
                "CH4",
                support.load_high + 1.0,
                self.cfg,
                frequency="1min",
            )


if __name__ == "__main__":
    unittest.main()
