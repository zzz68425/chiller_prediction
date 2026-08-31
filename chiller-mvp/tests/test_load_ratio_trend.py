"""電功率負載率公式曲線測試。"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.load_ratio_trend import (
    fit_power_load_ratio_trend,
    parameter_power_load_ratio_support,
)
from src.preprocess.common import load_config


ROOT = Path(__file__).resolve().parents[1]


def _frame(rows: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(57)
    index = pd.date_range("2026-01-01", periods=rows, freq="1min")
    thermal = rng.uniform(380.0, 520.0, rows)
    power = rng.uniform(45.0, 95.0, rows)
    return pd.DataFrame(
        {
            "machine": "CH4",
            "thermal_kw": thermal,
            "elec_kw": power,
            "cop": -999.0,
            # 故意給錯值；公式檢視必須依彙整後 elec_kw / 118 重新建立。
            "load_ratio": -999.0,
        },
        index=index,
    )


class PowerLoadRatioTrendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config(ROOT / "config" / "analysis.yaml")
        cls.frame = _frame()
        cls.support = parameter_power_load_ratio_support(
            cls.frame, "elec_kw", "CH4", cls.cfg, frequency="1min"
        )

    def test_power_curve_is_the_exact_118_kw_identity(self) -> None:
        result = fit_power_load_ratio_trend(
            self.frame,
            "elec_kw",
            "CH4",
            self.support.load_median,
            self.cfg,
            frequency="1min",
        )
        np.testing.assert_allclose(
            result.curve["predicted"],
            118.0 * result.curve["parameter_value"],
        )
        self.assertEqual(result.power_reference_kw, 118.0)
        self.assertEqual(result.trend, "單調上升")
        self.assertIn("非模型", result.source_label)

    def test_cop_curve_uses_fixed_load_and_the_same_power_identity(self) -> None:
        result = fit_power_load_ratio_trend(
            self.frame,
            "cop",
            "CH4",
            self.support.load_median,
            self.cfg,
            frequency="1min",
        )
        expected = result.fixed_load_kw / (
            118.0 * result.curve["parameter_value"]
        )
        np.testing.assert_allclose(result.curve["predicted"], expected)
        self.assertEqual(result.trend, "單調下降")
        self.assertLess(result.net_change, 0.0)

    def test_fixed_load_outside_support_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "資料支撐"):
            fit_power_load_ratio_trend(
                self.frame,
                "elec_kw",
                "CH4",
                self.support.load_high + 1.0,
                self.cfg,
                frequency="1min",
            )


if __name__ == "__main__":
    unittest.main()
