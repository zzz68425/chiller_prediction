"""穩健性檢驗與 Dashboard 三塊的測試。

合成資料以已知係數產生，因此可以直接驗證方向、門檻與封鎖規則，
不依賴 raw/ 下的真實 BMS 檔案。
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.analysis.prepare import MACHINE_COL
from src.analysis.robustness import (
    CONFIDENCE_NONE,
    allowed_controls,
    build_suggestions,
    fit_coefficient_block,
    fit_dashboard_blocks,
    fit_trend_block,
    relative_variation,
    run_spec_curve,
    target_quality,
    theory_direction,
)
from src.preprocess.common import PROJECT_ROOT, load_config

CFG = load_config(PROJECT_ROOT / "config" / "analysis.yaml")


def _synthetic(days: int = 150, seed: int = 0) -> pd.DataFrame:
    """cwrt 為主要驅動、chst 幾乎固定；elec_kw 由已知係數生成。"""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-01", periods=days * 24 * 60, freq="1min")
    n = len(index)
    day_of_year = index.dayofyear.to_numpy(float)
    season = np.sin(2 * np.pi * day_of_year / 365.25)

    oa_t = 24.0 + 8.0 * season + rng.normal(0, 0.8, n)
    cwrt = 25.0 + 4.0 * season + rng.normal(0, 0.5, n)
    thermal_kw = 430.0 + rng.normal(0, 20.0, n)
    chst = 14.0 + rng.normal(0, 0.05, n)          # 幾乎不動：模擬未曾調整
    flow = 103.0 + rng.normal(0, 1.5, n)          # 有真實變動
    elec_kw = (
        -60.0
        + 0.02 * thermal_kw
        + 3.0 * cwrt                              # 正向，與理論一致
        + 0.3 * flow
        + rng.normal(0, 0.6, n)
    )
    cond_sat_t = cwrt + 4.0 + rng.normal(0, 0.3, n)
    refrigerant_lift = cond_sat_t - (chst - 1.2) + rng.normal(0, 0.2, n)
    refrigerant_pressure_delta = 0.25 * refrigerant_lift + rng.normal(0, 0.05, n)

    return pd.DataFrame(
        {
            MACHINE_COL: "CH4",
            "elec_kw": elec_kw,
            "thermal_kw": thermal_kw,
            "cwrt": cwrt,
            "chst": chst,
            "flow": flow,
            "oa_t": oa_t,
            "cond_sat_t": cond_sat_t,
            "refrigerant_lift": refrigerant_lift,
            "refrigerant_pressure_delta": refrigerant_pressure_delta,
        },
        index=index,
    )


class TheoryTableTests(unittest.TestCase):
    def test_theory_table_covers_every_primary_variable(self) -> None:
        table = CFG["theory_directions"]["elec_kw"]
        for variable in CFG["variables"]["primary"]:
            if variable == "elec_kw":
                continue
            self.assertIn(variable, table, f"{variable} 缺少理論方向")

    def test_direction_values_are_from_the_allowed_set(self) -> None:
        allowed = {"up", "down", "optimum", "ambiguous"}
        for target, table in CFG["theory_directions"].items():
            for variable, entry in table.items():
                self.assertIn(
                    entry["direction"], allowed, f"{target}.{variable} 方向值不合法"
                )

    def test_document_directions_are_transcribed_faithfully(self) -> None:
        self.assertEqual(theory_direction(CFG, "elec_kw", "chst")["direction"], "down")
        self.assertEqual(theory_direction(CFG, "elec_kw", "cwrt")["direction"], "up")
        self.assertEqual(theory_direction(CFG, "cop", "chst")["direction"], "up")
        self.assertEqual(theory_direction(CFG, "cop", "load_ratio")["direction"], "optimum")
        self.assertTrue(theory_direction(CFG, "elec_kw", "l_p")["conditional"])
        self.assertIsNone(theory_direction(CFG, "elec_kw", "not_a_column"))


class ControlSelectionTests(unittest.TestCase):
    def test_downstream_columns_never_become_controls(self) -> None:
        controls = allowed_controls(CFG, "cwrt")
        for banned in ("cond_sat_t", "refrigerant_lift", "refrigerant_pressure_delta"):
            self.assertNotIn(banned, controls)
        self.assertNotIn("cwrt", controls)
        self.assertIn("chst", controls)

    def test_pressure_delta_has_no_downstream_and_keeps_full_pool(self) -> None:
        controls = allowed_controls(CFG, "refrigerant_pressure_delta")
        self.assertEqual(
            set(controls),
            set(CFG["robustness"]["candidate_pool"]) - {"refrigerant_pressure_delta"},
        )


class CoefficientBlockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = _synthetic()

    def test_recovers_the_generating_coefficients(self) -> None:
        view = self.frame.resample("1h").mean(numeric_only=True).dropna()
        block = fit_coefficient_block(
            view, "elec_kw", ["cwrt", "chst", "flow"], "1h", "CH4", CFG
        )
        table = block.table.set_index("variable")
        self.assertAlmostEqual(table.loc["cwrt", "raw_coefficient"], 3.0, delta=0.15)
        self.assertAlmostEqual(table.loc["flow", "raw_coefficient"], 0.3, delta=0.10)
        self.assertAlmostEqual(table.loc["thermal_kw", "raw_coefficient"], 0.02, delta=0.02)
        self.assertGreater(block.adjusted_r_squared, 0.9)

    def test_formula_uses_chinese_labels_and_load_control_comes_first(self) -> None:
        view = self.frame.resample("1h").mean(numeric_only=True).dropna()
        block = fit_coefficient_block(view, "elec_kw", ["cwrt"], "1h", "CH4", CFG)
        self.assertTrue(block.formula.startswith("冰水主機電功率 ="))
        self.assertIn("冷卻水回水溫度", block.formula)
        self.assertEqual(block.table.loc[0, "role"], "load_control")
        self.assertEqual(block.table.loc[0, "variable"], "thermal_kw")

    def test_too_few_rows_is_rejected(self) -> None:
        view = self.frame.head(3).resample("1h").mean(numeric_only=True).dropna()
        with self.assertRaisesRegex(ValueError, "有效列不足"):
            fit_coefficient_block(view, "elec_kw", ["cwrt", "chst"], "1h", "CH4", CFG)


class TrendBlockTests(unittest.TestCase):
    def test_rolling_windows_are_stable_for_a_constant_generating_process(self) -> None:
        view = _synthetic().resample("1h").mean(numeric_only=True).dropna()
        trend = fit_trend_block(view, "elec_kw", ["cwrt", "flow"], "1h", CFG)
        self.assertGreater(len(trend.paths), 0)
        summary = trend.summary.set_index("variable")
        self.assertEqual(summary.loc["cwrt", "same_sign_share"], 1.0)
        self.assertGreater(summary.loc["cwrt", "n_windows"], 5)

    def test_short_period_returns_empty_tables_instead_of_raising(self) -> None:
        view = _synthetic(days=5).resample("1h").mean(numeric_only=True).dropna()
        trend = fit_trend_block(view, "elec_kw", ["cwrt"], "1h", CFG)
        self.assertTrue(trend.paths.empty)
        self.assertTrue(trend.summary.empty)


class VariationTests(unittest.TestCase):
    def test_fixed_setpoint_falls_below_the_threshold(self) -> None:
        view = _synthetic().resample("1h").mean(numeric_only=True).dropna()
        limit = float(CFG["robustness"]["thresholds"]["minimum_relative_variation"])
        self.assertLess(relative_variation(view, "chst"), limit)
        self.assertGreater(relative_variation(view, "cwrt"), limit)


class SuggestionGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = _synthetic()
        self.view = self.frame.resample("1h").mean(numeric_only=True).dropna()
        self.coefficients = fit_coefficient_block(
            self.view, "elec_kw", ["cwrt", "chst", "flow"], "1h", "CH4", CFG
        )
        self.trend = fit_trend_block(
            self.view, "elec_kw", ["cwrt", "chst", "flow"], "1h", CFG
        )
        self.spec = run_spec_curve(self.frame, "elec_kw", CFG)

    def test_unvaried_setpoint_is_blocked_with_a_plain_reason(self) -> None:
        block, _, _ = build_suggestions(
            self.view, "elec_kw", self.coefficients, self.spec, self.trend, CFG
        )
        card = block.cards.set_index("variable").loc["chst"]
        self.assertFalse(bool(card["available"]))
        self.assertEqual(card["confidence"], CONFIDENCE_NONE)
        self.assertIn("未曾調整", str(card["reason"]))
        self.assertTrue(np.isnan(float(card["power_low_pct"])))

    def test_theory_conflict_blocks_the_card(self) -> None:
        """把 cwrt 的理論方向翻成 down，估計為正號時必須被擋下。"""
        flipped = {
            **CFG,
            "theory_directions": {
                **CFG["theory_directions"],
                "elec_kw": {
                    **CFG["theory_directions"]["elec_kw"],
                    "cwrt": {"direction": "down"},
                },
            },
        }
        block, _, _ = build_suggestions(
            self.view, "elec_kw", self.coefficients, self.spec, self.trend, flipped
        )
        card = block.cards.set_index("variable").loc["cwrt"]
        self.assertFalse(bool(card["available"]))
        self.assertIn("理論", str(card["reason"]))

    def test_passing_variable_reports_a_signed_effect_range(self) -> None:
        block, _, _ = build_suggestions(
            self.view, "elec_kw", self.coefficients, self.spec, self.trend, CFG
        )
        card = block.cards.set_index("variable").loc["cwrt"]
        self.assertTrue(bool(card["available"]))
        # 係數為正、步階為 −1 °C，因此功率變化必為負，且 COP 上升。
        self.assertLess(float(card["power_high_pct"]), 0.0)
        self.assertLessEqual(float(card["power_low_pct"]), float(card["power_high_pct"]))
        self.assertGreater(float(card["cop_low"]), float(card["cop_before"]))

    def test_every_configured_suggestion_gets_a_card(self) -> None:
        block, _, _ = build_suggestions(
            self.view, "elec_kw", self.coefficients, self.spec, self.trend, CFG
        )
        self.assertEqual(
            set(block.cards["variable"]), set(CFG["robustness"]["suggestions"])
        )


class SpecCurveTests(unittest.TestCase):
    def test_spec_curve_reports_one_row_per_candidate(self) -> None:
        curve = run_spec_curve(_synthetic(days=60), "elec_kw", CFG)
        self.assertEqual(set(curve["variable"]), set(CFG["robustness"]["candidate_pool"]))

    def test_true_driver_is_sign_stable_across_every_spec(self) -> None:
        curve = run_spec_curve(_synthetic(days=60), "elec_kw", CFG).set_index("variable")
        self.assertEqual(curve.loc["cwrt", "same_sign_share"], 1.0)
        self.assertGreater(curve.loc["cwrt", "median_beta"], 0.0)
        self.assertGreater(curve.loc["cwrt", "n_specs"], 0)


class DashboardBlocksTests(unittest.TestCase):
    def test_end_to_end_produces_all_three_blocks(self) -> None:
        blocks = fit_dashboard_blocks(
            _synthetic(), "elec_kw", ["cwrt", "chst", "flow"], "1h", "CH4", CFG
        )
        self.assertFalse(blocks.coefficients.table.empty)
        self.assertFalse(blocks.trend.paths.empty)
        self.assertFalse(blocks.suggestions.cards.empty)
        self.assertFalse(blocks.audit.spec_curve.empty)
        self.assertTrue(any("不等於因果" in text for text in blocks.warnings))

    def test_load_control_cannot_be_the_target(self) -> None:
        with self.assertRaisesRegex(ValueError, "負載控制"):
            fit_dashboard_blocks(
                _synthetic(days=40), "thermal_kw", ["cwrt"], "1h", "CH4", CFG
            )

    def test_load_control_is_dropped_from_user_selected_predictors(self) -> None:
        blocks = fit_dashboard_blocks(
            _synthetic(days=60), "elec_kw", ["thermal_kw", "cwrt"], "1h", "CH4", CFG
        )
        roles = blocks.coefficients.table.set_index("variable")["role"]
        self.assertEqual(roles.loc["thermal_kw"], "load_control")
        self.assertEqual(int((roles == "load_control").sum()), 1)

    def test_unknown_machine_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "沒有機台"):
            fit_dashboard_blocks(
                _synthetic(days=40), "elec_kw", ["cwrt"], "1h", "CH9", CFG
            )


class TargetQualityTests(unittest.TestCase):
    def test_invalid_values_are_counted_but_never_removed(self) -> None:
        frame = _synthetic(days=40)
        frame["cop"] = frame["thermal_kw"] / frame["elec_kw"]
        frame.iloc[:5, frame.columns.get_loc("cop")] = 0.0
        frame.iloc[5:7, frame.columns.get_loc("cop")] = -12.0
        frame.iloc[7:9, frame.columns.get_loc("cop")] = 900.0
        report = target_quality(frame, "cop", CFG)
        self.assertEqual(report["n_invalid"], 9)
        self.assertEqual(report["n_rows"], len(frame))
        self.assertAlmostEqual(report["invalid_share"], 9 / len(frame), places=8)
        # 原始資料不得被更動。
        self.assertEqual(len(frame), 40 * 24 * 60)

    def test_target_without_limits_reports_nothing_invalid(self) -> None:
        report = target_quality(_synthetic(days=20), "elec_kw", CFG)
        self.assertEqual(report["n_invalid"], 0)
        self.assertEqual(report["invalid_share"], 0.0)


class UnconfirmedTargetTests(unittest.TestCase):
    """BMS COP 公式未確認前不得提供參數建議（問題 A）。"""

    def setUp(self) -> None:
        self.frame = _synthetic(days=120)
        self.frame["cop"] = self.frame["thermal_kw"] / self.frame["elec_kw"]
        self.view = self.frame.resample("1h").mean(numeric_only=True).dropna()

    def _blocks(self, target: str):
        coefficients = fit_coefficient_block(
            self.view, target, ["cwrt", "chst", "flow"], "1h", "CH4", CFG
        )
        trend = fit_trend_block(self.view, target, ["cwrt", "chst", "flow"], "1h", CFG)
        spec = run_spec_curve(self.frame, target, CFG)
        return build_suggestions(self.view, target, coefficients, spec, trend, CFG)

    def test_unconfirmed_target_blocks_every_card(self) -> None:
        block, _, _ = self._blocks("cop")
        self.assertFalse(block.cards["available"].any())
        for reason in block.cards["reason"]:
            self.assertIn("未確認", str(reason))

    def test_cop_conversion_is_omitted_when_the_target_is_cop(self) -> None:
        block, _, _ = self._blocks("cop")
        for column in ("cop_before", "cop_low", "cop_high"):
            self.assertTrue(block.cards[column].isna().all(), column)

    def test_power_target_keeps_the_cop_conversion(self) -> None:
        block, _, _ = self._blocks("elec_kw")
        available = block.cards[block.cards["available"]]
        self.assertGreater(len(available), 0)
        self.assertTrue(np.isfinite(available["cop_before"]).all())


class EffectIntervalTests(unittest.TestCase):
    """效益區間必須含建模選擇造成的變異，不能只用單一規格的信賴區間。"""

    def setUp(self) -> None:
        self.frame = _synthetic(days=120)
        self.view = self.frame.resample("1h").mean(numeric_only=True).dropna()
        self.coefficients = fit_coefficient_block(
            self.view, "elec_kw", ["cwrt", "chst", "flow"], "1h", "CH4", CFG
        )
        self.trend = fit_trend_block(
            self.view, "elec_kw", ["cwrt", "chst", "flow"], "1h", CFG
        )
        self.spec = run_spec_curve(self.frame, "elec_kw", CFG)

    def test_spec_curve_reports_raw_unit_percentiles(self) -> None:
        row = self.spec.set_index("variable").loc["cwrt"]
        for column in ("median_raw", "p5_raw", "p95_raw"):
            self.assertTrue(np.isfinite(float(row[column])), column)
        self.assertLessEqual(float(row["p5_raw"]), float(row["median_raw"]))
        self.assertLessEqual(float(row["median_raw"]), float(row["p95_raw"]))

    def test_interval_covers_both_the_hac_range_and_the_spec_range(self) -> None:
        block, _, _ = build_suggestions(
            self.view, "elec_kw", self.coefficients, self.spec, self.trend, CFG
        )
        card = block.cards.set_index("variable").loc["cwrt"]
        self.assertTrue(bool(card["available"]))
        step = float(card["step"])
        base = self.coefficients.target_mean
        low = float(card["power_low_pct"]) / 100.0 * base
        high = float(card["power_high_pct"]) / 100.0 * base
        span = (min(low, high), max(low, high))

        coefficient = self.coefficients.table.set_index("variable").loc["cwrt"]
        spec_row = self.spec.set_index("variable").loc["cwrt"]
        for value in (
            float(coefficient["ci_low"]),
            float(coefficient["ci_high"]),
            float(spec_row["p5_raw"]),
            float(spec_row["p95_raw"]),
        ):
            delta = value * step
            self.assertGreaterEqual(delta, span[0] - 1e-9)
            self.assertLessEqual(delta, span[1] + 1e-9)


if __name__ == "__main__":
    unittest.main()
