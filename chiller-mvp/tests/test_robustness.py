"""穩健性檢驗與 Dashboard 三塊的測試。

合成資料以已知係數產生，因此可以直接驗證方向、門檻與封鎖規則，
不依賴 raw/ 下的真實 BMS 檔案。
"""

from __future__ import annotations

import unittest
from copy import deepcopy

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.analysis.prepare import MACHINE_COL
from src.analysis.robustness import (
    CONFIDENCE_NONE,
    THEORY_MATCH,
    THEORY_UNDETERMINED,
    allowed_controls,
    build_suggestions,
    candidate_pool,
    fit_coefficient_block,
    fit_dashboard_blocks,
    fit_load_conditioned_trend_block,
    fit_trend_block,
    prepare_parameter_view,
    relative_variation,
    run_load_conditioned_effects,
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
    evap_sat_t = chst - 1.2 + rng.normal(0, 0.15, n)
    refrigerant_lift = cond_sat_t - evap_sat_t
    l_p = 0.28 * evap_sat_t + rng.normal(0, 0.03, n)
    h_p = 0.22 * cond_sat_t + rng.normal(0, 0.04, n)
    # 衍生欄位以恆等式產生，才能實際考驗恆等式家族的過濾。
    chw_delta_t = 4.0 + rng.normal(0, 0.2, n)
    chrt = chst + chw_delta_t
    cw_delta_t = (thermal_kw + elec_kw) / (170.0 * 1.163) + rng.normal(0, 0.05, n)
    cwst = cwrt + cw_delta_t

    return pd.DataFrame(
        {
            MACHINE_COL: "CH4",
            "elec_kw": elec_kw,
            "thermal_kw": thermal_kw,
            "cwrt": cwrt,
            "cwst": cwst,
            "cw_delta_t": cw_delta_t,
            "chst": chst,
            "chrt": chrt,
            "chw_delta_t": chw_delta_t,
            "flow": flow,
            "h_p": h_p,
            "l_p": l_p,
            "refrigerant_pressure_delta": h_p - l_p,
            "refrigerant_compression_ratio": h_p / l_p,
            "cond_sat_t": cond_sat_t,
            "evap_sat_t": evap_sat_t,
            "refrigerant_lift": refrigerant_lift,
            "oa_t": oa_t,
        },
        index=index,
    )


def fast_spec_cfg() -> dict:
    """縮小規格空間讓測試跑得快：只留一個頻率、不加季節諧波。

    候選池與 downstream／恆等式規則維持正式設定，因此邏輯仍被完整考驗；
    被砍掉的只有「頻率 × 季節」這兩個與規則無關的維度。
    """
    cfg = deepcopy(CFG)
    cfg["robustness"]["spec_curve"].update(
        {"frequencies": ["6h"], "season_options": [False], "minimum_rows": 40}
    )
    return cfg

class TheoryTableTests(unittest.TestCase):
    def test_pressure_delta_inherits_pressure_unit(self) -> None:
        metadata = CFG["variables"]["metadata"]
        self.assertEqual(
            metadata["refrigerant_pressure_delta"]["unit"], metadata["h_p"]["unit"]
        )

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

    def test_target_downstream_is_excluded_from_pool_and_controls(self) -> None:
        # 冷卻水溫差由熱平衡直接含有功率，估 elec_kw 時不可當焦點也不可當控制。
        pool = candidate_pool(CFG, "elec_kw")
        self.assertNotIn("cw_delta_t", pool)
        self.assertNotIn("cw_delta_t", allowed_controls(CFG, "cwrt", "elec_kw"))
        # 計算 COP 也含功率，所以冷卻水溫差仍不能解讀成可調參數效果。
        self.assertNotIn("cw_delta_t", candidate_pool(CFG, "cop"))
        self.assertNotIn("elec_kw", candidate_pool(CFG, "cop"))

    def test_identity_families_never_appear_three_at_a_time(self) -> None:
        curve = run_spec_curve(_synthetic(days=40), "elec_kw", fast_spec_cfg())
        self.assertGreater(len(curve), 7)
        # chrt = chst + chw_delta_t 三者同時出現會是精確線性重複。
        controls = allowed_controls(CFG, "chrt", "elec_kw")
        self.assertIn("chst", controls)
        self.assertNotIn("chw_delta_t", controls)

    def test_missing_columns_are_skipped_instead_of_raising(self) -> None:
        frame = _synthetic(days=30).drop(columns=["h_p", "l_p", "cwst"])
        curve = run_spec_curve(frame, "elec_kw", fast_spec_cfg())
        for absent in ("h_p", "l_p", "cwst"):
            self.assertNotIn(absent, set(curve["variable"]))
        self.assertIn("cwrt", set(curve["variable"]))


class LoadConditionedEffectTests(unittest.TestCase):
    def test_load_bins_recover_direction_under_nonlinear_load_confounding(self) -> None:
        """單一線性負載項會翻號；窄分箱仍應找回參數的正向效果。"""
        rng = np.random.default_rng(4)
        n = 180 * 24
        index = pd.date_range("2026-01-01", periods=n, freq="1h")
        load = rng.uniform(300.0, 500.0, n)
        predictor = 20.0 + 0.002 * (load - 400.0) ** 2 + rng.normal(0, 2.0, n)
        target = (
            200.0
            - 0.01 * (load - 400.0) ** 2
            + 3.0 * predictor
            + rng.normal(0, 0.8, n)
        )
        frame = pd.DataFrame(
            {"thermal_kw": load, "elec_kw": target, "test_parameter": predictor},
            index=index,
        )

        # 舊方法只放一條線性的製冷量控制，會把真實正向效果估成負向。
        design = pd.DataFrame({"load": load, "parameter": predictor}, index=index)
        naive = sm.OLS(target, sm.add_constant(design)).fit()
        self.assertLess(float(naive.params["parameter"]), 0.0)

        result = run_load_conditioned_effects(
            frame, "elec_kw", ["test_parameter"], CFG
        ).iloc[0]
        self.assertEqual(result["status"], "ok")
        self.assertGreater(float(result["median_raw"]), 2.0)
        self.assertGreater(float(result["median_ci_low_raw"]), 0.0)

    def test_unrelated_missing_column_does_not_change_an_effect(self) -> None:
        """每個參數要用自己的 complete-case，不能被未選參數的缺值刪列。"""
        view = _synthetic(days=45).resample("1h").mean(numeric_only=True)
        original = run_load_conditioned_effects(
            view, "elec_kw", ["cwrt", "flow"], CFG
        ).set_index("variable")
        damaged = view.copy()
        damaged.loc[damaged.index[::2], "flow"] = np.nan
        changed = run_load_conditioned_effects(
            damaged, "elec_kw", ["cwrt", "flow"], CFG
        ).set_index("variable")
        self.assertAlmostEqual(
            float(original.loc["cwrt", "median_raw"]),
            float(changed.loc["cwrt", "median_raw"]),
            places=12,
        )
        self.assertEqual(
            int(original.loc["cwrt", "n_rows"]), int(changed.loc["cwrt", "n_rows"])
        )

    def test_dashboard_cop_is_calculated_after_resampling(self) -> None:
        frame = _synthetic(days=30)
        frame["cop"] = 999.0  # 模擬來源未確認的 BMS 極端值
        view = frame.resample("1h").mean(numeric_only=True).dropna()
        prepared, report = prepare_parameter_view(view, "cop", CFG)
        expected = prepared["thermal_kw"] / prepared["elec_kw"]
        np.testing.assert_allclose(prepared["cop"], expected, rtol=0.0, atol=1e-12)
        self.assertEqual(report["analysis_source"], "calculated_ratio")
        self.assertEqual(int(report["observed_target_invalid"]), len(view))

    def test_trend_is_invariant_to_other_selected_parameters(self) -> None:
        view = _synthetic(days=90).resample("1h").mean(numeric_only=True).dropna()
        alone = fit_load_conditioned_trend_block(
            view, "elec_kw", ["cwrt"], "1h", CFG
        ).paths
        together = fit_load_conditioned_trend_block(
            view, "elec_kw", ["cwrt", "flow"], "1h", CFG
        ).paths
        a = alone[alone["variable"].eq("cwrt")].reset_index(drop=True)
        b = together[together["variable"].eq("cwrt")].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)


class CoefficientBlockTests(unittest.TestCase):
    """① 的數字改由規格曲線的中位數提供，不再是任何單一規格的擬合。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = fast_spec_cfg()
        cls.frame = _synthetic(days=90)
        cls.view = cls.frame.resample("6h").mean(numeric_only=True).dropna()
        cls.curve = run_spec_curve(cls.frame, "elec_kw", cls.cfg)
        cls.block = fit_coefficient_block(
            cls.view, "elec_kw", ["cwrt", "chst", "flow"], cls.curve, "CH4", cls.cfg
        )

    def test_recovers_the_generating_coefficients(self) -> None:
        table = self.block.table.set_index("variable")
        self.assertAlmostEqual(table.loc["cwrt", "median_raw"], 3.0, delta=0.30)
        self.assertAlmostEqual(table.loc["flow", "median_raw"], 0.3, delta=0.15)

    def test_median_lies_inside_its_own_spec_range(self) -> None:
        for _, row in self.block.table.iterrows():
            if not np.isfinite(row["median_raw"]):
                continue
            self.assertLessEqual(row["p5_raw"], row["median_raw"] + 1e-9)
            self.assertGreaterEqual(row["p95_raw"], row["median_raw"] - 1e-9)

    def test_load_control_is_not_listed_as_an_analysed_parameter(self) -> None:
        # 負載控制永遠是控制變數，規格曲線沒有它的係數。
        self.assertNotIn("thermal_kw", set(self.block.table["variable"]))

    def test_block_reports_no_equation(self) -> None:
        # 每個數字來自不同的一組規格，拼不成一條可代入的迴歸式。
        self.assertFalse(hasattr(self.block, "formula"))
        self.assertGreater(self.block.n_specs_total, 0)

    def test_theory_verdict_matches_the_sign_of_the_median(self) -> None:
        table = self.block.table.set_index("variable")
        self.assertEqual(table.loc["cwrt", "verdict"], THEORY_MATCH)

    def test_near_constant_parameter_is_undetermined(self) -> None:
        # chst 在合成資料裡幾乎不動，不該給出可照做的數字。
        table = self.block.table.set_index("variable")
        self.assertTrue(bool(table.loc["chst", "undetermined"]))
        self.assertEqual(table.loc["chst", "verdict"], THEORY_UNDETERMINED)
        self.assertNotEqual(table.loc["chst", "undetermined_reason"], "")

    def test_block_is_invariant_to_which_parameters_are_selected(self) -> None:
        """① 的數字只取決於參數自己那組規格，不受選單裡還有誰影響。"""
        alone = fit_coefficient_block(
            self.view, "elec_kw", ["cwrt"], self.curve, "CH4", self.cfg
        )
        together = self.block.table.set_index("variable").loc["cwrt"]
        single = alone.table.set_index("variable").loc["cwrt"]
        for column in ("median_raw", "p5_raw", "p95_raw", "median_beta", "verdict"):
            self.assertEqual(single[column], together[column], column)
        # 建議卡的分母也不能跟著選單漂移。
        self.assertEqual(alone.n_rows, self.block.n_rows)
        self.assertAlmostEqual(alone.target_mean, self.block.target_mean, places=9)
        self.assertAlmostEqual(
            alone.load_to_target_median, self.block.load_to_target_median, places=9
        )

    def test_too_few_rows_is_rejected(self) -> None:
        view = self.frame.head(3).resample("6h").mean(numeric_only=True).dropna()
        with self.assertRaisesRegex(ValueError, "有效列不足"):
            fit_coefficient_block(
                view.iloc[0:0], "elec_kw", ["cwrt"], self.curve, "CH4", self.cfg
            )


class SpecCurveIntervalTests(unittest.TestCase):
    def test_representative_hac_interval_brackets_the_median(self) -> None:
        """代表規格的 HAC 區間必含它自己的點估計，也就是中位數。"""
        curve = run_spec_curve(_synthetic(days=90), "elec_kw", fast_spec_cfg())
        fitted = curve[curve["n_specs"] > 0]
        self.assertGreater(len(fitted), 0)
        self.assertTrue((fitted["median_ci_low_raw"] <= fitted["median_raw"] + 1e-9).all())
        self.assertTrue((fitted["median_ci_high_raw"] >= fitted["median_raw"] - 1e-9).all())

    def test_representative_interval_does_not_grow_with_the_spec_count(self) -> None:
        """抽樣區間取自單一代表規格，不會因為規格變多就變寬。"""
        frame = _synthetic(days=90)
        narrow = fast_spec_cfg()
        wide = deepcopy(narrow)
        wide["robustness"]["spec_curve"]["max_controls"] = 2
        narrow["robustness"]["spec_curve"]["max_controls"] = 0
        a = run_spec_curve(frame, "elec_kw", narrow).set_index("variable").loc["cwrt"]
        b = run_spec_curve(frame, "elec_kw", wide).set_index("variable").loc["cwrt"]
        self.assertGreater(int(b["n_specs"]), int(a["n_specs"]))
        span_a = float(a["median_ci_high_raw"] - a["median_ci_low_raw"])
        span_b = float(b["median_ci_high_raw"] - b["median_ci_low_raw"])
        self.assertLess(span_b, span_a * 3.0)


class TrendBlockTests(unittest.TestCase):
    def test_rolling_windows_are_stable_for_a_constant_generating_process(self) -> None:
        view = _synthetic(days=90).resample("1h").mean(numeric_only=True).dropna()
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
        view = _synthetic(days=90).resample("1h").mean(numeric_only=True).dropna()
        limit = float(CFG["robustness"]["thresholds"]["minimum_relative_variation"])
        self.assertLess(relative_variation(view, "chst"), limit)
        self.assertGreater(relative_variation(view, "cwrt"), limit)


class SuggestionGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = _synthetic(days=90)
        self.view = self.frame.resample("1h").mean(numeric_only=True).dropna()
        self.spec = run_spec_curve(self.frame, "elec_kw", fast_spec_cfg())
        self.coefficients = fit_coefficient_block(
            self.view, "elec_kw", ["cwrt", "chst", "flow"], self.spec, "CH4", CFG
        )
        self.trend = fit_trend_block(
            self.view, "elec_kw", ["cwrt", "chst", "flow"], "1h", CFG
        )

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

    def test_ambiguous_theory_never_becomes_an_actionable_card(self) -> None:
        ambiguous = deepcopy(CFG)
        ambiguous["theory_directions"]["elec_kw"]["cwrt"] = {
            "direction": "ambiguous"
        }
        block, _, _ = build_suggestions(
            self.view,
            "elec_kw",
            self.coefficients,
            self.spec,
            self.trend,
            ambiguous,
        )
        card = block.cards.set_index("variable").loc["cwrt"]
        self.assertFalse(bool(card["available"]))
        self.assertIn("未定", str(card["reason"]))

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
        curve = run_spec_curve(_synthetic(days=45), "elec_kw", fast_spec_cfg())
        self.assertEqual(set(curve["variable"]), set(candidate_pool(CFG, "elec_kw")))

    def test_true_driver_is_sign_stable_across_every_spec(self) -> None:
        curve = run_spec_curve(_synthetic(days=45), "elec_kw", fast_spec_cfg()).set_index("variable")
        self.assertEqual(curve.loc["cwrt", "same_sign_share"], 1.0)
        self.assertGreater(curve.loc["cwrt", "median_beta"], 0.0)
        self.assertGreater(curve.loc["cwrt", "n_specs"], 0)


class DashboardBlocksTests(unittest.TestCase):
    def test_end_to_end_produces_all_three_blocks(self) -> None:
        blocks = fit_dashboard_blocks(
            _synthetic(days=90), "elec_kw", ["cwrt", "chst", "flow"], "1h", "CH4", fast_spec_cfg()
        )
        self.assertFalse(blocks.coefficients.table.empty)
        self.assertFalse(blocks.trend.paths.empty)
        self.assertFalse(blocks.suggestions.cards.empty)
        self.assertFalse(blocks.audit.spec_curve.empty)
        self.assertTrue(any("不等於因果" in text for text in blocks.warnings))

    def test_selecting_a_variable_with_its_downstream_warns(self) -> None:
        blocks = fit_dashboard_blocks(
            _synthetic(days=60),
            "elec_kw",
            ["cwrt", "cond_sat_t", "refrigerant_lift"],
            "1h",
            "CH4",
            fast_spec_cfg(),
        )
        hits = [text for text in blocks.warnings if "下游" in text]
        self.assertEqual(len(hits), 1)
        self.assertIn("冷卻水回水溫度", hits[0])
        self.assertIn("冷媒冷凝飽和溫度", hits[0])

    def test_default_selection_does_not_warn(self) -> None:
        """預設選擇不可觸發下游警告，否則會造成警告疲勞。"""
        blocks = fit_dashboard_blocks(
            _synthetic(days=60),
            "elec_kw",
            ["cwrt", "chst", "flow", "oa_t"],
            "1h",
            "CH4",
            fast_spec_cfg(),
        )
        self.assertEqual([text for text in blocks.warnings if "下游" in text], [])

    def test_non_actionable_upstream_does_not_warn(self) -> None:
        """外氣溫的下游是冷卻水回水溫，但它不可調，不需要提示。"""
        blocks = fit_dashboard_blocks(
            _synthetic(days=60), "elec_kw", ["oa_t", "cwrt"], "1h", "CH4", fast_spec_cfg()
        )
        self.assertEqual([text for text in blocks.warnings if "下游" in text], [])

    def test_load_control_cannot_be_the_target(self) -> None:
        with self.assertRaisesRegex(ValueError, "負載控制"):
            fit_dashboard_blocks(
                _synthetic(days=40), "thermal_kw", ["cwrt"], "1h", "CH4", CFG
            )

    def test_load_control_is_dropped_from_user_selected_predictors(self) -> None:
        blocks = fit_dashboard_blocks(
            _synthetic(days=60), "elec_kw", ["thermal_kw", "cwrt"], "1h", "CH4", fast_spec_cfg()
        )
        # 負載控制永遠是控制變數，規格曲線沒有它的係數，因此不會出現在 ① 的表裡。
        listed = set(blocks.coefficients.table["variable"])
        self.assertNotIn("thermal_kw", listed)
        self.assertIn("cwrt", listed)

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
        self.frame = _synthetic(days=90)
        self.frame["cop"] = self.frame["thermal_kw"] / self.frame["elec_kw"]
        self.view = self.frame.resample("1h").mean(numeric_only=True).dropna()

    def _blocks(self, target: str):
        spec = run_spec_curve(self.frame, target, fast_spec_cfg())
        coefficients = fit_coefficient_block(
            self.view, target, ["cwrt", "chst", "flow"], spec, "CH4", CFG
        )
        trend = fit_trend_block(self.view, target, ["cwrt", "chst", "flow"], "1h", CFG)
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

    def test_cop_baseline_uses_the_median_of_the_per_row_ratio(self) -> None:
        """基準是每列比值的中位數，不是均值之比。"""
        spec = run_spec_curve(self.frame, "elec_kw", fast_spec_cfg())
        coefficients = fit_coefficient_block(
            self.view, "elec_kw", ["cwrt", "chst", "flow"], spec, "CH4", CFG
        )
        block, _, _ = self._blocks("elec_kw")
        available = block.cards[block.cards["available"]]
        self.assertGreater(len(available), 0)
        for value in available["cop_before"]:
            self.assertAlmostEqual(
                float(value), coefficients.load_to_target_median, places=6
            )

    def test_changing_the_baseline_leaves_the_relative_gain_untouched(self) -> None:
        """換基準只移動絕對水準；模型算出來的提升比例必須一模一樣。"""
        legacy = deepcopy(CFG)
        legacy["robustness"]["targets"]["elec_kw"]["cop_baseline"] = "mean_ratio"
        spec = run_spec_curve(self.frame, "elec_kw", fast_spec_cfg())
        coefficients = fit_coefficient_block(
            self.view, "elec_kw", ["cwrt", "chst", "flow"], spec, "CH4", CFG
        )
        trend = fit_trend_block(self.view, "elec_kw", ["cwrt", "chst", "flow"], "1h", CFG)
        new, _, _ = build_suggestions(
            self.view, "elec_kw", coefficients, spec, trend, CFG
        )
        old, _, _ = build_suggestions(
            self.view, "elec_kw", coefficients, spec, trend, legacy
        )
        new_rows = new.cards[new.cards["available"]].set_index("variable")
        old_rows = old.cards[old.cards["available"]].set_index("variable")
        self.assertGreater(len(new_rows), 0)
        self.assertNotAlmostEqual(
            float(new_rows["cop_before"].iloc[0]),
            float(old_rows["cop_before"].iloc[0]),
            places=6,
        )
        for variable in new_rows.index:
            for bound in ("cop_low", "cop_high"):
                self.assertAlmostEqual(
                    float(new_rows.loc[variable, bound])
                    / float(new_rows.loc[variable, "cop_before"]),
                    float(old_rows.loc[variable, bound])
                    / float(old_rows.loc[variable, "cop_before"]),
                    places=9,
                )


class EffectIntervalTests(unittest.TestCase):
    """效益區間必須含建模選擇造成的變異，不能只用單一規格的信賴區間。"""

    def setUp(self) -> None:
        self.frame = _synthetic(days=90)
        self.view = self.frame.resample("1h").mean(numeric_only=True).dropna()
        self.spec = run_spec_curve(self.frame, "elec_kw", fast_spec_cfg())
        self.coefficients = fit_coefficient_block(
            self.view, "elec_kw", ["cwrt", "chst", "flow"], self.spec, "CH4", CFG
        )
        self.trend = fit_trend_block(
            self.view, "elec_kw", ["cwrt", "chst", "flow"], "1h", CFG
        )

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

        spec_row = self.spec.set_index("variable").loc["cwrt"]
        for value in (
            float(spec_row["median_ci_low_raw"]),
            float(spec_row["median_ci_high_raw"]),
            float(spec_row["p5_raw"]),
            float(spec_row["p95_raw"]),
        ):
            delta = value * step
            self.assertGreaterEqual(delta, span[0] - 1e-9)
            self.assertLessEqual(delta, span[1] + 1e-9)


if __name__ == "__main__":
    unittest.main()
