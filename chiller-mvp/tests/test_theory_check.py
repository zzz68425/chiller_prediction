"""理論方向檢驗的測試。

合成資料以已知方向與已知曲線形狀產生，因此可以直接驗證：共同支撐、
群聚穩健標準誤下的方向判定、BH-FDR、GAM 曲線分類與角色封鎖規則。
不依賴 raw/ 下的真實 BMS 檔案。
"""

from __future__ import annotations

import unittest
from copy import deepcopy

import numpy as np
import pandas as pd

from src.analysis.prepare import MACHINE_COL
from src.analysis.theory_check import (
    ROLE_CONDITIONING,
    ROLE_DOWNSTREAM,
    ROLE_IDENTITY,
    ROLE_PARAMETER,
    SCOPE_COMMON,
    SCOPE_FULL,
    TREND_DOWN,
    TREND_FLAT,
    TREND_PEAK,
    TREND_TROUGH,
    TREND_UP,
    VERDICT_IDENTITY,
    VERDICT_INSIGNIFICANT,
    VERDICT_MATCH,
    VERDICT_OPTIMUM_FOUND,
    _role,
    analysed_predictors,
    build_pooled_view,
    classify_curve,
    common_support,
    run_theory_check,
)
from src.preprocess.common import PROJECT_ROOT, load_config

CFG = load_config(PROJECT_ROOT / "config" / "analysis.yaml")

COLUMNS = [
    "elec_kw",
    "cop",
    "thermal_kw",
    "cwrt",
    "chst",
    "flow",
    "oa_t",
    "load_ratio",
    "cw_delta_t",
]


def fast_cfg() -> dict:
    """縮小規格空間讓測試跑得快；角色與判定規則維持正式設定。"""
    cfg = deepcopy(CFG)
    cfg["theory_check"].update(
        {
            "scopes": [SCOPE_COMMON, SCOPE_FULL, "CH4", "CH5"],
            "consistency_scopes": ["CH4", "CH5"],
            "load_bin_sensitivity_kw": [],
            "minimum_rows": 100,
        }
    )
    cfg["theory_check"]["gam"].update(
        {"spline_df": [8, 6], "grid_points": 31, "max_rows": 4000}
    )
    return cfg


def _machine(
    start: str, days: int, load_centre: float, load_spread: float, seed: int
) -> pd.DataFrame:
    """單台機台的一分鐘合成資料，係數與曲線形狀皆為已知。"""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=days * 24 * 60, freq="1min")
    n = len(index)
    # 負載用慢波而不是白噪音：15 分鐘平均會把 i.i.d. 噪音的標準差壓掉 √15，
    # 兩台的分位數區間就不會重疊，共同支撐會變成空集合。
    thermal_kw = (
        load_centre
        + load_spread * np.sin(np.arange(n) / 1200.0)
        + rng.normal(0, 2.0, n)
    )
    cwrt = 25.0 + 4.0 * np.sin(np.arange(n) / 5000.0) + rng.normal(0, 0.5, n)
    chst = 14.0 + rng.normal(0, 0.04, n)  # 幾乎不動：模擬未曾調整過的設定值
    flow = 103.0 + rng.normal(0, 1.5, n)  # 純噪音，與目標無關
    oa_t = 24.0 + 0.9 * (cwrt - 25.0) + rng.normal(0, 0.8, n)
    elec_kw = (
        -20.0
        + 0.05 * thermal_kw
        + 3.0 * cwrt  # 已知正向：理論表也是 up
        + rng.normal(0, 0.4, n)
    )
    # 已知倒 U 型：COP 在 load_centre 附近最高，兩側下降。
    cop = 9.0 - 0.0004 * (thermal_kw - 450.0) ** 2 - 0.15 * (cwrt - 25.0) + rng.normal(0, 0.05, n)
    return pd.DataFrame(
        {
            MACHINE_COL: MACHINE_LABEL[seed],
            "elec_kw": elec_kw,
            "cop": cop,
            "thermal_kw": thermal_kw,
            "cwrt": cwrt,
            "chst": chst,
            "flow": flow,
            "oa_t": oa_t,
            "load_ratio": elec_kw / 118.0,  # 與 elec_kw 互為恆等式
            "cw_delta_t": (thermal_kw + elec_kw) / (170.0 * 1.163) + rng.normal(0, 0.05, n),
        },
        index=index,
    )


MACHINE_LABEL = {0: "CH4", 1: "CH5"}


def _synthetic() -> pd.DataFrame:
    """兩台機台的負載分布刻意不同，才能實際考驗共同支撐。"""
    ch4 = _machine("2026-01-01", days=20, load_centre=440.0, load_spread=25.0, seed=0)
    ch5 = _machine("2026-02-01", days=10, load_centre=470.0, load_spread=25.0, seed=1)
    return pd.concat([ch4, ch5]).sort_index()


class CommonSupportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = fast_cfg()
        self.frame = build_pooled_view(_synthetic(), COLUMNS, self.cfg, "15min")

    def test_support_is_the_intersection_of_per_machine_quantiles(self) -> None:
        common, info = common_support(self.frame, self.cfg)
        self.assertTrue(info.overlaps)
        self.assertAlmostEqual(info.lower, float(info.per_machine["p_low"].max()), places=6)
        self.assertAlmostEqual(info.upper, float(info.per_machine["p_high"].min()), places=6)
        self.assertLess(info.lower, info.upper)

    def test_every_common_row_lies_inside_the_support(self) -> None:
        common, info = common_support(self.frame, self.cfg)
        self.assertGreater(len(common), 0)
        self.assertGreaterEqual(float(common["thermal_kw"].min()), info.lower)
        self.assertLessEqual(float(common["thermal_kw"].max()), info.upper)
        self.assertEqual(set(common[MACHINE_COL]), {"CH4", "CH5"})

    def test_support_is_narrower_than_the_full_range(self) -> None:
        common, info = common_support(self.frame, self.cfg)
        self.assertLess(info.rows_common, info.rows_total)

    def test_no_overlap_reports_an_empty_common_frame(self) -> None:
        moved = self.frame.copy()
        mask = moved[MACHINE_COL] == "CH5"
        moved.loc[mask, "thermal_kw"] = moved.loc[mask, "thermal_kw"] + 400.0
        common, info = common_support(moved, self.cfg)
        self.assertFalse(info.overlaps)
        self.assertTrue(common.empty)


class RoleTests(unittest.TestCase):
    def test_load_control_is_a_conditioning_variable(self) -> None:
        self.assertEqual(_role(CFG, "elec_kw", "thermal_kw"), ROLE_CONDITIONING)

    def test_load_ratio_is_an_identity_of_power(self) -> None:
        # load_ratio = elec_kw / 118，對功率目標沒有可估的條件關聯。
        self.assertEqual(_role(CFG, "elec_kw", "load_ratio"), ROLE_IDENTITY)

    def test_cooling_water_delta_is_downstream_of_power(self) -> None:
        self.assertEqual(_role(CFG, "elec_kw", "cw_delta_t"), ROLE_DOWNSTREAM)

    def test_cooling_water_return_is_an_ordinary_parameter(self) -> None:
        self.assertEqual(_role(CFG, "elec_kw", "cwrt"), ROLE_PARAMETER)

    def test_analysed_predictors_skip_the_target_itself(self) -> None:
        names = analysed_predictors(CFG, "elec_kw", COLUMNS)
        self.assertNotIn("elec_kw", names)
        self.assertIn("cwrt", names)


class CurveClassificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = fast_cfg()
        self.grid = np.linspace(0.0, 10.0, 61)

    def test_monotonic_increase(self) -> None:
        result = classify_curve(self.grid, self.grid * 2.0, 5.0, self.cfg)
        self.assertEqual(result["trend"], TREND_UP)
        self.assertTrue(np.isnan(result["turning_point"]))

    def test_monotonic_decrease(self) -> None:
        result = classify_curve(self.grid, -self.grid * 2.0, 5.0, self.cfg)
        self.assertEqual(result["trend"], TREND_DOWN)

    def test_interior_peak_reports_a_turning_point(self) -> None:
        effect = -((self.grid - 5.0) ** 2)
        result = classify_curve(self.grid, effect, 5.0, self.cfg)
        self.assertEqual(result["trend"], TREND_PEAK)
        self.assertAlmostEqual(result["turning_point"], 5.0, delta=0.5)

    def test_interior_trough_reports_a_turning_point(self) -> None:
        effect = (self.grid - 4.0) ** 2
        result = classify_curve(self.grid, effect, 5.0, self.cfg)
        self.assertEqual(result["trend"], TREND_TROUGH)
        self.assertAlmostEqual(result["turning_point"], 4.0, delta=0.5)

    def test_negligible_range_is_flat(self) -> None:
        effect = np.zeros_like(self.grid) + 1e-6
        result = classify_curve(self.grid, effect, 5.0, self.cfg)
        self.assertEqual(result["trend"], TREND_FLAT)


class TheoryCheckPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = fast_cfg()
        cls.result = run_theory_check(_synthetic(), COLUMNS, cls.cfg)
        cls.comparison = cls.result.comparison.set_index(["target", "predictor"])

    def _row(self, target: str, predictor: str) -> pd.Series:
        return self.comparison.loc[(target, predictor)]

    def test_known_positive_driver_matches_the_theory_table(self) -> None:
        row = self._row("elec_kw", "cwrt")
        self.assertEqual(row["theory_direction"], "up")
        self.assertGreater(float(row["effect_per_sd"]), 0.0)
        self.assertEqual(row["verdict"], VERDICT_MATCH)

    def test_effect_per_unit_recovers_the_generating_coefficient(self) -> None:
        # elec_kw 由 3.0 * cwrt 生成；控制製冷量後每 °C 應接近 3 kW。
        row = self._row("elec_kw", "cwrt")
        self.assertAlmostEqual(float(row["effect_per_unit"]), 3.0, delta=0.5)

    def test_pure_noise_predictor_is_not_significant_after_fdr(self) -> None:
        row = self._row("elec_kw", "flow")
        self.assertGreaterEqual(float(row["q_value"]), float(self.cfg["theory_check"]["fdr_alpha"]))
        self.assertEqual(row["verdict"], VERDICT_INSIGNIFICANT)

    def test_fdr_q_values_are_never_smaller_than_raw_p_values(self) -> None:
        fitted = self.result.mlr[self.result.mlr["q_value"].notna()]
        self.assertGreater(len(fitted), 0)
        self.assertTrue((fitted["q_value"] >= fitted["p_value"] - 1e-12).all())

    def test_identity_predictor_is_reported_but_never_fitted(self) -> None:
        row = self._row("elec_kw", "load_ratio")
        self.assertEqual(row["role"], ROLE_IDENTITY)
        self.assertEqual(row["verdict"], VERDICT_IDENTITY)
        fitted = self.result.mlr[
            (self.result.mlr["target"] == "elec_kw")
            & (self.result.mlr["predictor"] == "load_ratio")
        ]
        self.assertTrue(fitted.empty)

    def test_gam_recovers_the_known_inverted_u_for_cooling_capacity(self) -> None:
        row = self._row("cop", "thermal_kw")
        self.assertEqual(row["role"], ROLE_CONDITIONING)
        self.assertEqual(row["verdict"], VERDICT_OPTIMUM_FOUND)
        self.assertAlmostEqual(float(row["gam_turning_point"]), 450.0, delta=15.0)

    def test_load_curve_is_fitted_on_the_full_range_not_the_common_support(self) -> None:
        load_rows = self.result.gam[self.result.gam["scope"] == SCOPE_FULL]
        self.assertFalse(load_rows.empty)
        self.assertEqual(set(load_rows["predictor"]), {"thermal_kw"})
        self.assertTrue((load_rows["n"] > self.result.support.rows_common).all())

    def test_near_constant_parameter_carries_a_variation_caution(self) -> None:
        row = self._row("elec_kw", "chst")
        self.assertFalse(bool(row["variation_ok"]))
        self.assertIn("變動幅度不足", str(row["caution"]))

    def test_downstream_parameter_is_flagged_as_association_only(self) -> None:
        row = self._row("elec_kw", "cw_delta_t")
        self.assertEqual(row["role"], ROLE_DOWNSTREAM)
        self.assertIn("下游", str(row["caution"]))

    def test_every_analysed_parameter_gets_a_verdict(self) -> None:
        self.assertTrue((self.result.comparison["verdict"].fillna("") != "").all())

    def test_curves_stay_inside_the_observed_percentile_window(self) -> None:
        curves = self.result.curves
        gam = self.result.gam[self.result.gam["status"] == "ok"]
        for _, row in gam.iterrows():
            part = curves[
                (curves["target"] == row["target"])
                & (curves["predictor"] == row["predictor"])
                & (curves["scope"] == row["scope"])
            ]
            if part.empty:
                continue
            self.assertGreaterEqual(float(part["x"].min()), float(row["predictor_p05"]) - 1e-9)
            self.assertLessEqual(float(part["x"].max()), float(row["predictor_p95"]) + 1e-9)


class ConfigTests(unittest.TestCase):
    def test_theory_check_section_exists_with_required_keys(self) -> None:
        settings = CFG["theory_check"]
        for key in (
            "frequency",
            "load_control",
            "load_bin_width_kw",
            "targets",
            "common_support_quantiles",
            "scopes",
            "primary_scope",
            "consistency_scopes",
            "fdr_method",
            "fdr_alpha",
            "gam",
        ):
            self.assertIn(key, settings)

    def test_primary_and_consistency_scopes_are_declared_scopes(self) -> None:
        settings = CFG["theory_check"]
        self.assertIn(settings["primary_scope"], settings["scopes"])
        for scope in settings["consistency_scopes"]:
            self.assertIn(scope, settings["scopes"])

    def test_load_control_matches_the_rest_of_the_project(self) -> None:
        self.assertEqual(
            CFG["theory_check"]["load_control"], CFG["robustness"]["load_control"]
        )


if __name__ == "__main__":
    unittest.main()
