"""Dashboard 模組必須可安全匯入，且主入口不可在 import 時執行。"""

from __future__ import annotations

import importlib
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DashboardTests(unittest.TestCase):
    def test_dashboard_imports(self) -> None:
        module = importlib.import_module("dashboard.app")
        self.assertTrue(callable(module.main))

    def test_dashboard_script_finds_src_when_only_dashboard_is_on_path(self) -> None:
        """重現 Streamlit 以 dashboard/ 作為腳本搜尋起點的啟動環境。"""
        root = str(PROJECT_ROOT)
        dashboard = str(PROJECT_ROOT / "dashboard")
        app = str(PROJECT_ROOT / "dashboard" / "app.py")
        code = (
            f"import runpy,sys; root={root!r}; "
            f"sys.path=[{dashboard!r}]+[p for p in sys.path if p and p != root]; "
            f"runpy.run_path({app!r}, run_name='dashboard_import_check')"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_complete_table_pagination_has_no_omissions(self) -> None:
        module = importlib.import_module("dashboard.app")
        source = pd.DataFrame({"value": range(23)})
        pages = [module._page_rows(source, page, 5)[0] for page in range(1, 6)]
        rebuilt = pd.concat(pages)
        pd.testing.assert_frame_equal(rebuilt, source)
        last, total_pages, first_row, last_row = module._page_rows(source, 5, 5)
        self.assertEqual(total_pages, 5)
        self.assertEqual((first_row, last_row), (21, 23))
        self.assertEqual(last["value"].tolist(), [20, 21, 22])
        empty, total_pages, first_row, last_row = module._page_rows(
            source.iloc[0:0], 1, 5
        )
        self.assertTrue(empty.empty)
        self.assertEqual((total_pages, first_row, last_row), (1, 0, 0))

    def test_timestamp_query_keeps_full_table_and_dual_axis_chart(self) -> None:
        module = importlib.import_module("dashboard.app")
        cfg = module.load_config(module.CONFIG_PATH)
        index = pd.date_range(
            "2026-01-01", periods=40, freq="15min", name="bucket"
        )
        view = pd.DataFrame(
            {
                module.MACHINE_COL: "CH4",
                "elec_kw": np.linspace(30, 70, len(index)),
                "cwrt": np.linspace(27, 32, len(index)),
                module.N_SAMPLES_COL: 15,
                module.COMPLETENESS_COL: 1.0,
            },
            index=index,
        )
        view.loc[index[5], "cwrt"] = np.nan

        table = module._timestamp_query_table(view, ["elec_kw", "cwrt"])
        self.assertEqual(len(table), len(view))
        self.assertEqual(table.columns[0], "timestamp")
        self.assertTrue(pd.isna(table.loc[5, "cwrt"]))

        chart, plotted, total, warnings = module._timestamp_chart(
            view,
            ["elec_kw", "cwrt"],
            "dual_axis",
            "15min",
            cfg,
            maximum=20,
        )
        self.assertIsNotNone(chart)
        self.assertEqual(warnings, [])
        self.assertEqual(total, len(view) * 2 - 1)
        self.assertEqual(plotted, 20)
        spec = chart.to_dict()
        self.assertEqual(len(spec["layer"]), 2)
        self.assertEqual(spec["resolve"]["scale"]["y"], "independent")
        colors = module._timeseries_palette(cfg)
        self.assertEqual(
            spec["layer"][0]["encoding"]["y"]["axis"]["titleColor"],
            colors["elec_kw"],
        )
        self.assertEqual(
            spec["layer"][1]["encoding"]["y"]["axis"]["titleColor"],
            colors["cwrt"],
        )
        self.assertIn("timestamp（時間桶起點）", str(spec))
        self.assertIn("冰水主機電功率", str(spec))
        self.assertIn("冷卻水回水溫度", str(spec))

    def test_timestamp_standardizes_each_machine_variable_series(self) -> None:
        module = importlib.import_module("dashboard.app")
        cfg = module.load_config(module.CONFIG_PATH)
        index = pd.date_range("2026-01-01", periods=8, freq="15min", name="bucket")
        view = pd.DataFrame(
            {
                module.MACHINE_COL: ["CH4"] * 4 + ["CH5"] * 4,
                "elec_kw": [10.0, 20.0, 30.0, 40.0, 100.0, 120.0, 140.0, 160.0],
                "cwrt": [25.0, 26.0, 27.0, 28.0, 30.0, 31.0, 32.0, 33.0],
                module.N_SAMPLES_COL: 15,
                module.COMPLETENESS_COL: 1.0,
            },
            index=index,
        )
        long = module._timestamp_long(view, ["elec_kw", "cwrt"], "15min", cfg)
        standardized, warnings = module._standardize_timeseries(long)
        self.assertEqual(warnings, [])
        grouped = standardized.groupby([module.MACHINE_COL, "variable"])["z_value"]
        np.testing.assert_allclose(grouped.mean().to_numpy(), 0.0, atol=1e-12)
        np.testing.assert_allclose(
            grouped.apply(lambda values: values.std(ddof=0)).to_numpy(),
            1.0,
            atol=1e-12,
        )

        chart, plotted, total, warnings = module._timestamp_chart(
            view,
            ["elec_kw", "cwrt"],
            "standardized",
            "15min",
            cfg,
            maximum=100,
        )
        self.assertEqual((plotted, total), (16, 16))
        self.assertEqual(warnings, [])
        self.assertIn("Z-score（各機台、各變數）", str(chart.to_dict()))

    def test_timestamp_facets_original_values_and_limits_dual_axis(self) -> None:
        module = importlib.import_module("dashboard.app")
        cfg = module.load_config(module.CONFIG_PATH)
        index = pd.date_range("2026-01-01", periods=10, freq="15min", name="bucket")
        view = pd.DataFrame(
            {
                module.MACHINE_COL: "CH4",
                "elec_kw": np.linspace(30, 40, len(index)),
                "cwrt": np.linspace(27, 31, len(index)),
                "oa_t": np.linspace(15, 25, len(index)),
                module.N_SAMPLES_COL: 15,
                module.COMPLETENESS_COL: 1.0,
            },
            index=index,
        )
        chart, plotted, total, warnings = module._timestamp_chart(
            view,
            ["elec_kw", "cwrt", "oa_t"],
            "faceted",
            "15min",
            cfg,
            maximum=100,
        )
        self.assertEqual((plotted, total), (30, 30))
        self.assertEqual(warnings, [])
        spec = chart.to_dict()
        self.assertEqual(spec["resolve"]["scale"]["y"], "independent")
        self.assertIn("variable_label", str(spec["encoding"]["row"]))
        with self.assertRaisesRegex(ValueError, "最多只能選擇兩個變數"):
            module._timestamp_chart(
                view,
                ["elec_kw", "cwrt", "oa_t"],
                "dual_axis",
                "15min",
                cfg,
                maximum=100,
            )

    def test_bms_cop_is_available_to_all_dashboard_analysis(self) -> None:
        module = importlib.import_module("dashboard.app")
        cfg = module.load_config(module.CONFIG_PATH)
        self.assertIn("cop", cfg["variables"]["primary"])
        self.assertEqual(cfg["variables"]["timeseries_extra"], [])
        self.assertIn("cop", cfg["dashboard"]["query_default_columns"])
        self.assertEqual(cfg["variables"]["metadata"]["cop"]["unit"], "#")
        self.assertIn("BMS 原始點位", module._variable_display(cfg, "cop"))

        index = pd.date_range("2026-01-01", periods=10, freq="15min", name="bucket")
        view = pd.DataFrame(
            {
                module.MACHINE_COL: "CH4",
                "elec_kw": np.linspace(30, 40, len(index)),
                "cop": np.linspace(6, 10, len(index)),
                module.N_SAMPLES_COL: 15,
                module.COMPLETENESS_COL: 1.0,
            },
            index=index,
        )
        chart, plotted, total, warnings = module._timestamp_chart(
            view,
            ["elec_kw", "cop"],
            "standardized",
            "15min",
            cfg,
            maximum=100,
        )
        self.assertEqual((plotted, total), (20, 20))
        self.assertEqual(warnings, [])
        self.assertIn("冰水主機 COP（BMS 原始點位）", str(chart.to_dict()))

    def test_refrigerant_temperatures_and_lift_are_available_everywhere(self) -> None:
        module = importlib.import_module("dashboard.app")
        cfg = module.load_config(module.CONFIG_PATH)
        variables = {"cond_sat_t", "evap_sat_t", "refrigerant_lift"}
        self.assertTrue(variables.issubset(cfg["variables"]["primary"]))
        self.assertTrue(variables.issubset(cfg["dashboard"]["query_default_columns"]))
        self.assertEqual(
            cfg["preparation"]["derived_features"]["refrigerant_lift"],
            {
                "operation": "subtract",
                "left": "cond_sat_t",
                "right": "evap_sat_t",
            },
        )
        for variable in variables:
            self.assertIn("°C", module._query_column_display(cfg, variable))

    def test_requested_derived_variables_are_available_everywhere(self) -> None:
        module = importlib.import_module("dashboard.app")
        cfg = module.load_config(module.CONFIG_PATH)
        variables = {
            "chw_delta_t",
            "cw_delta_t",
            "load_ratio",
            "refrigerant_compression_ratio",
            "refrigerant_pressure_delta",
            "refrigerant_lift",
        }
        self.assertTrue(variables.issubset(cfg["variables"]["primary"]))
        self.assertTrue(variables.issubset(cfg["dashboard"]["query_default_columns"]))
        for variable in variables:
            self.assertNotEqual(
                module._query_column_display(cfg, variable),
                module._variable_display(cfg, variable),
            )

    def test_timestamp_segments_break_at_missing_bucket_and_missing_value(self) -> None:
        module = importlib.import_module("dashboard.app")
        source = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    [
                        "2026-01-01 00:00",
                        "2026-01-01 00:15",
                        "2026-01-01 00:30",
                        "2026-01-01 01:00",
                    ]
                ),
                module.MACHINE_COL: "CH4",
                "variable": "elec_kw",
                "value": [30.0, np.nan, 32.0, 33.0],
            }
        )
        segmented = module._timeseries_segments(source, "15min")
        valid_segments = segmented.loc[
            segmented["value"].notna(), "line_segment"
        ].tolist()
        self.assertEqual(len(set(valid_segments)), 3)

    def test_thresholds_are_plot_only_and_render_as_rule_layers(self) -> None:
        module = importlib.import_module("dashboard.app")
        cfg = module.load_config(module.CONFIG_PATH)
        self.assertEqual(module._threshold_annotation(cfg, "h_p")["value"], 9.8)
        self.assertEqual(module._threshold_annotation(cfg, "l_p")["value"], 2.7)
        self.assertIsNone(module._threshold_annotation(cfg, "flow"))
        domain = module._threshold_domain(
            np.array([10.0, 30.0]), module._threshold_annotation(cfg, "elec_kw")
        )
        self.assertLess(domain[0], 10.0)
        self.assertGreater(domain[1], 118.0)

        index = pd.date_range("2026-01-01", periods=20, freq="15min")
        power = np.linspace(10, 30, len(index))
        frame = pd.DataFrame(
            {
                module.MACHINE_COL: "CH4",
                "elec_kw": power,
                "thermal_kw": 5 + 3 * power,
            },
            index=index,
        )
        result = module.fit_pair_regression(
            frame, "elec_kw", "thermal_kw", "ols", "per_machine", cfg
        )
        chart, plotted = module._regression_chart(
            frame,
            result,
            "elec_kw",
            "thermal_kw",
            module._variable_display(cfg, "elec_kw"),
            module._variable_display(cfg, "thermal_kw"),
            cfg,
            100,
        )
        spec = chart.to_dict()
        self.assertEqual(plotted, len(frame))
        self.assertEqual(len(spec["layer"]), 6)
        self.assertIn("118", str(spec))
        self.assertIn("703", str(spec))

    def test_model_validation_is_visible_without_validation_question(self) -> None:
        module = importlib.import_module("dashboard.app")
        cfg = module.load_config(module.CONFIG_PATH)
        self.assertIn("model_validation", cfg["dashboard"]["visible_analysis"])
        source = (PROJECT_ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
        self.assertNotIn('"驗證問題"', source)
        self.assertIn('"分析目標"', source)
        self.assertIn('"模型驗證"', source)
        self.assertTrue(callable(module.cached_model_validation))


    def test_parameter_panel_tab_exposes_only_the_three_blocks(self) -> None:
        module = importlib.import_module("dashboard.app")
        source = (PROJECT_ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
        self.assertIn('"參數看板"', source)
        self.assertTrue(callable(module._render_parameter_panel))
        self.assertTrue(callable(module.cached_dashboard_blocks))
        # 三塊標題都在，且後台檢驗名詞不出現在畫面文案。
        self.assertIn("① 各參數對", source)
        self.assertIn("#### ② 影響隨時間的變化", source)
        self.assertIn("#### ③ 參數建議", source)
        for backstage in ("規格曲線", "自助法", "同號率", "外插"):
            self.assertNotIn(
                f'st.caption("{backstage}', source, f"{backstage} 不應出現在畫面文案"
            )

    def test_suggestion_card_hides_numbers_when_the_check_fails(self) -> None:
        module = importlib.import_module("dashboard.app")
        blocked = {
            "label": "提高冰水出水溫度",
            "hint": "主機設定",
            "step": 1.0,
            "unit": "°C",
            "confidence": "none",
            "available": False,
            "reason": "資料期間未曾調整過，無法評估效益",
            "power_low_pct": float("nan"),
            "power_high_pct": float("nan"),
            "cop_before": float("nan"),
            "cop_low": float("nan"),
            "cop_high": float("nan"),
        }
        # 沒有 Streamlit runtime 時仍必須能走完，不可因為讀取 NaN 而拋錯。
        module._render_suggestion_card(blocked, "冰水主機電功率")

    def test_panel_charts_build_from_robustness_tables(self) -> None:
        module = importlib.import_module("dashboard.app")
        coefficients = pd.DataFrame(
            {
                "variable": ["thermal_kw", "cwrt"],
                "label": ["冰水主機製冷量", "冷卻水回水溫度"],
                "unit": ["kW", "°C"],
                "role": ["load_control", "predictor"],
                "raw_coefficient": [0.04, 4.02],
                "standardized_coefficient": [0.045, 1.18],
                "ci_low": [0.02, 3.9],
                "ci_high": [0.06, 4.1],
                "ci_crosses_zero": [False, False],
            }
        )
        chart = module._panel_coefficient_chart(coefficients)
        self.assertEqual(chart.mark.type, "bar")

        paths = pd.DataFrame(
            {
                "window_start": pd.to_datetime(["2026-01-01", "2026-01-08"]),
                "window_end": pd.to_datetime(["2026-03-01", "2026-03-08"]),
                "variable": ["cwrt", "cwrt"],
                "label": ["冷卻水回水溫度", "冷卻水回水溫度"],
                "standardized_coefficient": [1.10, 0.98],
                "ci_low": [1.0, 0.9],
                "ci_high": [1.2, 1.05],
                "n_rows": [1400, 1400],
            }
        )
        trend = module._panel_trend_chart(paths)
        self.assertEqual(trend.mark.type, "line")

if __name__ == "__main__":
    unittest.main()
