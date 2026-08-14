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


if __name__ == "__main__":
    unittest.main()
