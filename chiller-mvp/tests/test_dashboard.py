"""Dashboard 模組必須可安全匯入，且主入口不可在 import 時執行。"""

from __future__ import annotations

import importlib
import subprocess
import sys
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
