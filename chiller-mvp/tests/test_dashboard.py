"""Dashboard 模組必須可安全匯入，且主入口不可在 import 時執行。"""

from __future__ import annotations

import importlib
import subprocess
import sys
import unittest
from pathlib import Path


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


if __name__ == "__main__":
    unittest.main()
