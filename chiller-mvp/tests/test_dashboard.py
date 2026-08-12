"""Dashboard 模組必須可安全匯入，且主入口不可在 import 時執行。"""

from __future__ import annotations

import importlib
import unittest


class DashboardTests(unittest.TestCase):
    def test_dashboard_imports(self) -> None:
        module = importlib.import_module("dashboard.app")
        self.assertTrue(callable(module.main))


if __name__ == "__main__":
    unittest.main()
