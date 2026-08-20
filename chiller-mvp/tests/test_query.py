"""DuckDB 唯讀表單查詢契約測試。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.query.duckdb_view import (
    QuerySpec,
    execute_view_query,
    full_result_spec,
)


ALLOWED = {"elec_kw", "cop", "cwrt"}


def _query_source(path: Path) -> None:
    timestamp = pd.date_range("2026-01-01", periods=10, freq="1min", name="timestamp")
    frame = pd.DataFrame(
        {
            "machine": ["CH4"] * 10,
            "elec_kw": np.arange(10, 20, dtype=float),
            "cop": np.arange(5, 15, dtype=float),
            "cwrt": np.arange(25, 35, dtype=float),
        },
        index=timestamp,
    )
    frame.to_parquet(path)


class DuckDBViewTests(unittest.TestCase):
    def test_query_aggregates_filters_and_reports_total_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "analysis.parquet"
            _query_source(path)
            spec = QuerySpec(
                columns=("elec_kw", "cop"),
                start=pd.Timestamp("2026-01-01 00:00"),
                end_exclusive=pd.Timestamp("2026-01-01 00:10"),
                machines=("CH4",),
                frequency="5min",
                order_by="timestamp",
                row_limit=10,
                page_size=1,
                filter_column="cop",
                filter_operator=">=",
                filter_value=7.0,
            )
            first_page = execute_view_query(path, spec, ALLOWED)
            self.assertEqual(first_page.total_rows, 2)
            self.assertEqual(len(first_page.data), 1)
            self.assertEqual(first_page.data.loc[0, "n_samples"], 5)
            self.assertAlmostEqual(first_page.data.loc[0, "completeness"], 1.0)
            self.assertAlmostEqual(first_page.data.loc[0, "elec_kw"], 12.0)
            self.assertAlmostEqual(first_page.data.loc[0, "cop"], 7.0)
            self.assertIn("read_parquet(?)", first_page.sql)
            self.assertNotIn(str(path), first_page.sql)

            second_page = execute_view_query(
                path,
                QuerySpec(**{**spec.__dict__, "offset": 1}),
                ALLOWED,
            )
            self.assertEqual(second_page.total_rows, 2)
            self.assertEqual(
                second_page.data.loc[0, "timestamp"],
                pd.Timestamp("2026-01-01 00:05"),
            )

    def test_row_limit_caps_result_and_full_spec_removes_pagination(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "analysis.parquet"
            _query_source(path)
            spec = QuerySpec(
                columns=("elec_kw",),
                start=pd.Timestamp("2026-01-01 00:00"),
                end_exclusive=pd.Timestamp("2026-01-01 00:10"),
                machines=("CH4",),
                frequency="1min",
                row_limit=6,
                page_size=2,
            )
            result = execute_view_query(path, spec, ALLOWED)
            self.assertEqual(result.total_rows, 6)
            self.assertEqual(len(result.data), 2)
            full = execute_view_query(path, full_result_spec(spec), ALLOWED)
            self.assertEqual(len(full.data), 6)

    def test_identifiers_and_operators_are_whitelisted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "analysis.parquet"
            _query_source(path)
            base = {
                "start": pd.Timestamp("2026-01-01"),
                "end_exclusive": pd.Timestamp("2026-01-02"),
                "machines": ("CH4",),
                "frequency": "15min",
            }
            with self.assertRaisesRegex(ValueError, "未允許欄位"):
                execute_view_query(
                    path,
                    QuerySpec(columns=("cop; DROP TABLE x",), **base),
                    ALLOWED,
                )
            with self.assertRaisesRegex(ValueError, "不允許的篩選運算子"):
                execute_view_query(
                    path,
                    QuerySpec(
                        columns=("cop",),
                        filter_column="cop",
                        filter_operator="OR 1=1",
                        filter_value=1,
                        **base,
                    ),
                    ALLOWED,
                )


if __name__ == "__main__":
    unittest.main()
