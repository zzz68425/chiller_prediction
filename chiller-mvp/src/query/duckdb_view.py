"""以參數化 DuckDB SQL 唯讀查詢 ``analysis_1min.parquet``。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


FREQUENCY_SQL: dict[str, tuple[str, int]] = {
    "1min": ("INTERVAL 1 MINUTE", 1),
    "5min": ("INTERVAL 5 MINUTE", 5),
    "15min": ("INTERVAL 15 MINUTE", 15),
    "30min": ("INTERVAL 30 MINUTE", 30),
    "1h": ("INTERVAL 1 HOUR", 60),
    "6h": ("INTERVAL 6 HOUR", 360),
}
ALLOWED_OPERATORS = {"=", ">", ">=", "<", "<="}
MAXIMUM_ROW_LIMIT = 50_000


@dataclass(frozen=True)
class QuerySpec:
    """表單式 SQL 查詢契約；欄名與運算子必須由程式白名單提供。"""

    columns: tuple[str, ...]
    start: pd.Timestamp
    end_exclusive: pd.Timestamp
    machines: tuple[str, ...]
    frequency: str
    order_by: str = "timestamp"
    descending: bool = False
    row_limit: int = 5_000
    page_size: int = 500
    offset: int = 0
    minimum_completeness: float = 0.5
    filter_column: str | None = None
    filter_operator: str | None = None
    filter_value: float | None = None


@dataclass(frozen=True)
class QueryResult:
    """查詢頁面、上限內總列數，以及可稽核的參數化 SQL。"""

    data: pd.DataFrame
    total_rows: int
    sql: str
    parameters: tuple[object, ...]


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _validate_spec(spec: QuerySpec, allowed_columns: set[str]) -> None:
    if not spec.columns:
        raise ValueError("至少選擇一個數值欄位")
    if len(set(spec.columns)) != len(spec.columns):
        raise ValueError("查詢欄位不得重複")
    unknown = set(spec.columns) - allowed_columns
    if unknown:
        raise ValueError(f"查詢包含未允許欄位：{sorted(unknown)}")
    if spec.frequency not in FREQUENCY_SQL:
        raise ValueError(f"不支援的分析頻率：{spec.frequency}")
    if not spec.machines:
        raise ValueError("至少選擇一台機台")
    if pd.Timestamp(spec.start) >= pd.Timestamp(spec.end_exclusive):
        raise ValueError("查詢結束時間必須晚於開始時間")
    if not 1 <= spec.row_limit <= MAXIMUM_ROW_LIMIT:
        raise ValueError(f"row_limit 必須介於 1 與 {MAXIMUM_ROW_LIMIT:,}")
    if not 1 <= spec.page_size <= spec.row_limit:
        raise ValueError("page_size 必須介於 1 與 row_limit")
    if not 0 <= spec.offset < spec.row_limit:
        raise ValueError("offset 必須介於 0 與 row_limit - 1")
    if not 0 <= spec.minimum_completeness <= 1:
        raise ValueError("minimum_completeness 必須介於 0 與 1")

    sortable = {
        "timestamp",
        "machine",
        "n_samples",
        "completeness",
        *allowed_columns,
    }
    if spec.order_by not in sortable:
        raise ValueError(f"不允許使用 {spec.order_by!r} 排序")

    filter_parts = (
        spec.filter_column,
        spec.filter_operator,
        spec.filter_value,
    )
    if all(value is None for value in filter_parts):
        return
    if any(value is None for value in filter_parts):
        raise ValueError("數值篩選的欄位、運算子與數值必須同時提供")
    if spec.filter_column not in allowed_columns:
        raise ValueError(f"不允許篩選欄位：{spec.filter_column}")
    if spec.filter_operator not in ALLOWED_OPERATORS:
        raise ValueError(f"不允許的篩選運算子：{spec.filter_operator}")
    if not np.isfinite(float(spec.filter_value)):
        raise ValueError("篩選數值必須是有限數值")


def _build_sql(
    parquet_path: Path,
    spec: QuerySpec,
    allowed_columns: set[str],
) -> tuple[str, tuple[object, ...]]:
    _validate_spec(spec, allowed_columns)
    interval_sql, expected_samples = FREQUENCY_SQL[spec.frequency]
    aggregate_columns = list(spec.columns)
    if spec.filter_column is not None and spec.filter_column not in aggregate_columns:
        aggregate_columns.append(spec.filter_column)
    if spec.order_by in allowed_columns and spec.order_by not in aggregate_columns:
        aggregate_columns.append(spec.order_by)

    machine_placeholders = ", ".join("?" for _ in spec.machines)
    aggregate_sql = ",\n            ".join(
        f"AVG({_quote_identifier(column)}) AS {_quote_identifier(column)}"
        for column in aggregate_columns
    )
    selected_sql = ",\n        ".join(
        [
            '"timestamp"',
            '"machine"',
            *[_quote_identifier(column) for column in spec.columns],
            '"n_samples"',
            '"completeness"',
        ]
    )
    order_sql = _quote_identifier(spec.order_by)
    direction = "DESC" if spec.descending else "ASC"
    secondary_order = ', "machine" ASC' if spec.order_by != "machine" else ''
    filter_sql = ""
    parameters: list[object] = [
        str(parquet_path.resolve()),
        pd.Timestamp(spec.start).to_pydatetime(),
        pd.Timestamp(spec.end_exclusive).to_pydatetime(),
        *spec.machines,
        float(spec.minimum_completeness),
    ]
    if spec.filter_column is not None:
        filter_sql = (
            f"\n          AND {_quote_identifier(spec.filter_column)} "
            f"{spec.filter_operator} ?"
        )
        parameters.append(float(spec.filter_value))
    parameters.extend([spec.row_limit, spec.page_size, spec.offset])

    sql = f"""
WITH source_rows AS (
    SELECT
        time_bucket({interval_sql}, "timestamp") AS "timestamp",
        "machine",
        {', '.join(_quote_identifier(column) for column in aggregate_columns)}
    FROM read_parquet(?)
    WHERE "timestamp" >= ?
      AND "timestamp" < ?
      AND "machine" IN ({machine_placeholders})
),
aggregated AS (
    SELECT
        "timestamp",
        "machine",
        {aggregate_sql},
        COUNT(*)::BIGINT AS "n_samples"
    FROM source_rows
    GROUP BY "timestamp", "machine"
),
eligible AS (
    SELECT
        *,
        "n_samples" / {expected_samples}.0 AS "completeness"
    FROM aggregated
    WHERE "n_samples" / {expected_samples}.0 >= ?{filter_sql}
),
limited AS (
    SELECT *
    FROM eligible
    ORDER BY {order_sql} {direction}{secondary_order}
    LIMIT ?
),
numbered AS (
    SELECT *, COUNT(*) OVER ()::BIGINT AS "__total_rows"
    FROM limited
)
SELECT
        {selected_sql},
        "__total_rows"
FROM numbered
ORDER BY {order_sql} {direction}{secondary_order}
LIMIT ? OFFSET ?
""".strip()
    return sql, tuple(parameters)


def execute_view_query(
    parquet_path: str | Path,
    spec: QuerySpec,
    allowed_columns: set[str],
) -> QueryResult:
    """在記憶體 DuckDB 連線執行唯讀 SELECT，直接掃描指定 Parquet。"""
    path = Path(parquet_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到查詢來源：{path}")
    sql, parameters = _build_sql(path, spec, allowed_columns)
    try:
        with duckdb.connect(database=":memory:") as connection:
            data = connection.execute(sql, list(parameters)).fetch_df()
    except duckdb.Error as error:
        raise RuntimeError(f"DuckDB 查詢失敗：{error}") from error
    total_rows = int(data["__total_rows"].iloc[0]) if not data.empty else 0
    data = data.drop(columns=["__total_rows"], errors="ignore")
    return QueryResult(
        data=data,
        total_rows=total_rows,
        sql=sql,
        parameters=parameters,
    )


def full_result_spec(spec: QuerySpec) -> QuerySpec:
    """建立下載用規格，仍受使用者選定的 row_limit 約束。"""
    return replace(spec, page_size=spec.row_limit, offset=0)
