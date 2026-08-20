"""DuckDB 唯讀資料檢視服務。"""

from .duckdb_view import QueryResult, QuerySpec, execute_view_query, full_result_spec

__all__ = ["QueryResult", "QuerySpec", "execute_view_query", "full_result_spec"]
