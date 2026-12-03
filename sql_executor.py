"""
SQL Executor
=============
Safely executes a SQL query against a MySQL database.
- Hard row limit (default 500) to prevent runaway queries
- Read-only guard: blocks INSERT / UPDATE / DELETE / DROP / TRUNCATE
- Returns structured result dict for easy Streamlit rendering
"""

import re
import time
from db_connector import get_connection

MAX_ROWS = 500   # hard cap on returned rows

# ─────────────────────────────────────────────
# Safety guard
# ─────────────────────────────────────────────

FORBIDDEN = re.compile(
    r"^\s*(INSERT|UPDATE|DELETE|DROP|TRUNCATE|ALTER|CREATE|REPLACE|CALL|EXEC)\b",
    re.IGNORECASE
)

def is_safe_query(sql: str) -> tuple[bool, str]:
    """Returns (is_safe, reason)."""
    # Strip leading comments
    stripped = re.sub(r"--[^\n]*", "", sql)
    stripped = re.sub(r"/\*.*?\*/", "", stripped, flags=re.DOTALL).strip()

    if FORBIDDEN.match(stripped):
        keyword = stripped.split()[0].upper()
        return False, f"Blocked: {keyword} statements are not allowed in read-only mode."
    return True, "OK"


# ─────────────────────────────────────────────
# Execute
# ─────────────────────────────────────────────

def execute_sql(sql: str, db_config: dict, max_rows: int = MAX_ROWS) -> dict:
    """
    Execute a SELECT query and return a structured result dict:

    {
      "success"    : bool,
      "columns"    : [str, ...],
      "rows"       : [[...], ...],
      "row_count"  : int,
      "truncated"  : bool,        # True if result was capped at max_rows
      "elapsed_ms" : float,
      "error"      : str | None,
    }
    """
    # 1. Safety check
    safe, reason = is_safe_query(sql)
    if not safe:
        return _error_result(reason)

    # 2. Connect
    conn, err = get_connection(db_config)
    if err:
        return _error_result(f"DB connection error: {err}")

    # 3. Execute
    cursor = None
    try:
        cursor = conn.cursor(buffered=True)

        # Inject LIMIT if not present (safety net)
        sql_for_exec = _inject_limit(sql, max_rows)

        t0 = time.perf_counter()
        cursor.execute(sql_for_exec)
        rows = cursor.fetchall()
        elapsed = round((time.perf_counter() - t0) * 1000, 1)

        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        truncated = len(rows) >= max_rows

        return {
            "success":    True,
            "columns":    columns,
            "rows":       [list(r) for r in rows],
            "row_count":  len(rows),
            "truncated":  truncated,
            "elapsed_ms": elapsed,
            "error":      None,
        }

    except Exception as e:
        return _error_result(str(e))

    finally:
        if cursor:
            cursor.close()
        if conn and conn.is_connected():
            conn.close()


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _error_result(message: str) -> dict:
    return {
        "success":    False,
        "columns":    [],
        "rows":       [],
        "row_count":  0,
        "truncated":  False,
        "elapsed_ms": 0.0,
        "error":      message,
    }


def _inject_limit(sql: str, max_rows: int) -> str:
    """
    Add LIMIT clause if not already present.
    Handles trailing semicolons.
    """
    stripped = sql.rstrip().rstrip(";")
    if not re.search(r"\bLIMIT\b", stripped, re.IGNORECASE):
        stripped += f" LIMIT {max_rows}"
    return stripped
    