"""Sandboxed, read-only SQLite execution with a hard timeout.

Defense in depth, because this runs inside the GRPO training loop:
  1. AST gate (``ast_checks``) rejects non-SELECT statements before SQLite
     ever sees them.
  2. The database is opened with the ``mode=ro`` URI flag.
  3. ``PRAGMA query_only`` is set on the connection.
  4. A connection authorizer denies every action except SELECT/READ.
  5. ``set_progress_handler`` aborts runaway queries (Cartesian products)
     after ``timeout_s`` seconds.
  6. Returned rows are capped so a huge result cannot spike RAM mid-training.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from sqlpilot.verifier.ast_checks import is_readonly, parse_sql

_ALLOWED_AUTHORIZER_ACTIONS = frozenset(
    {
        getattr(sqlite3, "SQLITE_SELECT", 21),
        getattr(sqlite3, "SQLITE_READ", 20),
        getattr(sqlite3, "SQLITE_FUNCTION", 31),
        getattr(sqlite3, "SQLITE_RECURSIVE", 33),
        getattr(sqlite3, "SQLITE_TRANSACTION", 22),
    }
)


@dataclass(frozen=True)
class ExecutionResult:
    success: bool
    rows: tuple[tuple, ...] | None = None
    columns: tuple[str, ...] = ()
    error: str | None = None
    timed_out: bool = False
    blocked: bool = False
    truncated: bool = False
    elapsed_s: float = 0.0


def _authorizer(
    action: int, _a1: str | None, _a2: str | None, _db: str | None, _src: str | None
) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_AUTHORIZER_ACTIONS else sqlite3.SQLITE_DENY


def _ro_uri(db_path: Path) -> str:
    return f"file:{quote(db_path.as_posix(), safe='/:')}?mode=ro"


def execute_readonly(
    db_path: str | Path,
    sql: str,
    timeout_s: float = 2.0,
    max_rows: int = 1000,
) -> ExecutionResult:
    """Execute one read-only SQL statement; never raises for bad SQL."""
    start = time.perf_counter()
    parsed = parse_sql(sql)
    if not parsed.ok:
        return ExecutionResult(
            success=False, error=parsed.error, blocked=True,
            elapsed_s=time.perf_counter() - start,
        )
    if not is_readonly(parsed):
        return ExecutionResult(
            success=False,
            error="blocked: only a single read-only SELECT/CTE statement is allowed",
            blocked=True,
            elapsed_s=time.perf_counter() - start,
        )

    path = Path(db_path)
    if not path.exists():
        return ExecutionResult(
            success=False, error=f"database not found: {path}",
            elapsed_s=time.perf_counter() - start,
        )

    deadline = start + timeout_s
    state = {"aborted": False}

    def progress_handler() -> int:
        if time.perf_counter() > deadline:
            state["aborted"] = True
            return 1  # nonzero aborts the running statement
        return 0

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(_ro_uri(path), uri=True, timeout=timeout_s)
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_authorizer)
        conn.set_progress_handler(progress_handler, 1000)
        cursor = conn.execute(sql)
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = tuple(tuple(row) for row in fetched[:max_rows])
        columns = tuple(desc[0] for desc in cursor.description) if cursor.description else ()
        return ExecutionResult(
            success=True, rows=rows, columns=columns, truncated=truncated,
            elapsed_s=time.perf_counter() - start,
        )
    except sqlite3.Error as exc:
        elapsed = time.perf_counter() - start
        if state["aborted"] or elapsed >= timeout_s:
            return ExecutionResult(
                success=False, timed_out=True,
                error=f"timeout after {timeout_s:.1f}s: {exc}", elapsed_s=elapsed,
            )
        return ExecutionResult(success=False, error=str(exc), elapsed_s=elapsed)
    finally:
        if conn is not None:
            conn.close()
