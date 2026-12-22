"""Sandboxed execution tests: read-only enforcement, timeout, row caps."""

from __future__ import annotations

import sqlite3

import pytest

from sqlpilot.verifier.sandbox import execute_readonly

RECURSIVE_CTE = (
    "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt) "
    "SELECT x FROM cnt"
)


def test_select_executes(db_path):
    result = execute_readonly(db_path, "SELECT name FROM users WHERE user_id = 1")
    assert result.success, result.error
    assert result.rows == (("Ada",),)
    assert result.columns == ("name",)


def test_database_opened_readonly_and_writes_blocked(db_path):
    result = execute_readonly(db_path, "INSERT INTO users VALUES (9, 'X', 'US')")
    assert not result.success and result.blocked
    # The blocked statement must not have mutated the database.
    conn = sqlite3.connect(db_path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    finally:
        conn.close()
    assert count == 3


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE users SET name = 'X'",
        "DELETE FROM users",
        "DROP TABLE users",
        "PRAGMA writable_schema = ON",
        "ATTACH DATABASE 'evil.db' AS evil",
        "SELECT 1; DROP TABLE users",
    ],
)
def test_destructive_blocked_at_sandbox_gate(db_path, sql):
    result = execute_readonly(db_path, sql)
    assert not result.success and result.blocked, sql


def test_syntax_error_reported_not_raised(db_path):
    result = execute_readonly(db_path, "SELECT FROM WHERE")
    assert not result.success and result.error


def test_runtime_error_reported_not_raised(db_path):
    result = execute_readonly(db_path, "SELECT no_such_column FROM users")
    assert not result.success and "no_such_column" in (result.error or "")


def test_timeout_aborts_runaway_query(db_path):
    # MAX() forces full materialization; a bare SELECT would just lazily
    # stream the first max_rows rows and never hit the deadline.
    runaway = RECURSIVE_CTE.replace("SELECT x FROM cnt", "SELECT MAX(x) FROM cnt")
    result = execute_readonly(db_path, runaway, timeout_s=0.5)
    assert not result.success
    assert result.timed_out
    assert result.elapsed_s < 5.0


def test_row_cap_truncates(db_path):
    sql = RECURSIVE_CTE + " WHERE x <= 10"
    result = execute_readonly(db_path, sql, timeout_s=2.0, max_rows=3)
    assert result.success
    assert result.rows == ((1,), (2,), (3,))
    assert result.truncated


def test_missing_database_is_clean_failure(tmp_path):
    result = execute_readonly(tmp_path / "nope.sqlite", "SELECT 1")
    assert not result.success and "not found" in (result.error or "")


def test_cte_select_still_executes(db_path):
    result = execute_readonly(
        db_path,
        "WITH paid AS (SELECT amount FROM orders WHERE status = 'paid') "
        "SELECT COUNT(*) FROM paid",
    )
    assert result.success and result.rows == ((3,),)
