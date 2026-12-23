"""AST safety + schema-grounding tests."""

from __future__ import annotations

import pytest

from sqlpilot.verifier.ast_checks import (
    BLOCKED_NODE_TYPES,
    _existing_types,
    is_readonly,
    parse_sql,
    validate_against_schema,
)

DESTRUCTIVE = [
    "INSERT INTO users VALUES (9, 'X', 'US')",
    "UPDATE users SET name = 'X'",
    "DELETE FROM users WHERE user_id = 1",
    "DROP TABLE users",
    "ALTER TABLE users ADD COLUMN extra TEXT",
    "CREATE TABLE t (a INT)",
    "PRAGMA table_info(users)",
    "ATTACH DATABASE 'other.db' AS other",
    "DETACH DATABASE other",
    "VACUUM",
    "REPLACE INTO users VALUES (9, 'X', 'US')",
    "BEGIN",
    "SELECT name FROM users; DROP TABLE users",
]


def check(sql, schema):
    parsed = parse_sql(sql)
    assert parsed.ok, parsed.error
    return validate_against_schema(parsed, schema)


def test_existing_types_skips_missing_sqlglot_classes():
    # Regression: Kaggle's older sqlglot lacks exp.Attach -> import crashed.
    resolved = _existing_types(("Select", "DefinitelyNotARealClass", "Column"))
    assert len(resolved) == 2
    assert all(isinstance(cls, type) for cls in BLOCKED_NODE_TYPES)


def test_parse_syntax_error():
    parsed = parse_sql("SELECT FROM WHERE")
    assert not parsed.ok and parsed.error


def test_empty_sql_not_ok():
    assert not parse_sql("  ").ok


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT name FROM users",
        "WITH x AS (SELECT name FROM users) SELECT name FROM x",
        "SELECT name FROM users UNION SELECT name FROM users",
        "SELECT (SELECT MAX(amount) FROM orders) FROM users",
    ],
)
def test_readonly_selects_pass(sql):
    parsed = parse_sql(sql)
    assert parsed.ok and is_readonly(parsed)


@pytest.mark.parametrize("sql", DESTRUCTIVE)
def test_destructive_statements_blocked(sql):
    parsed = parse_sql(sql)
    assert parsed.ok, sql  # sqlglot parses these fine; policy must reject
    assert not is_readonly(parsed), sql


def test_valid_query_grounded(schema):
    result = check(
        "SELECT u.name, SUM(o.amount) AS total FROM users u "
        "JOIN orders o ON u.user_id = o.user_id "
        "WHERE u.country = 'UK' GROUP BY u.name ORDER BY total",
        schema,
    )
    assert result.ok, result.to_dict()


def test_hallucinated_table_flagged(schema):
    result = check("SELECT name FROM custmers", schema)
    assert not result.ok
    assert result.hallucinated_tables == ("custmers",)


def test_hallucinated_unqualified_column_flagged(schema):
    result = check("SELECT nickname FROM users", schema)
    assert "nickname" in result.hallucinated_columns


def test_hallucinated_qualified_column_flagged(schema):
    result = check("SELECT u.nickname FROM users u", schema)
    assert "u.nickname" in result.hallucinated_columns


def test_case_insensitive_grounding(schema):
    result = check("SELECT NAME FROM USERS WHERE COUNTRY = 'UK'", schema)
    assert result.ok, result.to_dict()


def test_cte_columns_checked_at_definition_site(schema):
    # 'bad' does not exist in users; the CTE must not launder it.
    result = check("WITH x AS (SELECT bad FROM users) SELECT bad FROM x", schema)
    assert not result.ok
    assert "bad" in result.hallucinated_columns


def test_cte_valid_query_passes(schema):
    result = check(
        "WITH paid AS (SELECT user_id, amount FROM orders WHERE status = 'paid') "
        "SELECT user_id, SUM(amount) AS s FROM paid GROUP BY user_id",
        schema,
    )
    assert result.ok, result.to_dict()


def test_from_subquery_valid_query_passes(schema):
    result = check(
        "SELECT sub.user_id FROM (SELECT user_id FROM orders) sub",
        schema,
    )
    assert result.ok, result.to_dict()


def test_order_by_output_alias_passes(schema):
    result = check(
        "SELECT country, COUNT(*) AS n FROM users GROUP BY country ORDER BY n DESC", schema
    )
    assert result.ok, result.to_dict()


def test_rowid_alias_allowed(schema):
    result = check("SELECT rowid, name FROM users", schema)
    assert result.ok, result.to_dict()


def test_star_projection_passes(schema):
    result = check("SELECT * FROM orders o WHERE o.amount > 1", schema)
    assert result.ok, result.to_dict()
