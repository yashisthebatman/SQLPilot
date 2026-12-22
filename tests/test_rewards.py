"""Composite GRPO reward tests: exact component arithmetic."""

from __future__ import annotations

from sqlpilot.verifier.rewards import (
    compute_reward,
    execution_reward,
    extract_sql,
    has_valid_format,
    reward_breakdown,
)

GOLD = "SELECT name FROM users WHERE user_id = 1"


def wrap(sql: str, reasoning: str = "look up user 1") -> str:
    return f"<reasoning>{reasoning}</reasoning>\n<sql>{sql}</sql>"


def test_extract_sql_helpers():
    text = wrap("SELECT 1")
    assert extract_sql(text) == "SELECT 1"
    assert has_valid_format(text)
    assert extract_sql("no tags here") is None
    assert not has_valid_format("<sql>SELECT 1</sql><sql>SELECT 2</sql>")
    assert not has_valid_format("<sql>  </sql>")


def test_perfect_completion_scores_max(db_path):
    breakdown = reward_breakdown(wrap(GOLD), gold_sql=GOLD, db_path=db_path)
    assert breakdown.components == {
        "format": 0.15,
        "syntax_readonly": 0.20,
        "schema_grounding": 0.15,
        "execution_match": 1.00,
        "blocked_or_timeout": 0.0,
        "prose_outside_tags": 0.0,
        "length": 0.0,
    }
    assert breakdown.total == 1.5
    assert breakdown.execution_match


def test_valid_but_wrong_result(db_path):
    sql = "SELECT name FROM users WHERE user_id = 2"
    breakdown = reward_breakdown(wrap(sql), gold_sql=GOLD, db_path=db_path)
    assert breakdown.total == 0.5  # format + syntax + schema, no execution point
    assert not breakdown.execution_match


def test_hallucinated_column_loses_schema_and_execution_points(db_path):
    breakdown = reward_breakdown(
        wrap("SELECT nickname FROM users WHERE user_id = 1"),
        gold_sql=GOLD, db_path=db_path,
    )
    assert breakdown.hallucinated_columns == ("nickname",)
    assert breakdown.components["schema_grounding"] == 0.0
    assert breakdown.components["execution_match"] == 0.0
    assert breakdown.total == 0.35


def test_destructive_sql_penalized(db_path):
    breakdown = reward_breakdown(
        wrap("DROP TABLE users"), gold_sql=GOLD, db_path=db_path
    )
    assert breakdown.blocked
    assert breakdown.components["blocked_or_timeout"] == -0.50
    assert breakdown.total == -0.35  # format point minus destructive penalty


def test_timeout_penalized(db_path):
    sql = (
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt) "
        "SELECT MAX(x) FROM cnt"
    )
    breakdown = reward_breakdown(
        wrap(sql), gold_sql=GOLD, db_path=db_path, timeout_s=0.5
    )
    assert breakdown.timed_out
    assert breakdown.components["blocked_or_timeout"] == -0.50
    assert breakdown.total == 0.0  # 0.15 + 0.20 + 0.15 - 0.50


def test_missing_tags_scores_zero_minus_prose(db_path):
    breakdown = reward_breakdown(
        "The answer is SELECT name FROM users", gold_sql=GOLD, db_path=db_path
    )
    assert breakdown.sql is None
    assert breakdown.total == -0.10


def test_prose_outside_tags_penalized(db_path):
    text = "Here is the query:\n" + wrap(GOLD)
    breakdown = reward_breakdown(text, gold_sql=GOLD, db_path=db_path)
    assert breakdown.components["prose_outside_tags"] == -0.10
    assert breakdown.total == 1.4


def test_unordered_execution_match(db_path):
    gold = "SELECT name FROM users WHERE country = 'UK'"
    pred = "SELECT name FROM users WHERE country = 'UK' ORDER BY name DESC"
    breakdown = reward_breakdown(wrap(pred), gold_sql=gold, db_path=db_path)
    # Gold has no ORDER BY, so row order must not matter.
    assert breakdown.execution_match
    assert breakdown.total == 1.5


def test_ordered_execution_mismatch(db_path):
    gold = "SELECT name FROM users ORDER BY user_id"
    pred = "SELECT name FROM users ORDER BY user_id DESC"
    breakdown = reward_breakdown(wrap(pred), gold_sql=gold, db_path=db_path)
    assert not breakdown.execution_match


def test_compute_reward_matches_breakdown(db_path):
    completion = wrap(GOLD)
    assert compute_reward(completion, gold_sql=GOLD, db_path=db_path) == 1.5


def test_trl_batch_signature(db_path):
    completions = [wrap(GOLD), wrap("SELECT name FROM users WHERE user_id = 2")]
    rewards = execution_reward(
        prompts=["ignored", "ignored"],
        completions=completions,
        gold_sql=[GOLD, GOLD],
        db_path=str(db_path),
    )
    assert rewards == [1.5, 0.5]


def test_trl_conversational_completion(db_path):
    completion = [{"role": "assistant", "content": wrap(GOLD)}]
    assert compute_reward(completion, gold_sql=GOLD, db_path=db_path) == 1.5
