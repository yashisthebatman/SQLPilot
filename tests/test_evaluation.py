"""Evaluation harness tests with a fake generator (no model needed)."""

from __future__ import annotations

from pathlib import Path

from sqlpilot.evaluation.compare_runs import render_table
from sqlpilot.evaluation.eval_sql import run_evaluation, score_prediction, summarize

RECORDS = [
    {
        "id": "shop::0",
        "db_id": "shop",
        "question": "Name of user 1?",
        "gold_sql": "SELECT name FROM users WHERE user_id = 1",
        "difficulty": "easy",
        "ddl": "CREATE TABLE users (...);",
    },
    {
        "id": "shop::1",
        "db_id": "shop",
        "question": "Name of user 1 (hard)?",
        "gold_sql": "SELECT name FROM users WHERE user_id = 1",
        "difficulty": "hard",
        "ddl": "CREATE TABLE users (...);",
    },
]


def test_score_prediction_correct(db_path):
    pred = score_prediction(
        RECORDS[0],
        "<reasoning>x</reasoning>\n<sql>SELECT name FROM users WHERE user_id = 1</sql>",
        db_path,
        latency_ms=12.5,
    )
    assert pred["execution_match"] and pred["valid_syntax"] and not pred["hallucinated"]
    assert pred["predicted_sql"] == "SELECT name FROM users WHERE user_id = 1"


def test_score_prediction_hallucinated(db_path):
    pred = score_prediction(
        RECORDS[0],
        "<sql>SELECT nickname FROM users WHERE user_id = 1</sql>",
        db_path,
    )
    assert not pred["execution_match"]
    assert pred["hallucinated"] and pred["invalid_identifier_count"] == 1


def test_run_evaluation_with_fake_generator(db_path):
    completions = iter(
        [
            "<sql>SELECT name FROM users WHERE user_id = 1</sql>",
            "<sql>SELECT nickname FROM users WHERE user_id = 1</sql>",
        ]
    )

    def fake_generate(prompts):
        return [next(completions) for _ in prompts]

    predictions, wall_s = run_evaluation(
        RECORDS, fake_generate, resolve_db=lambda _r: Path(db_path), batch_size=2
    )
    assert wall_s >= 0
    summary = summarize(predictions)
    assert summary["n"] == 2
    assert summary["execution_accuracy_pct"] == 50.0
    assert summary["hallucination_rate_pct"] == 50.0
    assert summary["valid_sql_rate_pct"] == 100.0
    assert summary["difficulty_breakdown"]["easy"]["execution_accuracy_pct"] == 100.0
    assert summary["difficulty_breakdown"]["hard"]["execution_accuracy_pct"] == 0.0
    assert summary["avg_latency_ms"] is not None


def test_render_table_marks_missing_fields():
    table = render_table(
        [
            (
                "base",
                {
                    "n": 400,
                    "execution_accuracy_pct": 41.25,
                    "valid_sql_rate_pct": 88.0,
                    "hallucination_rate_pct": 9.5,
                    "avg_latency_ms": 120.0,
                    "p95_latency_ms": 240.0,
                    "peak_vram_gb": 3.1,
                    "tokens_per_sec": 55.0,
                },
            ),
            ("sft-not-run", {"n": 0}),
        ]
    )
    assert "| base | 400 | 41.25 |" in table
    assert "| sft-not-run | 0 | — |" in table
