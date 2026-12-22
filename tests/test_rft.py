"""RFT/DPO dataset builders + self-consistency selection (CPU, fake generator)."""

from __future__ import annotations

from pathlib import Path

from sqlpilot.evaluation.eval_sql import run_evaluation, select_self_consistent, summarize
from sqlpilot.training.generate_rft import build_rft_and_pairs

RECORD = {
    "id": "db::0",
    "db_id": "shop",
    "question": "Name of user 1?",
    "gold_sql": "SELECT name FROM users WHERE user_id = 1",
    "ddl": "CREATE TABLE users (user_id INTEGER, name TEXT);",
    "difficulty": "easy",
    "db_path": "",
}


def cand(sql, reward, match, completion=None):
    return {
        "completion": completion or f"<sql>{sql}</sql>",
        "sql": sql,
        "execution_match": match,
        "reward_total": reward,
        "_signature": ("rows", ((sql,),)),
    }


def test_build_rft_dedupes_and_caps():
    correct_sql = "SELECT name FROM users WHERE user_id = 1"
    candidates = [
        cand(correct_sql, 1.5, True),
        cand(correct_sql + " ", 1.5, True),  # duplicate after clean
        cand("SELECT name FROM users WHERE user_id IN (1)", 1.5, True),
        cand("SELECT name FROM users WHERE user_id = 2", 0.5, False),
    ]
    rft, pairs = build_rft_and_pairs([(RECORD, candidates)], max_per_prompt=2)
    assert len(rft) == 2
    assert rft[0]["gold_sql"] == correct_sql
    assert len(pairs) == 1
    assert pairs[0]["chosen"].startswith("<sql>SELECT name FROM users WHERE user_id = 1")
    assert "user_id = 2" in pairs[0]["rejected"]
    assert pairs[0]["prompt"].endswith("### Response\n")


def test_build_rft_no_correct_no_pair():
    candidates = [cand("SELECT 1", 0.5, False), cand("SELECT 2", 0.5, False)]
    rft, pairs = build_rft_and_pairs([(RECORD, candidates)])
    assert rft == [] and pairs == []


def test_build_rft_hardest_negative_selected():
    correct = cand("SELECT name FROM users WHERE user_id = 1", 1.5, True)
    easy_neg = cand("garbage", -0.5, False)
    hard_neg = cand("SELECT name FROM users WHERE user_id = 2", 0.5, False)
    _, pairs = build_rft_and_pairs([(RECORD, [correct, easy_neg, hard_neg])])
    assert "user_id = 2" in pairs[0]["rejected"]


def test_select_self_consistent_majority_wins():
    a = cand("SELECT name FROM users WHERE user_id = 1", 1.5, True)
    a["execution_match"] = True
    b = dict(a)
    wrong = cand("SELECT name FROM users WHERE user_id = 2", 0.5, False)
    wrong["_signature"] = ("rows", (("Ben",),))
    a["_signature"] = b["_signature"] = ("rows", (("Ada",),))
    chosen, agreement = select_self_consistent([wrong, a, b])
    assert chosen["execution_match"]
    assert agreement == 2 / 3


def test_run_evaluation_self_consistency(db_path):
    completions = iter(
        [
            "<sql>SELECT name FROM users WHERE user_id = 2</sql>",  # wrong first
            "<sql>SELECT name FROM users WHERE user_id = 1</sql>",  # correct
            "<sql>SELECT name FROM users WHERE user_id = 1</sql>",  # correct again
        ]
    )
    predictions, _wall = run_evaluation(
        [RECORD],
        generate_batch=lambda prompts: [next(completions) for _ in prompts],
        resolve_db=lambda _r: Path(db_path),
        batch_size=1,
        num_samples=3,
    )
    assert len(predictions) == 1
    pred = predictions[0]
    assert pred["execution_match"]
    assert pred["sc_oracle_correct"] is True
    assert pred["sc_agreement"] == round(2 / 3, 3)
    summary = summarize(predictions)
    assert summary["execution_accuracy_pct"] == 100.0
    assert summary["oracle_at_k_pct"] == 100.0
    assert summary["self_consistency_k"] == 3
