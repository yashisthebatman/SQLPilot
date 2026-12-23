"""CPU-safe tests for training data builders and reward logging (no torch)."""

from __future__ import annotations

import json

import pytest

from sqlpilot.training.common import filter_kwargs
from sqlpilot.training.train_grpo import (
    _ensure_single_gpu_visible,
    build_grpo_records,
    make_reward_function,
)
from sqlpilot.training.train_sft import build_sft_dataset

RECORD = {
    "db_id": "shop",
    "question": "What is the name of user 1?",
    "gold_sql": "SELECT name FROM users WHERE user_id = 1",
    "ddl": "CREATE TABLE users (user_id INTEGER PRIMARY KEY, name TEXT);",
    "difficulty": "easy",
    "reasoning": "Query users; filter by user_id.",
}


def test_ensure_single_gpu_visible(monkeypatch):
    # Regression: GRPOTrainer rejects nn.DataParallel on multi-GPU Kaggle.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    _ensure_single_gpu_visible()
    import os

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    # Under torchrun each rank owns its device: leave env untouched.
    monkeypatch.setenv("RANK", "1")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _ensure_single_gpu_visible()
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_filter_kwargs_drops_unknown_and_aliases_max_length():
    class FakeTrainerConfig:
        def __init__(self, max_length=None, output_dir="x", **_ignored):
            pass

    class Strict:
        def __init__(self, max_length=None):
            pass

    out = filter_kwargs(Strict, {"max_seq_length": 1280, "bogus": 1})
    assert out == {"max_length": 1280}
    assert filter_kwargs(FakeTrainerConfig, {"bogus": 1}) == {"bogus": 1}


def test_build_sft_dataset_prompt_completion():
    pytest.importorskip("datasets")
    dataset = build_sft_dataset([RECORD])
    row = dataset[0]
    assert row["prompt"].endswith("### Response\n")
    assert "<sql>SELECT name FROM users WHERE user_id = 1</sql>" in row["completion"]


def test_build_sft_dataset_without_reasoning():
    pytest.importorskip("datasets")
    dataset = build_sft_dataset([RECORD], include_reasoning=False)
    assert dataset[0]["completion"] == "<sql>SELECT name FROM users WHERE user_id = 1</sql>"


def test_build_grpo_records_resolves_db(db_path):
    record = {**RECORD, "db_path": str(db_path)}
    rows = build_grpo_records([record])
    assert len(rows) == 1
    assert rows[0]["gold_sql"] == RECORD["gold_sql"]
    assert rows[0]["db_path"].endswith("shop.sqlite")
    assert "### Response" in rows[0]["prompt"]


def test_build_grpo_records_drops_unresolvable():
    record = {**RECORD, "db_path": "/nonexistent/nope.sqlite"}
    assert build_grpo_records([record]) == []


def test_reward_logging_wrapper(db_path, tmp_path):
    rollout_log = tmp_path / "rollouts.jsonl"
    telemetry_log = tmp_path / "telemetry.jsonl"
    reward_fn = make_reward_function(
        rollout_log_path=rollout_log, telemetry_log_path=telemetry_log
    )
    completions = [
        "<reasoning>x</reasoning>\n<sql>SELECT name FROM users WHERE user_id = 1</sql>",
        "<reasoning>x</reasoning>\n<sql>DROP TABLE users</sql>",
    ]
    rewards = reward_fn(
        prompts=["a", "b"],
        completions=completions,
        gold_sql=[RECORD["gold_sql"], RECORD["gold_sql"]],
        db_path=[str(db_path), str(db_path)],
        db_id=["shop", "shop"],
    )
    assert rewards == [1.5, -0.35]

    rollouts = [json.loads(line) for line in rollout_log.read_text().splitlines()]
    assert len(rollouts) == 2
    assert rollouts[0]["execution_match"] is True
    assert rollouts[1]["blocked"] is True

    telemetry = [json.loads(line) for line in telemetry_log.read_text().splitlines()]
    assert telemetry[0]["n"] == 2
    assert telemetry[0]["frac_execution_match"] == 0.5
    assert telemetry[0]["std_reward"] > 0
