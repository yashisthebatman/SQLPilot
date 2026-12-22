"""Composite execution-guided reward for GRPO (TRL-compatible).

Scoring (total ranges roughly -0.7 .. +1.5):

    +0.15  valid single ``<sql>...</sql>`` block
    +0.20  parses cleanly and is read-only
    +0.15  zero hallucinated tables/columns vs the live schema
    +1.00  execution result set matches gold exactly
    -0.50  destructive/blocked SQL, or execution timeout
    -0.10  prose outside the tags
    -0.10  completion longer than the char budget (~1000 tokens)

``reward_breakdown`` returns every component separately so reward hacking
(a model farming format points with wrong-but-valid SQL, say) shows up in
telemetry instead of hiding inside the scalar total.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlpilot.verifier.ast_checks import (
    is_readonly,
    load_schema_lower,
    parse_sql,
    validate_against_schema,
)
from sqlpilot.verifier.comparator import results_equal
from sqlpilot.verifier.sandbox import execute_readonly

FORMAT_REWARD = 0.15
SYNTAX_REWARD = 0.20
SCHEMA_REWARD = 0.15
EXECUTION_REWARD = 1.00
BLOCKED_PENALTY = -0.50
PROSE_PENALTY = -0.10
LENGTH_PENALTY = -0.10

DEFAULT_TIMEOUT_S = 2.0
DEFAULT_MAX_ROWS = 1000
DEFAULT_MAX_COMPLETION_CHARS = 4000  # ~1000 tokens at ~4 chars/token

_SQL_TAG_RE = re.compile(r"<sql>(.*?)</sql>", re.DOTALL | re.IGNORECASE)
_REASONING_TAG_RE = re.compile(r"<reasoning>.*?</reasoning>", re.DOTALL | re.IGNORECASE)


def text_of_completion(completion: Any) -> str:
    """Normalize TRL completions (str, chat-dict, or list of messages) to text."""
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        content = completion.get("content", "")
        return content if isinstance(content, str) else str(content)
    if isinstance(completion, (list, tuple)):
        return "\n".join(text_of_completion(part) for part in completion)
    return str(completion)


def extract_sql(text: str) -> str | None:
    """First ``<sql>...</sql>`` payload, stripped, or None."""
    match = _SQL_TAG_RE.search(text)
    if not match:
        return None
    payload = match.group(1).strip()
    return payload or None


def has_valid_format(text: str) -> bool:
    """Exactly one non-empty ``<sql>`` block (the format point's condition)."""
    matches = _SQL_TAG_RE.findall(text)
    return len(matches) == 1 and bool(matches[0].strip())


def _prose_outside_tags(text: str) -> str:
    without_sql = _SQL_TAG_RE.sub("", text)
    return _REASONING_TAG_RE.sub("", without_sql)


@lru_cache(maxsize=512)
def _gold_rows(db_path: str, gold_sql: str, timeout_s: float, max_rows: int) -> tuple:
    """Cache gold executions; GRPO re-scores the same gold per group."""
    result = execute_readonly(db_path, gold_sql, timeout_s=timeout_s, max_rows=max_rows)
    if not result.success:
        return (False, ())
    return (True, result.rows or ())


_schema_cache: dict[str, dict[str, set[str]]] = {}
_schema_lock = threading.Lock()


def _schema_for(db_path: str | Path) -> dict[str, set[str]]:
    key = str(db_path)
    with _schema_lock:
        if key not in _schema_cache:
            _schema_cache[key] = load_schema_lower(db_path)
        return _schema_cache[key]


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    components: dict[str, float] = field(default_factory=dict)
    sql: str | None = None
    execution_match: bool = False
    timed_out: bool = False
    blocked: bool = False
    hallucinated_tables: tuple[str, ...] = ()
    hallucinated_columns: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "components": dict(self.components),
            "sql": self.sql,
            "execution_match": self.execution_match,
            "timed_out": self.timed_out,
            "blocked": self.blocked,
            "hallucinated_tables": list(self.hallucinated_tables),
            "hallucinated_columns": list(self.hallucinated_columns),
        }


def reward_breakdown(
    completion: Any,
    gold_sql: str | None = None,
    db_path: str | Path | None = None,
    schema: dict[str, set[str]] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
    max_completion_chars: int = DEFAULT_MAX_COMPLETION_CHARS,
) -> RewardBreakdown:
    """Score one completion and expose every reward component."""
    text = text_of_completion(completion)
    components: dict[str, float] = {
        "format": FORMAT_REWARD if has_valid_format(text) else 0.0,
        "syntax_readonly": 0.0,
        "schema_grounding": 0.0,
        "execution_match": 0.0,
        "blocked_or_timeout": 0.0,
        "prose_outside_tags": PROSE_PENALTY if _prose_outside_tags(text).strip() else 0.0,
        "length": LENGTH_PENALTY if len(text) > max_completion_chars else 0.0,
    }

    sql = extract_sql(text)
    blocked = False
    timed_out = False
    execution_match = False
    hallucinated_tables: tuple[str, ...] = ()
    hallucinated_columns: tuple[str, ...] = ()

    if sql:
        parsed = parse_sql(sql)
        if parsed.ok and not is_readonly(parsed):
            components["blocked_or_timeout"] = BLOCKED_PENALTY
            blocked = True
        elif parsed.ok:
            components["syntax_readonly"] = SYNTAX_REWARD
            effective_schema = schema
            if effective_schema is None and db_path is not None:
                try:
                    effective_schema = _schema_for(db_path)
                except (FileNotFoundError, OSError):
                    effective_schema = None
            if effective_schema is not None:
                check = validate_against_schema(parsed, effective_schema)
                hallucinated_tables = check.hallucinated_tables
                hallucinated_columns = check.hallucinated_columns
                if check.ok:
                    components["schema_grounding"] = SCHEMA_REWARD
            if gold_sql is not None and db_path is not None:
                pred = execute_readonly(db_path, sql, timeout_s=timeout_s, max_rows=max_rows)
                if pred.timed_out:
                    components["blocked_or_timeout"] = BLOCKED_PENALTY
                    timed_out = True
                elif pred.blocked:
                    components["blocked_or_timeout"] = BLOCKED_PENALTY
                    blocked = True
                elif pred.success:
                    gold_ok, gold = _gold_rows(str(db_path), gold_sql, timeout_s, max_rows)
                    if gold_ok and results_equal(gold, pred.rows, gold_sql=gold_sql):
                        components["execution_match"] = EXECUTION_REWARD
                        execution_match = True

    return RewardBreakdown(
        total=round(sum(components.values()), 10),
        components=components,
        sql=sql,
        execution_match=execution_match,
        timed_out=timed_out,
        blocked=blocked,
        hallucinated_tables=hallucinated_tables,
        hallucinated_columns=hallucinated_columns,
    )


def compute_reward(
    completion: Any,
    gold_sql: str | None = None,
    db_path: str | Path | None = None,
    **kwargs: Any,
) -> float:
    """Scalar reward for one completion (see ``reward_breakdown``)."""
    return reward_breakdown(completion, gold_sql=gold_sql, db_path=db_path, **kwargs).total


def execution_reward(
    prompts: Any = None,
    completions: Any = None,
    completion_ids: Any = None,
    gold_sql: Any = None,
    db_path: Any = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
    **kwargs: Any,
) -> list[float]:
    """TRL ``GRPOTrainer`` reward function.

    TRL passes extra dataset columns as keyword lists, so dataset rows must
    carry ``gold_sql`` and ``db_path`` columns. ``db_path`` may also be
    passed under the plural ``db_paths``.
    """
    if completions is None:
        return []
    if gold_sql is None:
        gold_sql = kwargs.get("gold_sqls") or kwargs.get("query") or kwargs.get("sql")
    if db_path is None:
        db_path = kwargs.get("db_paths") or kwargs.get("db_paths_list")

    def _item(value: Any, index: int) -> Any:
        if isinstance(value, (list, tuple)):
            return value[index] if index < len(value) else None
        return value

    rewards: list[float] = []
    for index, completion in enumerate(completions):
        rewards.append(
            compute_reward(
                completion,
                gold_sql=_item(gold_sql, index),
                db_path=_item(db_path, index),
                timeout_s=timeout_s,
                max_rows=max_rows,
            )
        )
    return rewards


# Convenient alias documenting intent at call sites.
trl_reward_function = execution_reward


def append_rollout_log(path: str | Path, records: list[dict[str, Any]]) -> None:
    """Append GRPO rollout samples (completion + breakdown) as JSONL."""
    if not records:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
