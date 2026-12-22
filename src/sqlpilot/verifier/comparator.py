"""Result-set equivalence for execution accuracy.

Rules (matching how Text-to-SQL should be judged):
  * Column *names* are ignored (aliases differ freely); column *count* and
    row values must match.
  * Floats are compared at 1e-4 precision; ``2.0`` equals ``2``; ``-0.0``
    equals ``0``; NULL equals NULL.
  * If the gold SQL has a top-level ``ORDER BY`` rows must match in order;
    otherwise rows compare as multisets (duplicates count, order does not).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

from sqlpilot.verifier.ast_checks import parse_sql

FLOAT_TOLERANCE = 1e-4


def normalize_value(value: Any) -> Any:
    """Canonicalize one SQLite value for comparison."""
    if value is None:
        return None
    if isinstance(value, bool):  # bool is an int subclass; keep it distinct
        return int(value)
    if isinstance(value, float):
        rounded = round(value, 4)
        if rounded == int(rounded):
            return int(rounded)
        return rounded
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value
    return value


def normalize_rows(rows: Iterable[Sequence[Any]]) -> tuple[tuple[Any, ...], ...]:
    return tuple(tuple(normalize_value(v) for v in row) for row in rows)


def _widths_match(gold: Sequence[Sequence[Any]], pred: Sequence[Sequence[Any]]) -> bool:
    gold_widths = {len(row) for row in gold}
    pred_widths = {len(row) for row in pred}
    return gold_widths == pred_widths or (not gold and not pred_widths)


def has_order_by(sql: str) -> bool:
    """True iff the (single) statement has a top-level ORDER BY."""
    parsed = parse_sql(sql)
    if not parsed.ok or parsed.statement is None:
        return False
    return parsed.statement.args.get("order") is not None


def results_equal(
    gold_rows: Iterable[Sequence[Any]] | None,
    pred_rows: Iterable[Sequence[Any]] | None,
    gold_sql: str | None = None,
    ordered: bool | None = None,
) -> bool:
    """Execution-match predicate. ``ordered`` defaults to gold ORDER BY presence."""
    if gold_rows is None or pred_rows is None:
        return False
    gold = normalize_rows(gold_rows)
    pred = normalize_rows(pred_rows)
    if len(gold) != len(pred):
        return False
    if not _widths_match(gold, pred):
        return False
    if ordered is None:
        ordered = has_order_by(gold_sql) if gold_sql else False
    if ordered:
        return gold == pred
    return Counter(gold) == Counter(pred)
