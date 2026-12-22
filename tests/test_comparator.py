"""Result-set equivalence tests: ordering, NULLs, floats, duplicates."""

from __future__ import annotations

from sqlpilot.verifier.comparator import has_order_by, normalize_value, results_equal

GOLD = "SELECT name FROM users"


def test_unordered_multiset_match_ignores_row_order():
    gold = [("Ada",), ("Ben",), ("Cid",)]
    pred = [("Cid",), ("Ada",), ("Ben",)]
    assert results_equal(gold, pred, gold_sql=GOLD)


def test_ordered_match_requires_order():
    gold_sql = "SELECT name FROM users ORDER BY user_id"
    gold = [("Ada",), ("Ben",)]
    assert results_equal(gold, [("Ada",), ("Ben",)], gold_sql=gold_sql)
    assert not results_equal(gold, [("Ben",), ("Ada",)], gold_sql=gold_sql)


def test_has_order_by_detection():
    assert has_order_by("SELECT a FROM t ORDER BY a")
    assert not has_order_by("SELECT a FROM t")
    assert not has_order_by("not sql at all")


def test_duplicates_count():
    assert not results_equal([(1,), (1,)], [(1,)], gold_sql=GOLD)
    assert results_equal([(1,), (1,)], [(1,), (1,)], gold_sql=GOLD)


def test_float_tolerance():
    assert results_equal([(1.00001,)], [(1.0,)], gold_sql=GOLD)
    assert results_equal([(20.0,)], [(20,)], gold_sql=GOLD)  # int/float unified
    assert not results_equal([(1.001,)], [(1.0,)], gold_sql=GOLD)
    assert normalize_value(-0.0) == 0


def test_null_handling():
    assert results_equal([(None, "x")], [(None, "x")], gold_sql=GOLD)
    assert not results_equal([(None,)], [(0,)], gold_sql=GOLD)


def test_column_count_mismatch():
    assert not results_equal([("a", "b")], [("a",)], gold_sql=GOLD)


def test_length_mismatch_and_none():
    assert not results_equal([(1,)], [(1,), (2,)], gold_sql=GOLD)
    assert not results_equal(None, [(1,)], gold_sql=GOLD)
    assert not results_equal([(1,)], None, gold_sql=GOLD)


def test_empty_results_equal():
    assert results_equal([], [], gold_sql=GOLD)


def test_strings_are_case_sensitive():
    assert not results_equal([("ada",)], [("Ada",)], gold_sql=GOLD)
