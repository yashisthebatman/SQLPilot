"""Tests for DDL serialization, prompt formatting and db_id-disjoint splits."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from sqlpilot.data.prepare_dataset import infer_difficulty, prepare
from sqlpilot.data.prompt_templates import build_prompt_text, format_target, reasoning_from_sql
from sqlpilot.data.schema_utils import build_ddl, load_schema


def test_build_ddl_contains_create_and_samples(db_path):
    ddl = build_ddl(db_path, sample_rows_per_table=1)
    assert "CREATE TABLE users" in ddl
    assert "PRIMARY KEY" in ddl
    assert "REFERENCES users" in ddl
    assert "-- sample rows from users" in ddl
    assert "Ada" in ddl  # sample values surface value formats to the model


def test_build_ddl_without_samples(db_path):
    ddl = build_ddl(db_path, include_samples=False)
    assert "-- sample rows" not in ddl


def test_load_schema(db_path):
    schema = load_schema(db_path)
    assert schema["users"] == ["user_id", "name", "country"]
    assert "sqlite_sequence" not in schema


def test_format_target_with_and_without_reasoning():
    with_r = format_target("SELECT name FROM users WHERE country = 'UK';")
    assert with_r.startswith("<reasoning>")
    assert "<sql>SELECT name FROM users WHERE country = 'UK'</sql>" in with_r  # trailing ; stripped

    direct = format_target("SELECT 1;", include_reasoning=False)
    assert direct == "<sql>SELECT 1</sql>"


def test_reasoning_from_sql_mentions_structure():
    plan = reasoning_from_sql(
        "SELECT u.country, SUM(o.amount) FROM users u JOIN orders o "
        "ON u.user_id = o.user_id GROUP BY u.country ORDER BY 2 DESC"
    )
    assert "Join" in plan and "users" in plan and "orders" in plan
    assert "group" in plan.lower()


def test_prompt_text_has_all_sections():
    text = build_prompt_text("How many users?", "CREATE TABLE users (user_id INTEGER);")
    assert "### System" in text and "Never invent names" in text
    assert "### Schema" in text and "### Question" in text and text.endswith("### Response\n")


def test_infer_difficulty_buckets():
    assert infer_difficulty("SELECT name FROM users") == "easy"
    assert infer_difficulty("SELECT name FROM users WHERE country = 'UK'") == "medium"
    assert (
        infer_difficulty(
            "SELECT country, COUNT(*) FROM users JOIN orders USING (user_id) GROUP BY country"
        )
        == "hard"
    )
    assert (
        infer_difficulty(
            "SELECT * FROM (SELECT a FROM t1 JOIN t2 USING (id) JOIN t3 USING (id)) "
            "WHERE x IN (SELECT y FROM t4 JOIN t5 USING (id))"
        )
        == "extra"
    )


def _write_spider(root: Path, n_dbs: int = 10) -> None:
    databases = root / "databases"
    items = []
    for i in range(n_dbs):
        db_id = f"db{i}"
        db_dir = databases / db_id
        db_dir.mkdir(parents=True)
        conn = sqlite3.connect(db_dir / f"{db_id}.sqlite")
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, label TEXT)")
        conn.execute("INSERT INTO t VALUES (1, 'one')")
        conn.commit()
        conn.close()
        items.append(
            {
                "db_id": db_id,
                "question": f"How many rows in db {i}?",
                "query": "SELECT COUNT(*) FROM t",
                "difficulty": "easy",
            }
        )
        items.append(
            {
                "db_id": db_id,
                "question": f"List labels in db {i}",
                "query": "SELECT label FROM t WHERE id > 0",
                "difficulty": "medium",
            }
        )
    (root / "train.json").write_text(json.dumps(items), encoding="utf-8")
    (root / "dev.json").write_text("[]", encoding="utf-8")


def test_prepare_accepts_classic_spider_layout(tmp_path):
    # Classic release: train_spider.json + database/ (singular).
    root = tmp_path / "spider_old"
    for i in range(4):
        db_dir = root / "database" / f"db{i}"
        db_dir.mkdir(parents=True)
        conn = sqlite3.connect(db_dir / f"db{i}.sqlite")
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        conn.commit()
        conn.close()
    items = [
        {"db_id": f"db{i}", "question": "q?", "sql": "SELECT id FROM t"}
        for i in range(4)
    ]
    (root / "train_spider.json").write_text(json.dumps(items), encoding="utf-8")
    (root / "dev.json").write_text("[]", encoding="utf-8")
    out = tmp_path / "processed_old"
    manifest = prepare(root, out, seed=3, val_db_fraction=0.5, eval_size=1)
    assert manifest["missing_db_rows_skipped"] == 0
    total = sum(s["rows"] for s in manifest["splits"].values())
    assert total == 4


def test_prepare_splits_are_db_disjoint(tmp_path):
    spider = tmp_path / "spider"
    _write_spider(spider)
    out = tmp_path / "processed"
    manifest = prepare(spider, out, seed=7, val_db_fraction=0.3, eval_size=3)

    def load(name):
        return [json.loads(line) for line in (out / f"{name}.jsonl").read_text().splitlines()]

    train, val, evaluation = load("train"), load("val"), load("eval")
    train_dbs = {r["db_id"] for r in train}
    held_dbs = {r["db_id"] for r in val} | {r["db_id"] for r in evaluation}
    assert train_dbs.isdisjoint(held_dbs), "db_id leakage!"
    assert train_dbs | held_dbs == {f"db{i}" for i in range(10)}
    assert len(evaluation) == 3
    assert manifest["db_overlap_train_vs_heldout"] == 0
    assert manifest["missing_db_rows_skipped"] == 0
    for record in train + val + evaluation:
        assert record["ddl"].startswith("CREATE TABLE t")
        assert record["gold_sql"] and not record["gold_sql"].endswith(";")
        assert record["reasoning"]
