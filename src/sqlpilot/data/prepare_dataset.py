"""Prepare Spider into leakage-safe SFT/GRPO/eval splits.

Leakage guard: splits are made **by ``db_id``**, never by row. Every
database is assigned wholly to train or wholly to held-out, so evaluation
queries only ever touch databases unseen during SFT and GRPO. The eval
file is a fixed stratified subset of the held-out pool; every checkpoint
(base / SFT / GRPO / quantised) is scored on that identical file.

Input layout (official Spider download)::

    spider/
      train.json  dev.json          # rows: db_id, question, query, difficulty?
      databases/<db_id>/<db_id>.sqlite

Rows from an external JSONL (e.g. a BIRD subset) may be appended with
``--extra-jsonl``; those rows must carry ``db_id``, ``question``, ``query``
(or ``sql``) and a resolvable ``db_path``.

Run:
    python -m sqlpilot.data.prepare_dataset --spider-dir data/raw/spider \
        --output-dir data/processed --eval-size 400
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sqlpilot.data.prompt_templates import clean_sql, reasoning_from_sql
from sqlpilot.data.schema_utils import build_ddl

DIFFICULTIES = ("easy", "medium", "hard", "extra")


def infer_difficulty(sql: str) -> str:
    """Heuristic difficulty label when the source data has none.

    Spider's train.json has no difficulty field (dev does); this maps AST
    complexity onto the same four buckets: ``easy / medium / hard / extra``.
    """
    try:
        import sqlglot
        from sqlglot import exp

        parsed = sqlglot.parse_one(clean_sql(sql), read="sqlite")
    except Exception:
        return "medium"
    if parsed is None:
        return "medium"
    n_selects = len(list(parsed.find_all(exp.Select)))
    n_joins = len(list(parsed.find_all(exp.Join)))
    has_group = parsed.find(exp.Group) is not None
    has_order = parsed.find(exp.Order) is not None
    if n_selects >= 3 or n_joins >= 4:
        return "extra"
    if n_selects == 2 or n_joins >= 2 or has_group:
        return "hard"
    if n_joins == 1 or parsed.find(exp.Where) is not None or has_order:
        return "medium"
    return "easy"


def normalize_difficulty(value: Any, sql: str) -> str:
    if isinstance(value, str) and value:
        label = value.strip().lower()
        if label == "extra_hard":
            label = "extra"
        if label in DIFFICULTIES:
            return label
    return infer_difficulty(sql)


def load_spider_rows(spider_dir: Path) -> list[dict[str, Any]]:
    """Load train + dev rows from a Spider directory.

    Accepts both the current layout (``train.json``) and the classic
    release layout (``train_spider.json``).
    """
    rows: list[dict[str, Any]] = []
    train_name = "train.json" if (spider_dir / "train.json").exists() else "train_spider.json"
    for file_name in (train_name, "dev.json"):
        path = spider_dir / file_name
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as fh:
            for item in json.load(fh):
                rows.append(
                    {
                        "db_id": item["db_id"],
                        "question": item["question"],
                        "query": item.get("query") or item.get("sql") or "",
                        "difficulty": item.get("difficulty"),
                    }
                )
    if not rows:
        raise FileNotFoundError(
            f"No train.json/train_spider.json/dev.json found under {spider_dir}. "
            "Download Spider (https://yale-lily.github.io/spider) and point "
            "--spider-dir at the extracted directory."
        )
    return rows


def load_extra_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows.append(
                {
                    "db_id": item["db_id"],
                    "question": item["question"],
                    "query": item.get("query") or item.get("sql") or "",
                    "difficulty": item.get("difficulty"),
                    "db_path": item["db_path"],
                }
            )
    return rows


def split_by_db(
    rows: list[dict[str, Any]],
    seed: int = 13,
    val_db_fraction: float = 0.12,
    eval_size: int = 400,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition rows into (train, val, eval) with disjoint db_ids.

    ``eval`` is a difficulty-stratified fixed subset of the held-out pool;
    remaining held-out rows form ``val``.
    """
    if not 0.0 < val_db_fraction < 1.0:
        raise ValueError(f"val_db_fraction must be in (0, 1), got {val_db_fraction}")
    rng = random.Random(seed)
    db_ids = sorted({row["db_id"] for row in rows})
    rng.shuffle(db_ids)
    n_val_dbs = max(1, round(len(db_ids) * val_db_fraction))
    val_db_ids = set(db_ids[:n_val_dbs])

    train = [row for row in rows if row["db_id"] not in val_db_ids]
    held_out = [row for row in rows if row["db_id"] in val_db_ids]

    # Stratified eval pick: round-robin across difficulty buckets so the
    # fixed test set keeps Spider's difficulty mix at any size.
    by_level: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in held_out:
        by_level[row["_difficulty"]].append(row)
    for bucket in by_level.values():
        rng.shuffle(bucket)
    eval_rows: list[dict[str, Any]] = []
    cursors = {level: 0 for level in by_level}
    levels = [lvl for lvl in DIFFICULTIES if lvl in by_level]
    while len(eval_rows) < min(eval_size, len(held_out)):
        progressed = False
        for level in levels:
            idx = cursors[level]
            if idx < len(by_level[level]):
                eval_rows.append(by_level[level][idx])
                cursors[level] += 1
                progressed = True
                if len(eval_rows) >= eval_size:
                    break
        if not progressed:
            break
    eval_ids = {id(row) for row in eval_rows}
    val = [row for row in held_out if id(row) not in eval_ids]
    return train, val, eval_rows


def materialize(
    rows: list[dict[str, Any]],
    resolve_db: Any,
    sample_rows_per_table: int = 1,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Attach DDL/reasoning to rows; returns (records, missing_db_files)."""
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    ddl_cache: dict[Path, str] = {}
    for idx, row in enumerate(rows):
        db_path = resolve_db(row)
        if db_path is None or not Path(db_path).exists():
            missing.append(str(row["db_id"]))
            continue
        db_path = Path(db_path)
        if db_path not in ddl_cache:
            ddl_cache[db_path] = build_ddl(db_path, sample_rows_per_table=sample_rows_per_table)
        gold_sql = clean_sql(row["query"])
        records.append(
            {
                "id": f"{row['db_id']}::{idx}",
                "db_id": row["db_id"],
                "question": row["question"],
                "gold_sql": gold_sql,
                "difficulty": row["_difficulty"],
                "ddl": ddl_cache[db_path],
                "db_path": str(db_path),
                "reasoning": reasoning_from_sql(gold_sql),
            }
        )
    return records, missing


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def prepare(
    spider_dir: str | Path,
    output_dir: str | Path,
    seed: int = 13,
    val_db_fraction: float = 0.12,
    eval_size: int = 400,
    sample_rows_per_table: int = 1,
    extra_jsonl: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full preparation and return the split manifest."""
    spider_dir = Path(spider_dir)
    output_dir = Path(output_dir)
    rows = load_spider_rows(spider_dir)
    if extra_jsonl is not None:
        rows.extend(load_extra_rows(Path(extra_jsonl)))
    for row in rows:
        row["_difficulty"] = normalize_difficulty(row.get("difficulty"), row["query"])

    def resolve_db(row: dict[str, Any]) -> Path | None:
        if row.get("db_path"):
            return Path(row["db_path"])
        for layout in ("databases", "database"):  # new layout, then classic
            candidate = spider_dir / layout / row["db_id"] / f"{row['db_id']}.sqlite"
            if candidate.exists():
                return candidate
        return None

    train_rows, val_rows, eval_rows = split_by_db(rows, seed, val_db_fraction, eval_size)
    splits: dict[str, list[dict[str, Any]]] = {}
    missing_all: list[str] = []
    for name, split_rows in (("train", train_rows), ("val", val_rows), ("eval", eval_rows)):
        records, missing = materialize(split_rows, resolve_db, sample_rows_per_table)
        splits[name] = records
        missing_all.extend(missing)
        write_jsonl(output_dir / f"{name}.jsonl", records)

    train_dbs = {r["db_id"] for r in splits["train"]}
    held_dbs = {r["db_id"] for r in splits["val"]} | {r["db_id"] for r in splits["eval"]}
    assert train_dbs.isdisjoint(held_dbs), "db_id leakage between train and held-out splits!"

    manifest: dict[str, Any] = {
        "seed": seed,
        "val_db_fraction": val_db_fraction,
        "db_overlap_train_vs_heldout": 0,
        "missing_db_rows_skipped": len(missing_all),
        "missing_db_examples": sorted(set(missing_all))[:50],
        "splits": {
            name: {
                "rows": len(records),
                "databases": len({r['db_id'] for r in records}),
                "difficulty": dict(Counter(r["difficulty"] for r in records)),
            }
            for name, records in splits.items()
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "splits.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--spider-dir", required=True, help="Directory with train.json/dev.json/databases/"
    )
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--val-db-fraction", type=float, default=0.12)
    parser.add_argument("--eval-size", type=int, default=400)
    parser.add_argument("--sample-rows-per-table", type=int, default=1)
    parser.add_argument(
        "--extra-jsonl", default=None, help="Optional extra JSONL rows (e.g. BIRD subset)"
    )
    args = parser.parse_args(argv)
    manifest = prepare(
        spider_dir=args.spider_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        val_db_fraction=args.val_db_fraction,
        eval_size=args.eval_size,
        sample_rows_per_table=args.sample_rows_per_table,
        extra_jsonl=args.extra_jsonl,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
