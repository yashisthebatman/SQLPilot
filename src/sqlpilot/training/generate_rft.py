"""Rejection-sampling fine-tuning (RFT/STaR) + DPO pair generation.

One sampling pass over the *train* split with the current policy produces
two datasets:

  * ``rft.jsonl`` — for every prompt, up to ``max_per_prompt`` distinct
    self-generated completions whose execution result exactly matches gold.
    Continued SFT on these (``train_sft --init-adapter <prev> --data
    rft.jsonl``) reinforces the model's own correct reasoning modes instead
    of only teacher-forced gold text — the core STaR/RFT effect, and cheap:
    no RL infrastructure, just sampling + the deterministic verifier.
  * ``dpo_pairs.jsonl`` — execution-verified preference pairs
    (correct completion vs the hardest incorrect one: highest reward among
    failures, i.e. valid-looking SQL with a wrong result or hallucinated
    schema) for ``train_dpo.py``.

Generation reuses ``evaluation.eval_sql.build_generator`` (sampling mode)
and ``verifier.rewards.reward_breakdown`` — the same code paths as eval and
GRPO, so "correct" here means exactly the reward's execution-match bit.

Usage:
    python -m sqlpilot.training.generate_rft \
        --data data/processed/train.jsonl --db-root data/raw/spider/databases \
        --base-model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter outputs/sft-1p5b-t4 \
        --num-samples 8 --temperature 0.8 \
        --output-rft eval_outputs/rft_round1.jsonl \
        --output-dpo eval_outputs/dpo_pairs_round1.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from sqlpilot.data.prompt_templates import build_prompt_text, clean_sql, reasoning_from_sql
from sqlpilot.training.common import index_databases, resolve_db_path
from sqlpilot.verifier.rewards import extract_sql, reward_breakdown

_REASONING_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL)


def _reasoning_of(completion: str, sql: str) -> str:
    match = _REASONING_RE.search(completion or "")
    if match and match.group(1).strip():
        return " ".join(match.group(1).split())
    return reasoning_from_sql(sql)


def build_rft_and_pairs(
    per_record_candidates: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    max_per_prompt: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Turn scored rollouts into (RFT records, DPO pairs). Pure logic.

    Each candidate dict needs: completion, sql, execution_match,
    reward_total. Records keep the prepare_dataset output schema so the
    RFT file drops straight into ``train_sft --data``.
    """
    rft_records: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    for record, candidates in per_record_candidates:
        correct = [c for c in candidates if c.get("execution_match") and c.get("sql")]
        incorrect = [c for c in candidates if not c.get("execution_match") and c.get("sql")]

        seen_sql: set[str] = set()
        kept = 0
        for cand in sorted(correct, key=lambda c: -c.get("reward_total", 0.0)):
            sql_key = clean_sql(cand["sql"]).lower()
            if sql_key in seen_sql:
                continue
            seen_sql.add(sql_key)
            rft_records.append(
                {
                    "id": f"{record.get('id', record['db_id'])}::rft{kept}",
                    "db_id": record["db_id"],
                    "question": record["question"],
                    "gold_sql": clean_sql(cand["sql"]),
                    "difficulty": record.get("difficulty", ""),
                    "ddl": record["ddl"],
                    "db_path": record.get("db_path", ""),
                    "reasoning": _reasoning_of(cand["completion"], cand["sql"]),
                }
            )
            kept += 1
            if kept >= max_per_prompt:
                break

        if correct and incorrect:
            chosen = max(correct, key=lambda c: c.get("reward_total", 0.0))
            # Hardest negative: the incorrect completion the reward likes
            # most (valid format/SQL, wrong answer) teaches the most.
            rejected = max(incorrect, key=lambda c: c.get("reward_total", 0.0))
            if chosen["completion"].strip() != rejected["completion"].strip():
                dpo_pairs.append(
                    {
                        "prompt": build_prompt_text(record["question"], record["ddl"]),
                        "chosen": chosen["completion"],
                        "rejected": rejected["completion"],
                        "db_id": record["db_id"],
                        "difficulty": record.get("difficulty", ""),
                    }
                )
    return rft_records, dpo_pairs


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate(
    records: list[dict[str, Any]],
    generate_batch: Any,
    resolve_db: Any,
    num_samples: int = 8,
    batch_size: int = 8,
    timeout_s: float = 2.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Sample k completions per record, score with the verifier, build datasets."""
    per_record: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        prompts = [build_prompt_text(r["question"], r["ddl"]) for r in batch]
        expanded = [p for p in prompts for _ in range(num_samples)]
        completions = generate_batch(expanded)
        for idx, record in enumerate(batch):
            db_path = resolve_db(record)
            if db_path is None:
                raise FileNotFoundError(
                    f"Cannot resolve database for record {record.get('id')}; pass --db-root."
                )
            cands: list[dict[str, Any]] = []
            for j in range(num_samples):
                completion = completions[idx * num_samples + j]
                breakdown = reward_breakdown(
                    completion,
                    gold_sql=record["gold_sql"],
                    db_path=db_path,
                    timeout_s=timeout_s,
                )
                cands.append(
                    {
                        "completion": completion,
                        "sql": breakdown.sql or extract_sql(completion),
                        "execution_match": breakdown.execution_match,
                        "reward_total": breakdown.total,
                    }
                )
            per_record.append((record, cands))
    rft_records, dpo_pairs = build_rft_and_pairs(per_record)
    covered = {
        record.get("id", record["db_id"])
        for record, cands in per_record
        if any(c["execution_match"] and c["sql"] for c in cands)
    }
    stats = {
        "prompts": len(records),
        "prompts_with_correct_rollout": len(covered),
        "coverage_pct": round(100.0 * len(covered) / max(len(records), 1), 2),
        "rft_records": len(rft_records),
        "dpo_pairs": len(dpo_pairs),
        "num_samples": num_samples,
    }
    return rft_records, dpo_pairs, stats


def load_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/processed/train.jsonl")
    parser.add_argument("--db-root", default=None)
    parser.add_argument("--base-model", required=True)
    parser.add_argument(
        "--adapter", default=None, help="Policy adapter to sample from (SFT checkpoint)"
    )
    parser.add_argument("--output-rft", required=True)
    parser.add_argument("--output-dpo", required=True)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--limit", type=int, default=None, help="Debug: first N train rows")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)

    from sqlpilot.evaluation.eval_sql import build_generator

    records = load_records(args.data)
    if args.limit:
        records = records[: args.limit]
    db_index = index_databases(args.db_root)
    generate_batch, _stats = build_generator(
        args.base_model,
        adapter=args.adapter,
        temperature=args.temperature,
    )
    rft_records, dpo_pairs, stats = generate(
        records,
        generate_batch,
        resolve_db=lambda r: resolve_db_path(r, db_index),
        num_samples=args.num_samples,
        batch_size=args.batch_size,
    )
    write_jsonl(args.output_rft, rft_records)
    write_jsonl(args.output_dpo, dpo_pairs)
    print(json.dumps(stats, indent=2))
    print(f"RFT -> {args.output_rft} | DPO pairs -> {args.output_dpo}")


if __name__ == "__main__":
    main()
