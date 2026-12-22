"""Batched evaluation on the fixed, db-disjoint eval split.

Every checkpoint (base zero-shot, Stage-1 SFT, Stage-2 GRPO, quantised
export) is scored by the *same* verifier used for GRPO rewards, on the
*same* ``eval.jsonl``. Metrics: execution accuracy (overall + by
difficulty), valid read-only SQL rate, schema hallucination rate,
amortized per-query latency, p95 latency, peak VRAM, tokens/sec.

Usage:
    python -m sqlpilot.evaluation.eval_sql \
        --data data/processed/eval.jsonl --db-root data/raw/spider/databases \
        --base-model Qwen/Qwen2.5-Coder-3B-Instruct --adapter outputs/sft-t4 \
        --output eval_outputs/sft_predictions.jsonl \
        --summary eval_outputs/sft_summary.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from sqlpilot.data.prompt_templates import build_prompt_text
from sqlpilot.training.common import index_databases, resolve_db_path
from sqlpilot.verifier.rewards import reward_breakdown

GenerateBatchFn = Callable[[list[str]], list[str]]


def score_prediction(
    record: dict[str, Any],
    completion: str,
    db_path: str | Path,
    timeout_s: float = 2.0,
    max_rows: int = 1000,
    latency_ms: float | None = None,
) -> dict[str, Any]:
    """Score one prediction with the GRPO verifier (single source of truth)."""
    breakdown = reward_breakdown(
        completion,
        gold_sql=record["gold_sql"],
        db_path=db_path,
        timeout_s=timeout_s,
        max_rows=max_rows,
    )
    invalid_count = len(breakdown.hallucinated_tables) + len(breakdown.hallucinated_columns)
    return {
        "id": record.get("id"),
        "db_id": record["db_id"],
        "difficulty": record.get("difficulty", ""),
        "question": record["question"],
        "gold_sql": record["gold_sql"],
        "completion": completion,
        "predicted_sql": breakdown.sql,
        "execution_match": breakdown.execution_match,
        "valid_syntax": breakdown.components["syntax_readonly"] > 0,
        "hallucinated": invalid_count > 0,
        "invalid_identifier_count": invalid_count,
        "hallucinated_tables": list(breakdown.hallucinated_tables),
        "hallucinated_columns": list(breakdown.hallucinated_columns),
        "blocked_or_timeout": breakdown.blocked or breakdown.timed_out,
        "reward_total": breakdown.total,
        "latency_ms": latency_ms,
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[rank]


def summarize(
    predictions: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate prediction dicts into the standard summary schema."""
    n = len(predictions)
    by_difficulty: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pred in predictions:
        by_difficulty[pred.get("difficulty") or "unknown"].append(pred)
    latencies = [p["latency_ms"] for p in predictions if p.get("latency_ms") is not None]

    def _rate(items: list[dict[str, Any]], key: str) -> float:
        if not items:
            return 0.0
        return round(100.0 * sum(1 for i in items if i.get(key)) / len(items), 2)

    summary: dict[str, Any] = {
        "n": n,
        "execution_accuracy_pct": _rate(predictions, "execution_match"),
        "valid_sql_rate_pct": _rate(predictions, "valid_syntax"),
        "hallucination_rate_pct": _rate(predictions, "hallucinated"),
        "blocked_or_timeout_rate_pct": _rate(predictions, "blocked_or_timeout"),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "p95_latency_ms": (
            round(_percentile(latencies, 95), 2) if latencies else None
        ),
        "difficulty_breakdown": {
            level: {
                "n": len(items),
                "execution_accuracy_pct": _rate(items, "execution_match"),
            }
            for level, items in sorted(by_difficulty.items())
        },
    }
    if extra:
        summary.update(extra)
    return summary


def run_evaluation(
    records: list[dict[str, Any]],
    generate_batch: GenerateBatchFn,
    resolve_db: Callable[[dict[str, Any]], Path | None],
    batch_size: int = 8,
    timeout_s: float = 2.0,
) -> tuple[list[dict[str, Any]], float]:
    """Generate in batches and score. Returns (predictions, gen_wall_seconds)."""
    predictions: list[dict[str, Any]] = []
    total_gen_s = 0.0
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        prompts = [build_prompt_text(r["question"], r["ddl"]) for r in batch]
        tick = time.perf_counter()
        completions = generate_batch(prompts)
        elapsed_s = time.perf_counter() - tick
        total_gen_s += elapsed_s
        amortized_ms = 1000.0 * elapsed_s / max(len(batch), 1)
        for record, completion in zip(batch, completions, strict=True):
            db_path = resolve_db(record)
            if db_path is None:
                raise FileNotFoundError(
                    f"Cannot resolve database for eval row {record.get('id')} "
                    f"(db_id={record.get('db_id')}); pass --db-root with the Spider databases dir."
                )
            predictions.append(
                score_prediction(
                    record,
                    completion,
                    db_path,
                    timeout_s=timeout_s,
                    latency_ms=amortized_ms,
                )
            )
    return predictions, total_gen_s


def build_generator(
    base_model: str,
    adapter: str | None = None,
    load_in_4bit: bool = True,
    max_new_tokens: int = 256,
    batch_size: int = 8,
) -> tuple[GenerateBatchFn, dict[str, Any]]:
    """Load a HF model/adapter and return a batched greedy generate fn."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from sqlpilot.config import QuantizationConfig
    from sqlpilot.training.common import build_bnb_config, load_tokenizer

    tokenizer = load_tokenizer(base_model)
    tokenizer.padding_side = "left"
    if load_in_4bit and torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=build_bnb_config(QuantizationConfig()),
            attn_implementation="sdpa",
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.float16, attn_implementation="sdpa", device_map="auto"
        )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    device = next(model.parameters()).device
    gen_stats = {"tokens": 0}

    def generate_batch(prompts: list[str]) -> list[str]:
        encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = encoded["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        completions: list[str] = []
        for seq in out:
            gen_stats["tokens"] += int(seq.shape[0] - prompt_len)
            completions.append(tokenizer.decode(seq[prompt_len:], skip_special_tokens=True))
        return completions

    # gen_stats is a live dict: the caller reads generated_tokens after runs.
    return generate_batch, gen_stats


def load_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def evaluate_cli(args: argparse.Namespace) -> dict[str, Any]:
    records = load_records(args.data)
    if args.limit:
        records = records[: args.limit]
    db_index = index_databases(args.db_root)

    def resolve(record: dict[str, Any]) -> Path | None:
        return resolve_db_path(record, db_index)

    generate_batch, gen_stats = build_generator(
        base_model=args.base_model,
        adapter=args.adapter,
        load_in_4bit=not args.fp16,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    predictions, gen_wall_s = run_evaluation(
        records, generate_batch, resolve, batch_size=args.batch_size, timeout_s=args.timeout_s
    )

    import torch

    from sqlpilot.training.common import peak_vram_gb

    peak = peak_vram_gb() if torch.cuda.is_available() else None
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for pred in predictions:
            fh.write(json.dumps(pred, ensure_ascii=False) + "\n")

    summary = summarize(
        predictions,
        extra={
            "base_model": args.base_model,
            "adapter": args.adapter,
            "load_in_4bit": not args.fp16,
            "peak_vram_gb": round(peak, 3) if peak is not None else None,
            "generated_tokens": gen_stats["tokens"],
            "tokens_per_sec": (
                round(gen_stats["tokens"] / gen_wall_s, 2) if gen_wall_s > 0 else None
            ),
            "generation_wall_s": round(gen_wall_s, 2),
            "latency_note": (
                "per-query latency is batch wall time divided by batch size (amortized)"
            ),
        },
    )
    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/processed/eval.jsonl")
    parser.add_argument("--db-root", default=None, help="Spider databases/ dir")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Load fp16 instead of 4-bit (merged exports)",
    )
    parser.add_argument("--output", required=True, help="Predictions JSONL output path")
    parser.add_argument("--summary", default=None, help="Summary JSON output path")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--timeout-s", type=float, default=2.0)
    args = parser.parse_args(argv)
    evaluate_cli(args)


if __name__ == "__main__":
    main()
