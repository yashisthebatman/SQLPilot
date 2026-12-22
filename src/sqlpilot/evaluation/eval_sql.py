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
    sc_preds = [p for p in predictions if "sc_oracle_correct" in p]
    if sc_preds:
        summary["oracle_at_k_pct"] = _rate(sc_preds, "sc_oracle_correct")
        agreements = [p.get("sc_agreement") for p in sc_preds if p.get("sc_agreement") is not None]
        summary["mean_agreement"] = (
            round(sum(agreements) / len(agreements), 4) if agreements else None
        )
        summary["self_consistency_k"] = sc_preds[0].get("sc_n_candidates")
    if extra:
        summary.update(extra)
    return summary


def _result_signature(
    db_path: str | Path, sql: str | None, timeout_s: float, unique: int
) -> tuple:
    """Hashable execution-result signature for candidate clustering.

    Successful executions cluster by normalized result rows. Failures get a
    unique signature per candidate so erroring SQL can never form a
    "majority" (unless every candidate errors, handled by reward tie-break).
    """
    from sqlpilot.verifier.comparator import normalize_rows
    from sqlpilot.verifier.sandbox import execute_readonly

    if not sql:
        return ("__nosql__", unique)
    result = execute_readonly(db_path, sql, timeout_s=timeout_s, max_rows=1000)
    if not result.success or result.rows is None:
        return ("__error__", unique)
    return ("rows", normalize_rows(result.rows))


def select_self_consistent(scored: list[dict[str, Any]]) -> tuple[dict[str, Any], float]:
    """Pick the winning candidate by execution-cluster majority (MBR-style).

    Candidates are grouped by their ``_signature``; the largest group wins,
    ties broken by summed verifier reward, then the best-reward candidate
    inside the group (shortest SQL as final tie-break). This is the
    execution-result voting used by top Spider systems (e.g. DAIL-SQL
    self-consistency): models often agree on the *answer* while differing
    in SQL surface form, so voting over result sets beats voting over text.
    Returns (chosen, agreement_fraction).
    """
    if not scored:
        raise ValueError("select_self_consistent needs at least one candidate")
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for cand in scored:
        groups[cand["_signature"]].append(cand)

    def group_key(items: list[dict[str, Any]]) -> tuple:
        return (
            len(items),
            round(sum(c["reward_total"] for c in items), 6),
        )

    best_group = max(groups.values(), key=group_key)
    chosen = min(
        best_group,
        key=lambda c: (-c["reward_total"], len(c.get("predicted_sql") or c.get("sql") or "")),
    )
    return chosen, len(best_group) / len(scored)


def run_evaluation(
    records: list[dict[str, Any]],
    generate_batch: GenerateBatchFn,
    resolve_db: Callable[[dict[str, Any]], Path | None],
    batch_size: int = 8,
    timeout_s: float = 2.0,
    num_samples: int = 1,
) -> tuple[list[dict[str, Any]], float]:
    """Generate in batches and score. Returns (predictions, gen_wall_seconds).

    With ``num_samples > 1`` the generator is expected to sample (the
    caller wires temperature/top_p); each record's k candidates are scored
    and the execution-cluster winner is recorded, alongside oracle@k
    (whether *any* candidate was correct) as a headroom diagnostic.
    """
    predictions: list[dict[str, Any]] = []
    total_gen_s = 0.0
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        prompts = [build_prompt_text(r["question"], r["ddl"]) for r in batch]
        expanded = (
            [p for p in prompts for _ in range(num_samples)] if num_samples > 1 else prompts
        )
        tick = time.perf_counter()
        completions = generate_batch(expanded)
        elapsed_s = time.perf_counter() - tick
        total_gen_s += elapsed_s
        amortized_ms = 1000.0 * elapsed_s / max(len(batch), 1)
        for idx, record in enumerate(batch):
            db_path = resolve_db(record)
            if db_path is None:
                raise FileNotFoundError(
                    f"Cannot resolve database for eval row {record.get('id')} "
                    f"(db_id={record.get('db_id')}); pass --db-root with the Spider databases dir."
                )
            if num_samples == 1:
                predictions.append(
                    score_prediction(
                        record,
                        completions[idx],
                        db_path,
                        timeout_s=timeout_s,
                        latency_ms=amortized_ms,
                    )
                )
                continue
            scored: list[dict[str, Any]] = []
            for j in range(num_samples):
                completion = completions[idx * num_samples + j]
                cand = score_prediction(
                    record, completion, db_path, timeout_s=timeout_s, latency_ms=amortized_ms
                )
                cand["_signature"] = _result_signature(
                    db_path, cand["predicted_sql"], timeout_s, unique=j
                )
                scored.append(cand)
            chosen, agreement = select_self_consistent(scored)
            oracle = any(c["execution_match"] for c in scored)
            chosen = {k: v for k, v in chosen.items() if not k.startswith("_")}
            chosen.update(
                {
                    "self_consistency_k": num_samples,
                    "sc_agreement": round(agreement, 3),
                    "sc_oracle_correct": oracle,
                    "sc_n_candidates": num_samples,
                }
            )
            predictions.append(chosen)
    return predictions, total_gen_s


def build_generator(
    base_model: str,
    adapter: str | None = None,
    load_in_4bit: bool = True,
    max_new_tokens: int = 256,
    batch_size: int = 8,
    temperature: float = 0.0,
    top_p: float = 0.95,
) -> tuple[GenerateBatchFn, dict[str, Any]]:
    """Load a HF model/adapter and return a batched generate fn.

    ``temperature=0`` is greedy (deterministic checkpoint comparison);
    ``temperature>0`` samples, for self-consistency / RFT rollouts.
    """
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
        gen_kwargs: dict[str, Any] = {"pad_token_id": tokenizer.pad_token_id}
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(**encoded, max_new_tokens=max_new_tokens, **gen_kwargs)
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

    if getattr(args, "num_samples", 1) > 1 and not getattr(args, "temperature", 0.0):
        args.temperature = 0.8
        print("[sqlpilot] --num-samples>1 with temperature 0: using 0.8 for diversity")
    generate_batch, gen_stats = build_generator(
        base_model=args.base_model,
        adapter=args.adapter,
        load_in_4bit=not args.fp16,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size * max(getattr(args, "num_samples", 1), 1),
        temperature=getattr(args, "temperature", 0.0),
        top_p=getattr(args, "top_p", 0.95),
    )
    predictions, gen_wall_s = run_evaluation(
        records,
        generate_batch,
        resolve,
        batch_size=args.batch_size,
        timeout_s=args.timeout_s,
        num_samples=getattr(args, "num_samples", 1),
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
            "decoding": {
                "num_samples": getattr(args, "num_samples", 1),
                "temperature": getattr(args, "temperature", 0.0),
                "top_p": getattr(args, "top_p", 0.95),
                "method": (
                    "execution-cluster self-consistency"
                    if getattr(args, "num_samples", 1) > 1
                    else "greedy"
                ),
            },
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
    parser.add_argument(
        "--num-samples", type=int, default=1,
        help="Self-consistency: samples per query (execution-cluster voting; >1 enables)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="Sampling temperature when --num-samples > 1 (default 0.8 recommended by code path)",
    )
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--timeout-s", type=float, default=2.0)
    args = parser.parse_args(argv)
    evaluate_cli(args)


if __name__ == "__main__":
    main()
