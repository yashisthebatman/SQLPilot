"""Stage 2: execution-guided GRPO on top of the Stage-1 SFT policy.

The policy starts from the merged SFT model (base + SFT adapter merged in
memory) with a *fresh* LoRA adapter. Rewards come from
``sqlpilot.verifier.rewards``: format points, AST/safety points, schema
grounding points, and the dominant +1.0 for exact execution match against
gold SQL in the sandboxed SQLite verifier. Every reward call also appends
sample rollouts and per-batch reward statistics to JSONL logs so reward
hacking or variance collapse is visible during the run, not after it.

Usage (Kaggle GPU session 2, SFT adapter mounted from a Kaggle Dataset):
    python -m sqlpilot.training.train_grpo \
        --config configs/grpo_t4.yaml --data data/processed/train.jsonl \
        --sft-adapter /kaggle/input/sqlpilot-sft/outputs/sft-t4 \
        --db-root data/raw/spider/databases
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any

from sqlpilot.config import GRPOConfig
from sqlpilot.data.prompt_templates import build_prompt_text
from sqlpilot.training.common import index_databases, resolve_db_path
from sqlpilot.training.train_sft import load_records
from sqlpilot.verifier.rewards import append_rollout_log, reward_breakdown


def build_grpo_records(
    records: list[dict[str, Any]],
    db_root: str | Path | None = None,
    max_prompts: int | None = None,
    seed: int = 13,
) -> list[dict[str, Any]]:
    """Prompt rows for GRPO with resolvable gold SQL + db path attached.

    Rows whose database cannot be located are dropped (counted by the
    caller via the returned length); GRPO must never train on eval-db rows
    because ``data/processed/train.jsonl`` already excludes them by split.
    """
    db_index = index_databases(db_root)
    prepared: list[dict[str, Any]] = []
    for record in records:
        db_path = resolve_db_path(record, db_index)
        if db_path is None:
            continue
        prepared.append(
            {
                "prompt": build_prompt_text(record["question"], record["ddl"]),
                "gold_sql": record["gold_sql"],
                "db_path": str(Path(db_path).resolve()),
                "db_id": record["db_id"],
                "difficulty": record.get("difficulty", ""),
            }
        )
    if max_prompts is not None and len(prepared) > max_prompts:
        rng = random.Random(seed)
        rng.shuffle(prepared)
        prepared = prepared[:max_prompts]
    return prepared


def make_reward_function(
    timeout_s: float = 2.0,
    max_rows: int = 1000,
    rollout_log_path: str | Path | None = None,
    telemetry_log_path: str | Path | None = None,
    samples_per_call: int = 2,
) -> Any:
    """Build a TRL reward fn that also logs rollouts + reward variance."""
    state = {"calls": 0}

    def reward_fn(prompts: Any = None, completions: Any = None, **kwargs: Any) -> list[float]:
        if completions is None:
            return []
        gold_sql = kwargs.get("gold_sql") or kwargs.get("gold_sqls") or kwargs.get("query")
        db_path = kwargs.get("db_path") or kwargs.get("db_paths")
        state["calls"] += 1

        def _pick(value: Any, idx: int) -> Any:
            if isinstance(value, (list, tuple)):
                return value[idx] if idx < len(value) else None
            return value

        rewards: list[float] = []
        samples: list[dict[str, Any]] = []
        n_matches = 0
        for idx, completion in enumerate(completions):
            breakdown = reward_breakdown(
                completion,
                gold_sql=_pick(gold_sql, idx),
                db_path=_pick(db_path, idx),
                timeout_s=timeout_s,
                max_rows=max_rows,
            )
            rewards.append(breakdown.total)
            n_matches += int(breakdown.execution_match)
            if idx < samples_per_call:
                samples.append(
                    {
                        "call": state["calls"],
                        "gold_sql": _pick(gold_sql, idx),
                        "db_id": _pick(kwargs.get("db_id"), idx),
                        "reward": breakdown.total,
                        "components": breakdown.components,
                        "execution_match": breakdown.execution_match,
                        "timed_out": breakdown.timed_out,
                        "blocked": breakdown.blocked,
                        "hallucinated_tables": list(breakdown.hallucinated_tables),
                        "hallucinated_columns": list(breakdown.hallucinated_columns),
                        "completion": (
                            completion if isinstance(completion, str) else str(completion)
                        ),
                    }
                )
        if rollout_log_path and samples:
            append_rollout_log(rollout_log_path, samples)
        if telemetry_log_path and len(rewards) > 1:
            telemetry = {
                "call": state["calls"],
                "n": len(rewards),
                "mean_reward": round(statistics.fmean(rewards), 4),
                "std_reward": round(statistics.pstdev(rewards), 4),
                "frac_execution_match": round(n_matches / max(len(rewards), 1), 4),
            }
            append_rollout_log(telemetry_log_path, [telemetry])
        return rewards

    return reward_fn


def _load_merged_policy(cfg: GRPOConfig, sft_adapter: str | None) -> Any:
    """Load base (4-bit), merge the SFT adapter if given, return the model."""
    from peft import PeftModel

    from sqlpilot.training.common import load_model_4bit

    model = load_model_4bit(cfg.model, cfg.quantization, use_cache=True)
    adapter = sft_adapter or cfg.model.sft_adapter_path or None
    if adapter:
        print(f"[sqlpilot] merging SFT adapter {adapter} into base policy")
        policy = PeftModel.from_pretrained(model, adapter)
        model = policy.merge_and_unload()
    return model


def _ensure_single_gpu_visible() -> None:
    """Pin GRPO to one GPU unless launched via torchrun/accelerate.

    TRL's GRPOTrainer rejects nn.DataParallel, which HF Trainer selects
    automatically when >1 GPU is visible to a single process (the Kaggle
    T4x2 default). Setting CUDA_VISIBLE_DEVICES=0 before CUDA initializes
    keeps the trainer on the supported single-process path. Under a real
    torchrun launch (LOCAL_RANK/RANK present) each rank already gets its
    own device, so we leave the environment untouched.
    """
    import os

    if "LOCAL_RANK" in os.environ or "RANK" in os.environ:
        return
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def train_grpo(
    config_path: str | Path,
    data_path: str | Path,
    sft_adapter: str | None = None,
    output_dir: str | Path | None = None,
    db_root: str | Path | None = None,
    max_prompts: int | None = None,
    resume_from: str | None = None,
    base_model_override: str | None = None,
) -> dict[str, Any]:
    """Run Stage-2 GRPO and return a run summary."""
    _ensure_single_gpu_visible()
    import inspect

    from trl import GRPOConfig as TRLGRPOConfig
    from trl import GRPOTrainer

    from sqlpilot.training.common import (
        build_lora_config,
        filter_kwargs,
        load_tokenizer,
        peak_vram_gb,
        resolve_precision,
    )

    cfg = GRPOConfig.from_yaml(config_path)
    if base_model_override:
        cfg.model.base_model = base_model_override
    out_dir = Path(output_dir or cfg.training.get("output_dir", "outputs/grpo-t4"))
    rollout_log = cfg.training.get("rollout_log_path", "eval_outputs/grpo_rollouts_sample.jsonl")
    telemetry_log = cfg.training.get(
        "reward_log_path", "eval_outputs/grpo_reward_telemetry.jsonl"
    )

    records = load_records(data_path)
    rows = build_grpo_records(
        records,
        db_root=db_root,
        max_prompts=max_prompts,
        seed=cfg.training.get("seed", 13),
    )
    if not rows:
        raise ValueError(
            "No GRPO rows with resolvable databases. Pass --db-root pointing at "
            "the Spider databases/ directory (or fix db_path in the JSONL)."
        )
    print(f"[sqlpilot] GRPO prompts={len(rows)} (from {len(records)} train rows)")

    from datasets import Dataset

    dataset = Dataset.from_list(rows)
    model = _load_merged_policy(cfg, sft_adapter)
    tokenizer = load_tokenizer(cfg.model.base_model)
    if model.generation_config is not None and tokenizer.pad_token_id is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    trainer_kwargs = cfg.trainer_kwargs()
    fp16, bf16 = resolve_precision(
        want_fp16=bool(trainer_kwargs.get("fp16", True)),
        want_bf16=bool(trainer_kwargs.get("bf16", False)),
    )
    trainer_kwargs["fp16"] = fp16
    trainer_kwargs["bf16"] = bf16
    trainer_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    # Hugging Face generate() fallback is the reliable path on T4.
    trainer_kwargs.setdefault("use_vllm", False)
    # Guard against invalid loss_type values for the installed TRL version
    # (e.g. "std" raises ValueError inside compute_loss on current TRL).
    _loss = trainer_kwargs.get("loss_type")
    if _loss is not None and _loss not in {"grpo", "bnpo", "dr_grpo"}:
        print(f"[sqlpilot] dropping unsupported GRPO loss_type={_loss!r}; using TRL default")
        trainer_kwargs.pop("loss_type", None)

    grpo_kwargs = filter_kwargs(
        TRLGRPOConfig, {**trainer_kwargs, "output_dir": str(out_dir)}
    )
    grpo_config = TRLGRPOConfig(**grpo_kwargs)

    reward_fn = make_reward_function(
        timeout_s=cfg.verifier_timeout_s,
        max_rows=cfg.verifier_max_rows,
        rollout_log_path=rollout_log,
        telemetry_log_path=telemetry_log,
    )

    trainer_params = inspect.signature(GRPOTrainer.__init__).parameters
    tokenizer_kwarg = (
        "processing_class"
        if "processing_class" in trainer_params
        else "tokenizer" if "tokenizer" in trainer_params else None
    )
    extra: dict[str, Any] = {tokenizer_kwarg: tokenizer} if tokenizer_kwarg else {}
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],
        args=grpo_config,
        train_dataset=dataset,
        peft_config=build_lora_config(cfg.lora),
        **extra,
    )
    trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(str(out_dir))
    import os

    if os.environ.get("RANK", "0") == "0":  # main process only (DDP-safe)
        tokenizer.save_pretrained(str(out_dir))

    summary = {
        "stage": "grpo",
        "base_model": cfg.model.base_model,
        "sft_adapter": sft_adapter or cfg.model.sft_adapter_path or None,
        "prompts": len(rows),
        "output_dir": str(out_dir),
        "peak_vram_gb": peak_vram_gb(),
        "rollout_log": str(rollout_log),
        "telemetry_log": str(telemetry_log),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "grpo_run_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[sqlpilot] GRPO done: {summary}")
    return summary


def main(argv: list[str] | None = None) -> None:
    _ensure_single_gpu_visible()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/grpo_t4.yaml")
    parser.add_argument("--data", default="data/processed/train.jsonl")
    parser.add_argument("--sft-adapter", default=None, help="Stage-1 adapter dir to merge")
    parser.add_argument(
        "--base-model", default=None,
        help="Override config base model (must match the adapter's base!)",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--db-root", default=None, help="Spider databases/ dir for db resolution")
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--resume-from", default=None)
    args = parser.parse_args(argv)
    train_grpo(
        config_path=args.config,
        data_path=args.data,
        sft_adapter=args.sft_adapter,
        output_dir=args.output_dir,
        db_root=args.db_root,
        max_prompts=args.max_prompts,
        resume_from=args.resume_from,
        base_model_override=args.base_model,
    )


if __name__ == "__main__":
    main()
