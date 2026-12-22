"""Stage 1: cold-start QLoRA supervised fine-tuning.

Trains on ``data/processed/train.jsonl`` (built by ``prepare_dataset``)
with the prompt masked out (completion-only loss): the model learns to
produce ``<reasoning>...</reasoning><sql>...</sql>`` given the system
prompt, schema DDL and question.

Usage (Kaggle GPU session):
    python -m sqlpilot.training.train_sft \
        --config configs/sft_t4.yaml --data data/processed/train.jsonl \
        --output-dir outputs/sft-t4
Resume after a disconnect:
    ... --resume-from outputs/sft-t4/checkpoint-200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sqlpilot.config import SFTConfig
from sqlpilot.data.prompt_templates import build_prompt_text, format_target


def load_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def build_sft_dataset(
    records: list[dict[str, Any]],
    include_reasoning: bool = True,
    max_rows: int | None = None,
) -> Any:
    """prompt/completion dataset for TRL SFTTrainer (lazy datasets import)."""
    from datasets import Dataset

    rows = records[:max_rows] if max_rows else records
    prompts: list[str] = []
    completions: list[str] = []
    for record in rows:
        prompts.append(build_prompt_text(record["question"], record["ddl"]))
        completions.append(
            format_target(
                record["gold_sql"],
                include_reasoning=include_reasoning,
                reasoning=record.get("reasoning"),
            )
        )
    return Dataset.from_dict({"prompt": prompts, "completion": completions})


def _is_main_process() -> bool:
    """True on the process that should write files (DDP-safe under torchrun)."""
    import os

    return os.environ.get("RANK", "0") == "0"


def train_sft(
    config_path: str | Path,
    data_path: str | Path,
    output_dir: str | Path | None = None,
    resume_from: str | None = None,
    base_model_override: str | None = None,
    include_reasoning: bool = True,
    max_rows: int | None = None,
    per_device_batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
    init_adapter: str | None = None,
) -> dict[str, Any]:
    """Run Stage-1 QLoRA SFT and return a small run summary."""
    from peft import prepare_model_for_kbit_training
    from trl import SFTConfig as TRLSFTConfig
    from trl import SFTTrainer

    from sqlpilot.training.common import (
        build_lora_config,
        filter_kwargs,
        load_model_4bit,
        load_tokenizer,
        peak_vram_gb,
        resolve_precision,
    )

    cfg = SFTConfig.from_yaml(config_path)
    if base_model_override:
        cfg.model.base_model = base_model_override
    if per_device_batch_size is not None:
        cfg.training["per_device_train_batch_size"] = per_device_batch_size
    if gradient_accumulation_steps is not None:
        cfg.training["gradient_accumulation_steps"] = gradient_accumulation_steps
    out_dir = Path(output_dir or cfg.training.get("output_dir", "outputs/sft-t4"))

    records = load_records(data_path)
    dataset = build_sft_dataset(records, include_reasoning=include_reasoning, max_rows=max_rows)
    print(f"[sqlpilot] SFT rows={len(dataset)} base={cfg.model.base_model}")

    model = load_model_4bit(cfg.model, cfg.quantization, use_cache=False)
    if init_adapter:
        # Continued training (e.g. RFT round): merge the previous adapter
        # into the base, then attach a fresh LoRA on top via peft_config.
        from peft import PeftModel

        print(f"[sqlpilot] merging init adapter {init_adapter} before fresh LoRA")
        model = PeftModel.from_pretrained(model, init_adapter).merge_and_unload()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    tokenizer = load_tokenizer(cfg.model.base_model)

    trainer_kwargs = cfg.trainer_kwargs()
    fp16, bf16 = resolve_precision(
        want_fp16=bool(trainer_kwargs.get("fp16", True)),
        want_bf16=bool(trainer_kwargs.get("bf16", False)),
    )
    trainer_kwargs["fp16"] = fp16
    trainer_kwargs["bf16"] = bf16
    trainer_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    sft_kwargs = filter_kwargs(
        TRLSFTConfig,
        {
            **trainer_kwargs,
            "output_dir": str(out_dir),
            "max_seq_length": int(cfg.training.get("max_seq_length", 1280)),
            "packing": bool(cfg.training.get("packing", False)),
            "completion_only_loss": bool(cfg.training.get("completion_only_loss", True)),
        },
    )
    sft_config = TRLSFTConfig(**sft_kwargs)
    import inspect

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    tokenizer_kwarg = (
        "processing_class"
        if "processing_class" in trainer_params
        else "tokenizer" if "tokenizer" in trainer_params else None
    )
    extra: dict[str, Any] = {tokenizer_kwarg: tokenizer} if tokenizer_kwarg else {}
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        peft_config=build_lora_config(cfg.lora),
        **extra,
    )
    trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(str(out_dir))
    if _is_main_process():  # avoid multi-rank concurrent writes corrupting files
        tokenizer.save_pretrained(str(out_dir))

    summary = {
        "stage": "sft",
        "base_model": cfg.model.base_model,
        "rows": len(dataset),
        "output_dir": str(out_dir),
        "peak_vram_gb": peak_vram_gb(),
        "include_reasoning": include_reasoning,
        "init_adapter": init_adapter,
    }
    if _is_main_process():
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "sft_run_summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    print(f"[sqlpilot] SFT done: {summary}")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/sft_t4.yaml")
    parser.add_argument("--data", default="data/processed/train.jsonl")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume-from", default=None, help="Checkpoint dir to resume from")
    parser.add_argument("--base-model", default=None, help="Override config base model")
    parser.add_argument(
        "--init-adapter", default=None,
        help="Merge this adapter into the base first, then train a fresh LoRA (RFT rounds)",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Debug: train on first N rows")
    parser.add_argument(
        "--per-device-batch-size", type=int, default=None, help="Override config batch size"
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
        help="Override config gradient accumulation (e.g. halved under 2-GPU DDP)",
    )
    parser.add_argument(
        "--no-reasoning", action="store_true", help="Train direct <sql> output (no <reasoning>)"
    )
    args = parser.parse_args(argv)
    train_sft(
        config_path=args.config,
        data_path=args.data,
        output_dir=args.output_dir,
        resume_from=args.resume_from,
        base_model_override=args.base_model,
        include_reasoning=not args.no_reasoning,
        max_rows=args.max_rows,
        per_device_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        init_adapter=args.init_adapter,
    )


if __name__ == "__main__":
    main()
