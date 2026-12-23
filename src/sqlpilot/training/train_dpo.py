"""Stage 3 (optional): DPO on execution-verified preference pairs.

Policy and reference both start from the merged SFT/RFT checkpoint; a fresh
LoRA adapter is trained so chosen (execution-correct) completions gain
probability relative to rejected hard negatives. Pairs are produced by
``generate_rft.py`` — every chosen/rejected label comes from actually
executing the SQL, never from a judge model.

Usage:
    python -m sqlpilot.training.train_dpo \
        --config configs/dpo_t4.yaml --data eval_outputs/dpo_pairs_round1.jsonl \
        --init-adapter outputs/sft-1p5b-t4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sqlpilot.config import GRPOConfig  # reuse the sectioned config shape
from sqlpilot.training.generate_rft import load_records


def train_dpo(
    config_path: str | Path,
    data_path: str | Path,
    init_adapter: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run DPO and return a run summary."""
    import inspect
    import os

    # Trainer would pick nn.DataParallel on multi-GPU Kaggle; DPO needs
    # single-process (or a real torchrun launch). Pin before CUDA init.
    if "LOCAL_RANK" not in os.environ and "RANK" not in os.environ:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    from peft import PeftModel, prepare_model_for_kbit_training
    from trl import DPOConfig as TRLDPOConfig
    from trl import DPOTrainer

    from sqlpilot.training.common import (
        build_lora_config,
        filter_kwargs,
        load_model_4bit,
        load_tokenizer,
        peak_vram_gb,
        resolve_precision,
    )

    # dpo_t4.yaml mirrors the GRPO layout (model/quantization/lora/training),
    # so the same loader works; `sft_adapter_path` names the init adapter.
    cfg = GRPOConfig.from_yaml(config_path)
    adapter = init_adapter or cfg.model.sft_adapter_path or None
    out_dir = Path(output_dir or cfg.training.get("output_dir", "outputs/dpo-t4"))

    pairs = [r for r in load_records(data_path) if r.get("chosen") and r.get("rejected")]
    if not pairs:
        raise ValueError(f"No complete chosen/rejected pairs in {data_path}")
    print(f"[sqlpilot] DPO pairs={len(pairs)} base={cfg.model.base_model} init_adapter={adapter}")

    from datasets import Dataset

    dataset = Dataset.from_list(
        [{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in pairs]
    )

    model = load_model_4bit(cfg.model, cfg.quantization, use_cache=False)
    if adapter:
        print(f"[sqlpilot] merging init adapter {adapter} (policy + reference start here)")
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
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
    dpo_kwargs = filter_kwargs(
        TRLDPOConfig, {**trainer_kwargs, "output_dir": str(out_dir)}
    )
    dpo_config = TRLDPOConfig(**dpo_kwargs)

    trainer_params = inspect.signature(DPOTrainer.__init__).parameters
    tokenizer_kwarg = (
        "processing_class"
        if "processing_class" in trainer_params
        else "tokenizer" if "tokenizer" in trainer_params else None
    )
    extra: dict[str, Any] = {tokenizer_kwarg: tokenizer} if tokenizer_kwarg else {}
    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=dataset,
        peft_config=build_lora_config(cfg.lora),
        **extra,
    )
    trainer.train()
    trainer.save_model(str(out_dir))

    import os

    if os.environ.get("RANK", "0") == "0":
        tokenizer.save_pretrained(str(out_dir))
    summary = {
        "stage": "dpo",
        "base_model": cfg.model.base_model,
        "init_adapter": adapter,
        "pairs": len(pairs),
        "output_dir": str(out_dir),
        "peak_vram_gb": peak_vram_gb(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "dpo_run_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[sqlpilot] DPO done: {summary}")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dpo_t4.yaml")
    parser.add_argument("--data", required=True, help="DPO pairs JSONL from generate_rft.py")
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    train_dpo(
        config_path=args.config,
        data_path=args.data,
        init_adapter=args.init_adapter,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
