"""Shared helpers for SFT, GRPO, merging and evaluation.

Two portability problems this module absorbs:
  * TRL/transformers rename config fields between releases
    (``max_seq_length`` -> ``max_length``, ``tokenizer`` ->
    ``processing_class``). ``filter_kwargs`` keeps only parameters the
    installed version accepts, so the YAML configs survive upgrades.
  * Kaggle T4s are Turing (sm75): no bf16 tensor cores, no
    FlashAttention-2. ``resolve_precision`` forces fp16 there instead of
    silently falling back to slow emulation.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

# YAML key -> candidate parameter names in installed library versions.
_KWARG_ALIASES: dict[str, tuple[str, ...]] = {
    "max_seq_length": ("max_seq_length", "max_length"),
}


def filter_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only kwargs accepted by ``cls.__init__`` (honoring aliases)."""
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    filtered: dict[str, Any] = {}
    for key, value in kwargs.items():
        candidates = _KWARG_ALIASES.get(key, (key,))
        for candidate in candidates:
            if candidate in params:
                filtered[candidate] = value
                break
    return filtered


def resolve_precision(want_fp16: bool = True, want_bf16: bool = False) -> tuple[bool, bool]:
    """Return (fp16, bf16) safe for the attached GPU. T4 (sm75): fp16 only."""
    import torch

    if not torch.cuda.is_available():
        return False, False
    capability = torch.cuda.get_device_capability()
    if capability < (8, 0):
        if want_bf16:
            print(
                f"[sqlpilot] GPU capability {capability} predates bf16 tensor cores; "
                "forcing fp16 (bf16 requested in config is ignored)."
            )
        return True, False
    return want_fp16, want_bf16


def torch_dtype(name: str) -> Any:
    import torch

    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        name.lower()
    ]


def build_bnb_config(quant_cfg: Any) -> Any:
    """bitsandbytes 4-bit NF4 config with double quantization."""
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=quant_cfg.load_in_4bit,
        bnb_4bit_quant_type=quant_cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=quant_cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=torch_dtype(quant_cfg.bnb_4bit_compute_dtype),
    )


def build_lora_config(lora_cfg: Any) -> Any:
    from peft import LoraConfig

    target = lora_cfg.target_modules
    if isinstance(target, str) and target == "all-linear":
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        ]
    else:
        target_modules = target
    return LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        target_modules=target_modules,
        bias=lora_cfg.bias,
        task_type=lora_cfg.task_type,
    )


def load_tokenizer(base_model: str) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model_4bit(model_cfg: Any, quant_cfg: Any, use_cache: bool) -> Any:
    """Load a causal LM in 4-bit NF4 with sdpa attention (T4-safe)."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        model_cfg.base_model,
        quantization_config=build_bnb_config(quant_cfg),
        attn_implementation=model_cfg.attn_implementation,
        use_cache=use_cache,
    )


def peak_vram_gb() -> float | None:
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / 1e9


def index_databases(db_root: str | Path | None) -> dict[str, Path]:
    """Map db_id -> sqlite path under a Spider ``databases/`` directory."""
    if not db_root:
        return {}
    root = Path(db_root)
    if not root.exists():
        return {}
    index: dict[str, Path] = {}
    for candidate in sorted(root.glob("*/*.sqlite")):
        index[candidate.parent.name] = candidate
    return index


def resolve_db_path(row: dict[str, Any], db_index: dict[str, Path] | None = None) -> Path | None:
    """Resolve a prepared row's database path, falling back to the index."""
    raw = row.get("db_path")
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.exists():
            return candidate
    if db_index:
        return db_index.get(str(row.get("db_id", "")))
    return None
