"""Typed configuration loading for SQLPilot training runs.

Configs live in ``configs/*.yaml`` so a Kaggle run is reproducible from a
single file. Values may contain ``${ENV_VAR:-default}`` placeholders, which
are expanded at load time -- this is how the base model is swapped with
``SQLPILOT_BASE_MODEL`` without editing YAML on Kaggle.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib

_ENV_PATTERN = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: Any) -> Any:
    """Recursively expand ``${VAR:-default}`` placeholders in strings."""
    if isinstance(value, str):

        def _sub(match: re.Match[str]) -> str:
            env_value = os.environ.get(match.group(1))
            if env_value:
                return env_value
            return match.group(2) or ""

        return _ENV_PATTERN.sub(_sub, value)
    if isinstance(value, dict):
        return {key: expand_env(val) for key, val in value.items()}
    if isinstance(value, list):
        return [expand_env(item) for item in value]
    return value


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file and expand env-var placeholders."""
    import yaml  # local import: config loading is the only yaml consumer

    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config {path} must be a YAML mapping at the top level")
    return expand_env(raw)


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    section = raw.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"Config section [{name}] must be a mapping")
    return section


@dataclass
class ModelConfig:
    base_model: str = "Qwen/Qwen2.5-Coder-3B-Instruct"
    attn_implementation: str = "sdpa"
    use_cache: bool = True
    sft_adapter_path: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass
class QuantizationConfig:
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "float16"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "QuantizationConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str = "all-linear"
    bias: str = "none"
    task_type: str = "CAUSAL_LM"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "LoRAConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        cfg = cls(**{k: v for k, v in raw.items() if k in known})
        if cfg.r <= 0:
            raise ValueError(f"lora.r must be positive, got {cfg.r}")
        return cfg


@dataclass
class SFTConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    training: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SFTConfig":
        raw = load_yaml(path)
        return cls(
            model=ModelConfig.from_dict(_section(raw, "model")),
            quantization=QuantizationConfig.from_dict(_section(raw, "quantization")),
            lora=LoRAConfig.from_dict(_section(raw, "lora")),
            training=_section(raw, "training"),
        )

    def trainer_kwargs(self) -> dict[str, Any]:
        """Training dict minus keys that train_sft.py handles itself."""
        kwargs = dict(self.training)
        kwargs.pop("output_dir", None)
        kwargs.pop("max_seq_length", None)
        kwargs.pop("completion_only_loss", None)
        kwargs.pop("packing", None)
        return kwargs


@dataclass
class GRPOConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    training: dict[str, Any] = field(default_factory=dict)
    verifier: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GRPOConfig":
        raw = load_yaml(path)
        return cls(
            model=ModelConfig.from_dict(_section(raw, "model")),
            quantization=QuantizationConfig.from_dict(_section(raw, "quantization")),
            lora=LoRAConfig.from_dict(_section(raw, "lora")),
            training=_section(raw, "training"),
            verifier=_section(raw, "verifier"),
        )

    @property
    def verifier_timeout_s(self) -> float:
        return float(self.verifier.get("timeout_s", 2.0))

    @property
    def verifier_max_rows(self) -> int:
        return int(self.verifier.get("max_rows", 1000))

    def trainer_kwargs(self) -> dict[str, Any]:
        """Training dict minus keys that train_grpo.py handles itself."""
        kwargs = dict(self.training)
        for key in ("output_dir", "rollout_log_path", "reward_log_path"):
            kwargs.pop(key, None)
        return kwargs


def project_version() -> str:
    """Read the version from pyproject.toml (stdlib tomllib, py>=3.11)."""
    try:
        with open(Path(__file__).resolve().parents[2] / "pyproject.toml", "rb") as fh:
            return str(tomllib.load(fh)["project"]["version"])
    except Exception:
        return "0.1.0"
