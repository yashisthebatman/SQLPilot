"""Config loading tests: YAML parsing + env-var model override."""

from __future__ import annotations

from pathlib import Path

import pytest

from sqlpilot.config import GRPOConfig, SFTConfig, expand_env

ROOT = Path(__file__).resolve().parents[1]


def test_sft_yaml_loads():
    cfg = SFTConfig.from_yaml(ROOT / "configs" / "sft_t4.yaml")
    assert cfg.model.base_model == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert cfg.lora.r == 16 and cfg.lora.lora_alpha == 32
    assert cfg.training["fp16"] is True and cfg.training["bf16"] is False
    assert cfg.training["optim"] == "paged_adamw_8bit"
    assert "output_dir" not in cfg.trainer_kwargs()  # handled by train_sft


def test_grpo_yaml_loads():
    cfg = GRPOConfig.from_yaml(ROOT / "configs" / "grpo_t4.yaml")
    assert cfg.training["num_generations"] == 4
    assert cfg.training["beta"] == 0.04
    assert cfg.verifier_timeout_s == 2.0


def test_env_override_base_model(monkeypatch):
    monkeypatch.setenv("SQLPILOT_BASE_MODEL", "microsoft/Phi-4-mini-instruct")
    cfg = SFTConfig.from_yaml(ROOT / "configs" / "sft_t4.yaml")
    assert cfg.model.base_model == "microsoft/Phi-4-mini-instruct"


def test_expand_env_default_and_nested():
    assert expand_env("${MISSING_VAR:-fallback}") == "fallback"
    assert expand_env({"a": ["${MISSING_VAR:-x}"]}) == {"a": ["x"]}
    assert expand_env(3) == 3


def test_invalid_lora_rank_rejected():
    from sqlpilot.config import LoRAConfig

    with pytest.raises(ValueError):
        LoRAConfig.from_dict({"r": 0})
