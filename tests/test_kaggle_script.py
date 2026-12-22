"""Tests for the standalone Kaggle training launcher (no GPU/torch needed)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "kaggle" / "train_sft_1p5b.py"

spec = importlib.util.spec_from_file_location("kaggle_train", SCRIPT)
launcher = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(launcher)


def test_build_train_command_single_gpu():
    cmd = launcher.build_train_command(
        repo=ROOT,
        config_path=ROOT / "configs" / "sft_t4_1p5b.yaml",
        data_path=Path("/data/train.jsonl"),
        output_dir=Path("/out/sft"),
        base_model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
    )
    assert cmd[:2] == [launcher.sys.executable, "-m"]
    assert "sqlpilot.training.train_sft" in cmd
    assert "--base-model" in cmd
    assert "--grad-accum-steps" not in cmd


def test_build_train_command_ddp():
    cmd = launcher.build_train_command(
        repo=ROOT,
        config_path=ROOT / "configs" / "sft_t4_1p5b.yaml",
        data_path=Path("/data/train.jsonl"),
        output_dir=Path("/out/sft"),
        base_model="m",
        max_rows=16,
        grad_accum=2,
        ddp_nproc=2,
    )
    assert "torch.distributed.run" in cmd
    assert "--nproc_per_node=2" in cmd
    idx = cmd.index("--grad-accum-steps")
    assert cmd[idx + 1] == "2"
    idx = cmd.index("--max-rows")
    assert cmd[idx + 1] == "16"


def test_latest_checkpoint(tmp_path):
    (tmp_path / "checkpoint-150").mkdir()
    (tmp_path / "checkpoint-300").mkdir()
    (tmp_path / "not-a-checkpoint").mkdir()
    latest = launcher.latest_checkpoint(tmp_path)
    assert latest is not None and latest.name == "checkpoint-300"
    assert launcher.latest_checkpoint(tmp_path / "empty") is None


def test_extract_spider_zip(tmp_path):
    import zipfile

    zip_path = tmp_path / "spider.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("spider/train.json", "[]")
        zf.writestr("spider/databases/db1/db1.sqlite", b"fake")
        zf.writestr("unrelated.txt", "x")
    found = launcher.extract_spider_zip(zip_path, tmp_path / "out")
    assert found is not None
    assert (found / "train.json").exists()
    assert (found / "databases" / "db1" / "db1.sqlite").exists()


def test_extract_spider_zip_rejects_non_spider(tmp_path):
    import zipfile

    zip_path = tmp_path / "other.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("hello.txt", "hi")
    assert launcher.extract_spider_zip(zip_path, tmp_path / "out") is None


def test_1p5b_config_loads():
    from sqlpilot.config import SFTConfig

    cfg = SFTConfig.from_yaml(ROOT / "configs" / "sft_t4_1p5b.yaml")
    assert cfg.model.base_model == "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    assert cfg.training["per_device_train_batch_size"] == 4
    assert cfg.training["gradient_accumulation_steps"] == 4
    assert cfg.training["num_train_epochs"] == 2.0
    assert cfg.training["fp16"] is True and cfg.training["bf16"] is False
