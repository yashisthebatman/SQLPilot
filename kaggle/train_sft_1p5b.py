"""Train SQLPilot Stage-1 SFT on Kaggle's free T4 tier — one script, start to finish.

Model choice: Qwen/Qwen2.5-Coder-1.5B-Instruct (the compute-light default).
Half the weights of the 3B config, ~3-4 GB VRAM in 4-bit QLoRA, and roughly
2x faster per step — a 2-epoch run over Spider train should take ~1-2
GPU-hours (estimate; read the trainer's it/s and extrapolate). That leaves
most of the ~30 GPU-hours/week for eval and the GRPO stage. Swap models with
SQLPILOT_BASE_MODEL (e.g. Qwen/Qwen2.5-Coder-3B-Instruct for the full config
in configs/sft_t4.yaml).

Kaggle setup (5 minutes):
  1. Create a Notebook. Accelerator: GPU T4 x2 (this script uses one GPU).
     Internet: ON (needed for pip + the HF model download; turn it off
     afterwards if you like).
  2. Add Input: a Kaggle Dataset containing the extracted official Spider
     download (train.json, dev.json, databases/<db_id>/<db_id>.sqlite) —
     https://yale-lily.github.io/spider (zip it up and upload as a Dataset).
  3. Copy this file's contents into a notebook cell (or upload the repo and
     run the file), then run it. Smoke-test first:

         !python train_sft_1p5b.py --smoke

     then the real run:

         !python train_sft_1p5b.py

  4. When it finishes, save /kaggle/working/outputs/sft-1p5b-t4 as a private
     Kaggle Dataset (Data tab -> "Add outputs as dataset"). That adapter is
     your Stage-2 (GRPO) starting point and survives the 12h session limit;
     resume an interrupted run with --resume-from <checkpoint-dir>.

The script reuses the tested sqlpilot modules (data prep + QLoRA SFT); it
clones the public repo into /kaggle/working if the package isn't present.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/yashisthebatman/SQLPilot.git"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def kaggle_working() -> Path:
    return Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()


def ensure_package() -> Path:
    """Make the sqlpilot package importable; clone the repo if needed."""
    candidates = [
        Path("/kaggle/working/SQLPilot"),
        Path.cwd(),
        Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd(),
    ]
    for candidate in candidates:
        if (candidate / "src" / "sqlpilot" / "training" / "train_sft.py").exists():
            sys.path.insert(0, str(candidate / "src"))
            os.environ["PYTHONPATH"] = str(candidate / "src")
            return candidate
    target = kaggle_working() / "SQLPilot"
    print(f"[sqlpilot] package not found locally; cloning {REPO_URL} -> {target}")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(target)], check=True)
    sys.path.insert(0, str(target / "src"))
    os.environ["PYTHONPATH"] = str(target / "src")
    return target


def find_spider_dir() -> Path:
    """Locate the extracted Spider directory (Kaggle input or local data/)."""
    roots = [Path("/kaggle/input"), Path("data/raw"), kaggle_working()]
    for root in roots:
        if root.exists():
            for hit in sorted(root.rglob("train.json")):
                if (hit.parent / "databases").exists():
                    print(f"[sqlpilot] Spider found at {hit.parent}")
                    return hit.parent
    raise FileNotFoundError(
        "Could not find Spider (train.json + databases/) under /kaggle/input. "
        "Download https://yale-lily.github.io/spider, unzip, upload the "
        "extracted folder as a Kaggle Dataset, attach it to this notebook, "
        "then rerun. (On a local machine, place it at data/raw/spider/.)"
    )


def install_training_deps() -> None:
    packages = [
        "transformers>=4.44",
        "peft>=0.12",
        "trl>=0.12",
        "datasets>=2.21",
        "accelerate>=0.33",
        "bitsandbytes>=0.43",
        "sqlglot>=25",
        "PyYAML>=6",
    ]
    print("[sqlpilot] installing training dependencies (first run only)...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *packages], check=True
    )


def check_gpu() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA GPU visible. Enable Accelerator -> GPU T4 x2 in the "
            "Kaggle notebook settings and restart the runtime."
        )
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print(f"[sqlpilot] GPU: {name} | compute capability {capability} | torch {torch.__version__}")
    if capability < (8, 0):
        print("[sqlpilot] Pre-Ampere GPU (T4/Turing): fp16 + sdpa per config. Good.")
    else:
        print("[sqlpilot] Modern GPU detected: fp16 config still works; bf16 possible if desired.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--smoke", action="store_true", help="Train on 32 rows to validate the loop"
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help=f"Override base model (default {DEFAULT_BASE_MODEL})",
    )
    parser.add_argument(
        "--resume-from", default=None, help="Checkpoint dir to resume training from"
    )
    parser.add_argument(
        "--force-prepare",
        action="store_true",
        help="Rebuild data splits even if cached",
    )
    parser.add_argument(
        "--eval-after",
        type=int,
        default=0,
        help="If >0, eval the result on N eval rows after training (0 = skip)",
    )
    args = parser.parse_args(argv)

    repo = ensure_package()
    install_training_deps()
    check_gpu()

    from sqlpilot.data.prepare_dataset import prepare
    from sqlpilot.training.train_sft import train_sft

    spider_dir = find_spider_dir()
    work = kaggle_working()
    data_dir = work / "sqlpilot-data"
    train_jsonl = data_dir / "train.jsonl"
    if args.force_prepare or not train_jsonl.exists():
        manifest = prepare(
            spider_dir=spider_dir,
            output_dir=data_dir,
            seed=13,
            val_db_fraction=0.12,
            eval_size=400,
            sample_rows_per_table=1,
        )
        print(f"[sqlpilot] splits: {manifest['splits']}")
        assert manifest["db_overlap_train_vs_heldout"] == 0, "db_id leakage!"
    else:
        print(
            f"[sqlpilot] reusing prepared data at {train_jsonl} "
            "(pass --force-prepare to rebuild)"
        )

    base_model = args.base_model or os.environ.get("SQLPILOT_BASE_MODEL", DEFAULT_BASE_MODEL)
    config_path = repo / "configs" / "sft_t4_1p5b.yaml"
    output_dir = work / "outputs" / ("sft-1p5b-smoke" if args.smoke else "sft-1p5b-t4")

    print(f"[sqlpilot] Stage-1 SFT: base={base_model} config={config_path}")
    print(f"[sqlpilot] output={output_dir} smoke={args.smoke}")
    start = time.time()
    summary = train_sft(
        config_path=config_path,
        data_path=train_jsonl,
        output_dir=output_dir,
        resume_from=args.resume_from,
        base_model_override=base_model,
        include_reasoning=True,
        max_rows=32 if args.smoke else None,
    )
    elapsed = time.time() - start
    print(f"[sqlpilot] training finished in {elapsed / 60:.1f} min: {summary}")

    if args.eval_after > 0 and not args.smoke:
        from sqlpilot.evaluation.eval_sql import build_generator, run_evaluation, summarize
        from sqlpilot.training.common import index_databases, resolve_db_path
        from sqlpilot.training.train_sft import load_records

        eval_records = load_records(data_dir / "eval.jsonl")[: args.eval_after]
        db_index = index_databases(spider_dir / "databases")
        generate_batch, _stats = build_generator(base_model, adapter=str(output_dir))
        predictions, _wall = run_evaluation(
            eval_records,
            generate_batch,
            resolve_db=lambda r: resolve_db_path(r, db_index),
            batch_size=8,
        )
        print("[sqlpilot] eval summary (first N eval rows):")
        print(summarize(predictions))

    print()
    print("=" * 72)
    print(f"Adapter saved to: {output_dir}")
    print("Next steps:")
    print("  1. In the Kaggle UI, save that folder as a private Dataset")
    print("     (Data tab -> add outputs as dataset) before ending the session.")
    print("  2. Stage 2 (GRPO), with the same base model:")
    print("       SQLPILOT_BASE_MODEL=%s" % base_model)
    print("       python -m sqlpilot.training.train_grpo \\")
    print("           --data %s --sft-adapter %s \\" % (train_jsonl, output_dir))
    print("           --db-root %s/databases" % spider_dir)
    print("  3. Or evaluate first: python -m sqlpilot.evaluation.eval_sql \\")
    print(
        "       --data %s --db-root %s/databases --base-model %s \\"
        % (data_dir / "eval.jsonl", spider_dir, base_model)
    )
    print("       --adapter %s --output eval_outputs/sft_predictions.jsonl" % output_dir)
    print("=" * 72)


if __name__ == "__main__":
    main()
