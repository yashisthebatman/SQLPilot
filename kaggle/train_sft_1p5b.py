"""Train SQLPilot Stage-1 SFT on Kaggle's free T4 tier — one script, start to finish.

Model choice: Qwen/Qwen2.5-Coder-1.5B-Instruct (the compute-light default).
Half the weights of the 3B config, ~3-4 GB VRAM in 4-bit QLoRA at batch 4,
and roughly 2x faster per step — a 2-epoch run over Spider train should take
~1-2 GPU-hours on one T4, less with both (estimate; read the trainer's it/s
and extrapolate). Swap models with SQLPILOT_BASE_MODEL or --base-model.

GPU strategy (built for one-shot Save & Run All execution):
  * Batch 4/seq 1280 on purpose: at batch 8 the fp32 logits spike alone
    (~6 GB) risks an OOM that wastes the session. Batch 4 peaks ~7-8 GB —
    fast, with a wide safety margin under 16 GB.
  * If 2 GPUs are visible, the script first smoke-tests distributed training
    (torchrun, 16 rows). If that passes, the full run uses both GPUs
    (grad-accum halved so the effective batch stays 16). If anything in the
    distributed path fails, it automatically falls back to single-GPU.
    --no-ddp forces single-GPU from the start.

Kaggle setup (5 minutes):
  1. Create a Notebook. Accelerator: GPU T4 x2. Internet: ON (needed for
     pip + the HF model download; the setting is saved with the notebook).
  2. Add Input: a Kaggle Dataset containing the extracted official Spider
     download (train.json, dev.json, databases/<db_id>/<db_id>.sqlite) —
     https://yale-lily.github.io/spider (zip it up and upload as a Dataset).
  3. Either paste this file into a cell and run it, upload the repo, or use
     notebooks/kaggle_sft_runall.ipynb and hit Run All / Save & Run All.
     Smoke-test first when watching:

         !python train_sft_1p5b.py --smoke

     then the real (long) run, which Save & Run All keeps alive in the
     background after you close the tab:

         !python train_sft_1p5b.py

  4. Outputs land in /kaggle/working/outputs/sft-1p5b-t4. With Save & Run
     All the version output persists after the run — add it as a private
     Kaggle Dataset before starting Stage 2 (GRPO). An interrupted run can
     resume from its last checkpoint with --resume-from <checkpoint-dir>.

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
CONFIG_ACCUM = 4  # configs/sft_t4_1p5b.yaml gradient_accumulation_steps


def kaggle_working() -> Path:
    return Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()


def ensure_package() -> Path:
    """Make the sqlpilot package importable; clone the repo if needed."""
    candidates = [
        Path("/kaggle/working/SQLPilot"),
        Path.cwd(),
        Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd(),
    ]
    input_root = Path("/kaggle/input")
    if input_root.exists():  # repo uploaded as a Kaggle Dataset
        for hit in sorted(input_root.rglob("train_sft_1p5b.py")):
            candidates.append(hit.parent.parent)
        for hit in sorted(input_root.rglob("train_sft.py")):
            if hit.parent.name == "training":
                candidates.append(hit.parents[3])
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


def extract_spider_zip(zip_path: Path, dest: Path) -> Path | None:
    """Extract a Spider zip into dest; return the dir holding train.json.

    Kaggle usually unzips dataset uploads itself, but if the archive lands
    as-is this saves the run. Returns None if the zip is not Spider-shaped.
    """
    import zipfile

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        has_train = any(
            name.endswith("train.json") or name.endswith("train_spider.json") for name in names
        )
        has_databases = any("/databases/" in name or "/database/" in name for name in names)
        if not (has_train and has_databases):
            return None
        dest.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest.resolve()
        for member in names:
            target = (dest / member).resolve()
            if not str(target).startswith(str(dest_resolved)):
                continue  # zip-slip guard
            zf.extract(member, dest)
    for pattern in ("train.json", "train_spider.json"):
        for hit in sorted(dest.rglob(pattern)):
            if (hit.parent / "databases").exists() or (hit.parent / "database").exists():
                return hit.parent
    return None


def find_spider_dir() -> Path:
    """Locate Spider: extracted files first, then a zip to auto-extract."""
    roots = [Path("/kaggle/input"), Path("data/raw"), kaggle_working()]
    for root in roots:
        if root.exists():
            for pattern in ("train.json", "train_spider.json"):
                for hit in sorted(root.rglob(pattern)):
                    if (hit.parent / "databases").exists() or (
                        hit.parent / "database"
                    ).exists():
                        print(f"[sqlpilot] Spider found at {hit.parent}")
                        return hit.parent
    for root in roots:
        if root.exists():
            for zip_path in sorted(root.rglob("*.zip")):
                dest = kaggle_working() / "spider-autoextract" / zip_path.stem
                try:
                    found = extract_spider_zip(zip_path, dest)
                except Exception as exc:  # corrupt/non-zip file: keep searching
                    print(f"[sqlpilot] skipping {zip_path}: {exc}")
                    continue
                if found is not None:
                    print(f"[sqlpilot] extracted Spider zip {zip_path} -> {found}")
                    return found
    raise FileNotFoundError(
        "Could not find Spider (train.json + databases/) under /kaggle/input. "
        "Download it from https://yale-lily.github.io/spider (the 'Spider "
        "Dataset' Google Drive link; click 'Download anyway'), then either "
        "upload the zip as a Kaggle Dataset (this script auto-extracts it) "
        "or unzip it and upload the folder. Attach the dataset and rerun. "
        "(Locally: place the extracted folder at data/raw/spider/.)"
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
    print("[sqlpilot] installing training dependencies (idempotent)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)


def check_gpus() -> int:
    """Print GPU info and return the visible CUDA device count."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA GPU visible. Enable Accelerator -> GPU T4 x2 in the "
            "Kaggle notebook settings and restart the runtime."
        )
    count = torch.cuda.device_count()
    for i in range(count):
        print(f"[sqlpilot] GPU {i}: {torch.cuda.get_device_name(i)} "
              f"| capability {torch.cuda.get_device_capability(i)}")
    print(f"[sqlpilot] torch {torch.__version__} | {count} GPU(s) visible")
    return count


def _env(repo: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "src")
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def build_train_command(
    repo: Path,
    config_path: Path,
    data_path: Path,
    output_dir: Path,
    base_model: str,
    max_rows: int | None = None,
    resume_from: str | None = None,
    grad_accum: int | None = None,
    ddp_nproc: int | None = None,
) -> list[str]:
    """Command to launch train_sft, optionally distributed via torchrun."""
    if ddp_nproc and ddp_nproc > 1:
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            f"--nproc_per_node={ddp_nproc}", "--master_port=29511",
            "-m", "sqlpilot.training.train_sft",
        ]
    else:
        cmd = [sys.executable, "-m", "sqlpilot.training.train_sft"]
    cmd += [
        "--config", str(config_path),
        "--data", str(data_path),
        "--output-dir", str(output_dir),
        "--base-model", base_model,
    ]
    if max_rows is not None:
        cmd += ["--max-rows", str(max_rows)]
    if resume_from:
        cmd += ["--resume-from", str(resume_from)]
    if grad_accum is not None:
        cmd += ["--grad-accum-steps", str(grad_accum)]
    return cmd


def run_command(cmd: list[str], repo: Path, label: str) -> int:
    print(f"[sqlpilot] {label}: {' '.join(cmd)}", flush=True)
    completed = subprocess.run(cmd, cwd=repo, env=_env(repo), check=False)
    print(f"[sqlpilot] {label} exited with code {completed.returncode}", flush=True)
    return completed.returncode


def latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = sorted(output_dir.glob("checkpoint-*"))
    return checkpoints[-1] if checkpoints else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--smoke", action="store_true", help="Train on 32 rows to validate the loop"
    )
    parser.add_argument(
        "--base-model", default=None,
        help=f"Override base model (default {DEFAULT_BASE_MODEL})",
    )
    parser.add_argument(
        "--resume-from", default=None, help="Checkpoint dir to resume training from"
    )
    parser.add_argument(
        "--force-prepare", action="store_true", help="Rebuild data splits even if cached"
    )
    parser.add_argument(
        "--no-ddp", action="store_true", help="Force single-GPU (skip 2-GPU auto mode)"
    )
    parser.add_argument(
        "--eval-after", type=int, default=0,
        help="If >0, eval the result on N eval rows after training (0 = skip)",
    )
    args = parser.parse_args(argv)

    repo = ensure_package()
    install_training_deps()
    n_gpu = check_gpus()

    from sqlpilot.data.prepare_dataset import prepare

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
    ddp_grad_accum = max(1, CONFIG_ACCUM // n_gpu) if n_gpu > 1 else None
    want_ddp = n_gpu > 1 and not args.no_ddp

    use_ddp = False
    if want_ddp and not args.smoke:
        # Preflight: prove the distributed path works on 16 rows before the
        # long run commits hours to it. Any failure -> single GPU, no loss.
        smoke_out = work / "outputs" / "ddp-smoke"
        preflight = build_train_command(
            repo, config_path, train_jsonl, smoke_out, base_model,
            max_rows=16, grad_accum=ddp_grad_accum, ddp_nproc=n_gpu,
        )
        if run_command(preflight, repo, "DDP preflight (16 rows)") == 0:
            use_ddp = True
            print(f"[sqlpilot] DDP preflight passed: full run will use {n_gpu} GPUs")
        else:
            print("[sqlpilot] DDP preflight failed; falling back to single GPU")
    elif want_ddp and args.smoke:
        use_ddp = True  # smoke run itself tests the distributed path

    max_rows = 32 if args.smoke else None
    print(
        f"[sqlpilot] Stage-1 SFT: base={base_model} gpus={n_gpu} ddp={use_ddp} "
        f"smoke={args.smoke} output={output_dir}"
    )
    start = time.time()
    cmd = build_train_command(
        repo, config_path, train_jsonl, output_dir, base_model,
        max_rows=max_rows, resume_from=args.resume_from,
        grad_accum=ddp_grad_accum if use_ddp else None,
        ddp_nproc=n_gpu if use_ddp else None,
    )
    rc = run_command(cmd, repo, "Stage-1 SFT training")
    if rc != 0 and use_ddp:
        # One automatic retry on a single GPU, resuming from the latest
        # checkpoint if the distributed run got far enough to save one.
        resume = args.resume_from or latest_checkpoint(output_dir)
        print(f"[sqlpilot] distributed run failed; retrying single-GPU (resume={resume})")
        cmd = build_train_command(
            repo, config_path, train_jsonl, output_dir, base_model,
            max_rows=max_rows, resume_from=str(resume) if resume else None,
        )
        rc = run_command(cmd, repo, "Stage-1 SFT training (single-GPU retry)")
        use_ddp = False
    if rc != 0:
        raise SystemExit(
            f"Training failed with exit code {rc}. See the log above; "
            "common causes: no Internet for the model download, Spider not "
            "attached, or OOM (rerun with --no-ddp / smaller batch in config)."
        )
    print(f"[sqlpilot] training finished in {(time.time() - start) / 60:.1f} min (ddp={use_ddp})")

    if args.eval_after > 0 and not args.smoke:
        eval_out = work / "eval_outputs" / "sft_predictions.jsonl"
        eval_cmd = [
            sys.executable, "-m", "sqlpilot.evaluation.eval_sql",
            "--data", str(data_dir / "eval.jsonl"),
            "--db-root", str(spider_dir / "databases"),
            "--base-model", base_model,
            "--adapter", str(output_dir),
            "--output", str(eval_out),
            "--summary", str(work / "eval_outputs" / "sft_summary.json"),
            "--limit", str(args.eval_after),
        ]
        run_command(eval_cmd, repo, "Post-training eval (non-fatal)")

    print()
    print("=" * 72)
    print(f"Adapter saved to: {output_dir} (ddp={use_ddp})")
    print("Next steps:")
    print("  1. Save that folder as a private Kaggle Dataset (Data tab ->")
    print("     add outputs as dataset) before starting a new session.")
    print("  2. Stage 2 (GRPO), same base model:")
    print(f"       SQLPILOT_BASE_MODEL={base_model}")
    print("       python -m sqlpilot.training.train_grpo \\")
    print(f"           --data {train_jsonl} --sft-adapter {output_dir} \\")
    print(f"           --db-root {spider_dir / 'databases'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
