# %% [markdown]
# SQLPilot Notebook 05 — RFT round + DPO (after SFT, before/after GRPO)
#
# Flow: sample from the current policy on TRAIN prompts -> keep only
# execution-correct completions (RFT data) and build chosen/rejected pairs
# (DPO data) -> continued SFT (--init-adapter) and/or DPO.
# Requires: GPU T4, repo on sys.path (notebook 01 setup), prepared data from
# notebook 01, an SFT adapter from notebook 02. All labels come from the
# SQLite verifier — no judge model anywhere.

# %%
import subprocess
import sys
from pathlib import Path


def _find_repo() -> Path:
    candidates = [Path("/kaggle/working/SQLPilot"), Path.cwd()]
    input_root = Path("/kaggle/input")
    if input_root.exists():
        for hit in sorted(input_root.rglob("train_sft.py")):
            if hit.parent.name == "training":
                candidates.append(hit.parents[3])
    for candidate in candidates:
        if (candidate / "src" / "sqlpilot").exists():
            if str(candidate).startswith("/kaggle/input"):
                # Attached previous-version outputs are read-only: copy to working dir.
                import shutil

                dest = Path("/kaggle/working/SQLPilot")
                if not (dest / "src" / "sqlpilot").exists():
                    shutil.copytree(candidate, dest, dirs_exist_ok=True)
                return dest
            return candidate
    return Path.cwd()


REPO = _find_repo()
sys.path.insert(0, str(REPO / "src"))

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SFT_ADAPTER = "/kaggle/working/outputs/sft-1p5b-t4"  # or mounted dataset path
TRAIN_JSONL = "/kaggle/working/sqlpilot-data/train.jsonl"
DB_ROOT = "/kaggle/input/spider-sqlite/databases"  # adjust to your mount

# %%
# 1) Sample k=8 per train prompt; write RFT records + DPO pairs.
subprocess.run(
    [
        sys.executable, "-m", "sqlpilot.training.generate_rft",
        "--data", TRAIN_JSONL,
        "--db-root", DB_ROOT,
        "--base-model", BASE_MODEL,
        "--adapter", SFT_ADAPTER,
        "--num-samples", "8",
        "--temperature", "0.8",
        "--output-rft", "eval_outputs/rft_round1.jsonl",
        "--output-dpo", "eval_outputs/dpo_pairs_round1.jsonl",
    ],
    check=True,
    cwd=REPO,
)

# %%
# 2) Continued SFT on the RFT data (fresh LoRA on top of the merged SFT policy).
subprocess.run(
    [
        sys.executable, "-m", "sqlpilot.training.train_sft",
        "--config", "configs/sft_t4_1p5b.yaml",
        "--data", "eval_outputs/rft_round1.jsonl",
        "--init-adapter", SFT_ADAPTER,
        "--output-dir", "outputs/rft1-t4",
    ],
    check=True,
    cwd=REPO,
)

# %%
# 3) (Optional) DPO on the verified pairs, starting from the SFT policy.
RUN_DPO = True
if RUN_DPO:
    subprocess.run(
        [
            sys.executable, "-m", "sqlpilot.training.train_dpo",
            "--config", "configs/dpo_t4.yaml",
            "--data", "eval_outputs/dpo_pairs_round1.jsonl",
            "--init-adapter", SFT_ADAPTER,
            "--output-dir", "outputs/dpo1-t4",
        ],
        check=True,
        cwd=REPO,
    )

# %%
# 4) Evaluate each new checkpoint greedily AND with self-consistency.
for name, adapter in [("rft1", "outputs/rft1-t4"), ("dpo1", "outputs/dpo1-t4")]:
    for mode, extra in [("greedy", []), ("sc5", ["--num-samples", "5", "--temperature", "0.8"])]:
        subprocess.run(
            [
                sys.executable, "-m", "sqlpilot.evaluation.eval_sql",
                "--data", "/kaggle/working/sqlpilot-data/eval.jsonl",
                "--db-root", DB_ROOT,
                "--base-model", BASE_MODEL,
                "--adapter", adapter,
                "--output", f"eval_outputs/{name}_{mode}_predictions.jsonl",
                "--summary", f"eval_outputs/{name}_{mode}_summary.json",
                *extra,
            ],
            check=False,
            cwd=REPO,
        )
print("Done: compare *_summary.json files (note oracle_at_k headroom for sc5 runs).")
