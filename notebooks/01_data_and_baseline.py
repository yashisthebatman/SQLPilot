# %% [markdown]
# SQLPilot Notebook 01 — data preparation + zero-shot baseline smoke test
#
# Kaggle setup:
#   * Accelerator: GPU T4 x2 (we use one; set `NUM_GPUS = 1` below)
#   * Internet: ON (for `pip install`), or pre-install deps in the image
#   * Input: upload the official Spider zip (`train.json`, `dev.json`,
#     `databases/<db_id>/<db_id>.sqlite`) as a Kaggle Dataset and attach it.
#     The cell below searches /kaggle/input for train.json automatically.

# %%
import os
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
WORKING = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
sys.path.insert(0, str(REPO / "src"))
os.environ["PYTHONPATH"] = str(REPO / "src")  # so subprocess module runs find the package
os.chdir(REPO)
print("repo:", REPO)

# %%
# Core deps are tiny (sqlglot + pyyaml). Training deps come in notebook 02.
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "sqlglot>=25", "PyYAML>=6"],
    check=False,
)

# %%
# Locate the Spider download (Kaggle input mount or local data/raw/spider).
def find_spider_dir() -> Path:
    for root in [Path("/kaggle/input"), REPO / "data" / "raw"]:
        if root.exists():
            hits = sorted(root.rglob("train.json"))
            dirs = [h.parent for h in hits if (h.parent / "databases").exists()]
            if dirs:
                return dirs[0]
    raise FileNotFoundError(
        "Spider not found. Attach a Kaggle Dataset containing the extracted "
        "Spider directory (train.json + databases/) or place it at data/raw/spider."
    )

SPIDER_DIR = find_spider_dir()
print("spider dir:", SPIDER_DIR)

# %%
# Build leakage-safe splits: db_id-disjoint train/val + fixed eval subset.
from sqlpilot.data.prepare_dataset import prepare

manifest = prepare(
    spider_dir=SPIDER_DIR,
    output_dir=WORKING / "sqlpilot-data",
    seed=13,
    val_db_fraction=0.12,
    eval_size=400,
    sample_rows_per_table=1,
)
import json

print(json.dumps(manifest, indent=2))
assert manifest["db_overlap_train_vs_heldout"] == 0

# %%
# Inspect a few prepared rows.
rows = [json.loads(line) for line in open(WORKING / "sqlpilot-data" / "train.jsonl")]
for row in rows[:2]:
    print("Q:", row["question"])
    print(row["ddl"][:400])
    print("GOLD:", row["gold_sql"], "| difficulty:", row["difficulty"])
    print("REASONING:", row["reasoning"])
    print("---")

# %%
# Optional zero-shot smoke test on 5 eval rows (needs GPU; skip gracefully CPU-only).
try:
    import torch

    if torch.cuda.is_available():
        out = WORKING / "eval_outputs" / "baseline_smoke.jsonl"
        subprocess.run(
            [
                sys.executable, "-m", "sqlpilot.evaluation.eval_sql",
                "--data", str(WORKING / "sqlpilot-data" / "eval.jsonl"),
                "--db-root", str(SPIDER_DIR / "databases"),
                "--output", str(out),
                "--limit", "5",
            ],
            check=False,
            cwd=REPO,
        )
    else:
        print("No GPU in this session; baseline eval runs in notebook 04.")
except ImportError:
    print("torch not installed; skipping baseline smoke test.")

# %%
print("Next: notebook 02 (Stage-1 QLoRA SFT).")
print("Processed data at:", WORKING / "sqlpilot-data")
