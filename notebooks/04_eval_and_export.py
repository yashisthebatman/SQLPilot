# %% [markdown]
# SQLPilot Notebook 04 — evaluate all checkpoints identically + export
#
# Every checkpoint is scored on the SAME fixed eval.jsonl (db-disjoint from
# training): base zero-shot, Stage-1 SFT, Stage-2 GRPO. Metrics: execution
# accuracy (overall + by difficulty), valid-SQL rate, schema hallucination
# rate, latency, peak VRAM. No cherry-picking, no vibes.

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
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
os.environ["PYTHONPATH"] = str(REPO / "src")  # so subprocess module runs find the package
print("repo:", REPO)

# %%
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "transformers>=4.44", "peft>=0.12", "trl>=0.12", "datasets>=2.21",
     "accelerate>=0.33", "bitsandbytes>=0.43", "sqlglot>=25", "PyYAML>=6"],
    check=False,
)

# %%
def find_file(name: str) -> Path:
    for root in [WORKING, Path("/kaggle/input"), REPO]:
        if root.exists():
            hits = sorted(root.rglob(name))
            if hits:
                return hits[0]
    raise FileNotFoundError(name)

def find_adapter(marker: str) -> Path | None:
    for root in [WORKING, Path("/kaggle/input")]:
        if root.exists():
            hits = [
                h
                for h in sorted(root.rglob("adapter_config.json"))
                if marker in str(h).lower()
            ]
            if hits:
                return hits[0].parent
    return None

def find_db_root() -> Path:
    for root in [Path("/kaggle/input"), REPO / "data" / "raw"]:
        if root.exists():
            hits = sorted(root.rglob("*.sqlite"))
            if hits:
                return hits[0].parent.parent
    raise FileNotFoundError("Spider databases not found")

EVAL_JSONL = find_file("eval.jsonl")
DB_ROOT = find_db_root()
OUT = WORKING / "eval_outputs"
OUT.mkdir(parents=True, exist_ok=True)
print("eval:", EVAL_JSONL, "| db root:", DB_ROOT)

# %%
# Evaluate each available checkpoint (--limit for a quick pass, None for full).
LIMIT = None  # e.g. 50 for a first look
BASE_MODEL = os.environ.get("SQLPILOT_BASE_MODEL", "Qwen/Qwen2.5-Coder-3B-Instruct")
runs = [("base", BASE_MODEL, None)]
if (p := find_adapter("sft")):
    runs.append(("sft", BASE_MODEL, str(p)))
if (p := find_adapter("grpo")):
    runs.append(("grpo", BASE_MODEL, str(p)))

summaries = []
for name, base, adapter in runs:
    cmd = [
        sys.executable, "-m", "sqlpilot.evaluation.eval_sql",
        "--data", str(EVAL_JSONL),
        "--db-root", str(DB_ROOT),
        "--base-model", base,
        "--output", str(OUT / f"{name}_predictions.jsonl"),
        "--summary", str(OUT / f"{name}_summary.json"),
    ]
    if adapter:
        cmd += ["--adapter", adapter]
    if LIMIT:
        cmd += ["--limit", str(LIMIT)]
    print("RUN", name, " ".join(cmd))
    subprocess.run(cmd, check=False, cwd=REPO)
    summary_file = OUT / f"{name}_summary.json"
    if summary_file.exists():
        summaries.append((name, str(summary_file)))

# %%
# Markdown comparison table for the README / model card.
if summaries:
    args = []
    for name, path in summaries:
        args += ["--run", f"{name}:{path}"]
    subprocess.run(
        [sys.executable, "-m", "sqlpilot.evaluation.compare_runs", *args,
         "--output", str(OUT / "benchmark_table.md")],
        check=False, cwd=REPO,
    )
    table = OUT / "benchmark_table.md"
    if table.exists():
        print(table.read_text())

# %%
# Merge the best adapter (GRPO if present, else SFT) to fp16; quantize if tooling exists.
best_adapter = find_adapter("grpo") or find_adapter("sft")
if best_adapter:
    merged_dir = WORKING / "outputs" / "merged-best-fp16"
    subprocess.run(
        [
            sys.executable, "-m", "sqlpilot.training.merge_and_quant",
            "--base", BASE_MODEL,
            "--adapter", str(best_adapter),
            "--output-dir", str(merged_dir),
            "--quantize", "none",
        ],
        check=False, cwd=REPO,
    )
    print("merged:", merged_dir, "(add --quantize awq|gguf with tooling for the 4-bit export)")

# %%
print("Summaries:", summaries)
print("Copy eval_outputs/*_summary.json + benchmark_table.md numbers into README/MODEL_CARD.")
