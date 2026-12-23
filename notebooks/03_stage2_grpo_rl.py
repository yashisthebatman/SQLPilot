# %% [markdown]
# SQLPilot Notebook 03 — Stage 2: execution-guided GRPO (Kaggle session 2)
#
# Inputs: Stage-1 adapter saved as a Kaggle Dataset in notebook 02, plus the
# processed data from notebook 01. The reward is the deterministic SQLite
# verifier (no judge model): format + syntax + schema grounding + exact
# execution match, minus penalties for destructive SQL / timeouts.
# Rollouts land in eval_outputs/grpo_rollouts_sample.jsonl — inspect them
# after the smoke run; they are the fastest way to spot reward hacking.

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
os.environ["PYTHONPATH"] = str(REPO / "src")  # so subprocess module runs find the package
os.chdir(REPO)
print("repo:", REPO)

# %%
subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "transformers>=4.44", "peft>=0.12", "trl>=0.12", "datasets>=2.21",
        "accelerate>=0.33", "bitsandbytes>=0.43", "sqlglot>=25",
    ],
    check=True,
)
sys.path.insert(0, str(REPO / "src"))

# %%
def find_file(name: str) -> Path:
    for root in [WORKING, Path("/kaggle/input"), REPO]:
        if root.exists():
            hits = sorted(root.rglob(name))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"{name} not found")

def find_adapter() -> Path:
    # Prefer the mounted SFT dataset; fall back to local outputs.
    for root in [Path("/kaggle/input"), WORKING]:
        if root.exists():
            hits = sorted(root.rglob("adapter_config.json"))
            hits = [h for h in hits if "sft" in str(h).lower()]
            real = [h for h in hits if "smoke" not in str(h).lower()]
            if real:
                return real[0].parent
            if hits:
                return hits[0].parent
    raise FileNotFoundError("SFT adapter not found; mount the notebook-02 output dataset.")

TRAIN_JSONL = find_file("train.jsonl")
SFT_ADAPTER = find_adapter()
print("train data:", TRAIN_JSONL)
print("sft adapter:", SFT_ADAPTER)

# %% [markdown]
# Spider databases dir (for resolving db paths): search inputs.

# %%
def find_db_root() -> Path:
    for root in [Path("/kaggle/input"), REPO / "data" / "raw"]:
        if root.exists():
            hits = sorted(root.rglob("*.sqlite"))
            if hits:
                return hits[0].parent.parent
    raise FileNotFoundError("Spider databases not found in inputs")

DB_ROOT = find_db_root()
print("db root:", DB_ROOT)

# %%
# Quick reward sanity check on CPU (no GPU needed): perfect vs destructive SQL.
from sqlpilot.verifier.rewards import reward_breakdown

sample_db = next(DB_ROOT.rglob("*.sqlite"))
perfect = reward_breakdown(
    "<reasoning>noop</reasoning>\n<sql>SELECT 1</sql>",
    gold_sql="SELECT 1",
    db_path=sample_db,
)
print("perfect SELECT 1 ->", perfect.total, perfect.components)
assert perfect.total == 1.5

# %%
# Smoke run: tiny prompt subset to validate the full GRPO loop end to end.
SMOKE = True
cmd = [
    sys.executable, "-m", "sqlpilot.training.train_grpo",
    "--config", "configs/grpo_t4_1p5b.yaml",
    "--data", str(TRAIN_JSONL),
    "--sft-adapter", str(SFT_ADAPTER),
    "--db-root", str(DB_ROOT),
    "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "--output-dir", str(WORKING / "outputs" / ("grpo-smoke" if SMOKE else "grpo-t4")),
]
if SMOKE:
    cmd += ["--max-prompts", "8"]
print(" ".join(cmd))
# GRPO forbids nn.DataParallel (the 2-GPU default): pin to one GPU.
grpo_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
subprocess.run(cmd, check=not SMOKE, cwd=REPO, env=grpo_env)

# %%
# Inspect rollouts: completions, component rewards, hallucination flags.
rollout_file = REPO / "eval_outputs" / "grpo_rollouts_sample.jsonl"
if rollout_file.exists():
    for line in rollout_file.read_text().splitlines()[:5]:
        print(line[:600])
else:
    print("No rollout log yet (smoke run may use a different working dir).")

# %%
# Full Stage-2 run.
RUN_FULL = not SMOKE
if RUN_FULL:
    subprocess.run(
        [
            sys.executable, "-m", "sqlpilot.training.train_grpo",
            "--config", "configs/grpo_t4_1p5b.yaml",
            "--data", str(TRAIN_JSONL),
            "--sft-adapter", str(SFT_ADAPTER),
            "--db-root", str(DB_ROOT),
            "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "--output-dir", str(WORKING / "outputs" / "grpo-t4"),
            "--max-prompts", "1200",  # cap: ~35s/step HF generation on T4; full epoch ~= 30h
        ],
        check=True,
        cwd=REPO,
        env=grpo_env,
    )

# %%
print("GRPO output:", WORKING / "outputs" / "grpo-t4")
print("Save it as a private Kaggle Dataset before ending the session, then run notebook 04.")
