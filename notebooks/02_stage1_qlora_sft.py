# %% [markdown]
# SQLPilot Notebook 02 — Stage 1: cold-start QLoRA SFT (Kaggle session 1)
#
# Before running: enable GPU T4 x2 + Internet, attach the Spider dataset and
# (for repeat sessions) the SQLPilot repo + data from notebook 01 outputs.
# Output checkpoint: /kaggle/working/outputs/sft-t4 — after this session,
# save it as a **private Kaggle Dataset** (`outputs/sft-t4`) so session 2
# (GRPO) can mount it even if this session dies at the 12 h limit.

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
# Training stack. Kaggle GPU images preinstall most of this; pin floors only.
subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "transformers>=4.44", "peft>=0.12", "trl>=0.12", "datasets>=2.21",
        "accelerate>=0.33", "bitsandbytes>=0.43",
    ],
    check=False,
)
import torch

print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    assert torch.cuda.get_device_capability(0) < (8, 0), (
        "Found a modern GPU; fp16 config still works but adjust configs if desired."
    )

# %%
# Locate train.jsonl from notebook 01 (working dir or mounted input dataset).
def find_file(name: str) -> Path:
    for root in [WORKING, Path("/kaggle/input"), REPO]:
        if root.exists():
            hits = sorted(root.rglob(name))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"{name} not found; run notebook 01 first.")

TRAIN_JSONL = find_file("train.jsonl")
print("train data:", TRAIN_JSONL)

# %%
# Smoke test first (fast fail): 32 rows, a few steps.
SMOKE = True  # set False for the real run
cmd = [
    sys.executable, "-m", "sqlpilot.training.train_sft",
    "--config", "configs/sft_t4.yaml",
    "--data", str(TRAIN_JSONL),
    "--output-dir", str(WORKING / "outputs" / "sft-smoke"),
]
if SMOKE:
    cmd += ["--max-rows", "32"]
print(" ".join(cmd))
subprocess.run(cmd, check=not SMOKE, cwd=REPO)

# %%
# Full Stage-1 run (~7k rows, 3 epochs, effective batch 16).
# Resume support: pass --resume-from <checkpoint> if a previous session died.
RUN_FULL = not SMOKE
if RUN_FULL:
    subprocess.run(
        [
            sys.executable, "-m", "sqlpilot.training.train_sft",
            "--config", "configs/sft_t4.yaml",
            "--data", str(TRAIN_JSONL),
            "--output-dir", str(WORKING / "outputs" / "sft-t4"),
        ],
        check=True,
        cwd=REPO,
    )

# %%
print("SFT output:", WORKING / "outputs" / "sft-t4")
print("IMPORTANT: in the Kaggle UI, add /kaggle/working/outputs/sft-t4 as a "
      "private Dataset output (Data tab -> 'Add outputs as dataset') before "
      "ending this session. Notebook 03 mounts it.")
