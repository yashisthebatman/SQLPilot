# SQLPilot

A production-grade **Text-to-SQL small language model** trained with a
two-stage post-training pipeline:

1. **Stage 1 — cold-start QLoRA SFT** (4-bit NF4) on Spider, with strict
   `<reasoning>…</reasoning><sql>…</sql>` output formatting.
2. **Stage 2 — execution-guided GRPO** where the reward comes from a
   deterministic, sandboxed, read-only SQLite verifier — not a judge model.

Everything is sized for **Kaggle's free tier: 2× NVIDIA T4 (16 GB VRAM each),
~30 GPU-hours/week, 12 h/session**. No A100/H100 assumptions anywhere.

> **Status:** code-complete and unit-tested locally (CPU, 94 tests passing).
> **No training run has been executed yet** — every number below is marked
> `TBD (not yet measured)` until a real Kaggle run produces
> `eval_outputs/*_summary.json`. See `MODEL_CARD.md`.

## Why a 3B specialist?

Frontier APIs answer Text-to-SQL well but cost per token, need network, and
send your schema (and questions) to a third party. A 2–4B open-weights coder
model fine-tuned with execution feedback can approach them on multi-table
joins/aggregations at a fraction of the latency and VRAM, served from a
single commodity GPU inside your VPC.

## The four engineering problems this repo solves

1. **Small-model precision** — a 3B base (`Qwen/Qwen2.5-Coder-3B-Instruct`
   default; `Qwen/Qwen3.5-4B` / `Phi-4-mini-instruct` via
   `SQLPILOT_BASE_MODEL`) post-trained with execution feedback, measured
   against its own zero-shot baseline on identical splits.
2. **Schema hallucinations** — SFT data is schema-grounded by construction,
   and GRPO pays +0.15 only when *every* referenced table/column exists in
   the live database (scope-aware AST check, `src/sqlpilot/verifier/`).
3. **Deterministic safe RL reward** — sandboxed SQLite: read-only URI,
   `PRAGMA query_only`, authorizer allowlist, AST gate rejecting all
   non-SELECT statements, 2 s progress-handler timeout, 1000-row cap.
4. **T4 survival** — fp16 (Turing has no bf16 tensor cores), SDPA attention
   (no FlashAttention-2 below sm80), NF4 double-quant, paged 8-bit AdamW,
   gradient checkpointing, resumable checkpoints across Kaggle sessions.

## T4 VRAM budget (the math behind the configs)

| Item | Stage 1 SFT | Stage 2 GRPO |
|---|---|---|
| Base weights, 3B in 4-bit NF4 (+ scales) | ~1.9 GB | ~1.9 GB policy |
| Frozen reference model (KL anchor) | — | ~1.9 GB |
| LoRA params (r=16, all-linear) + grads | ~0.3 GB | ~0.3 GB |
| `paged_adamw_8bit` optimizer state | ~0.2 GB | ~0.2 GB |
| Activations (seq ≤1280, checkpointing) | ~1.5–2.5 GB | ~1–1.5 GB |
| KV cache for rollouts (gen batch 8 × ~1150 tok) | — | ~1–2 GB |
| CUDA context / fragmentation headroom | ~1 GB | ~1 GB |
| **Estimated total** | **~5–7 GB of 16 GB** | **~7–10 GB of 16 GB** |

Estimates from parameter counts; the eval harness records *measured* peak
VRAM. Headroom is deliberate — raise SFT batch 2→4 or GRPO rollouts 4→6 only
if `nvidia-smi` shows room.

## Pipeline

```mermaid
flowchart LR
    subgraph data["Data (zero-leakage)"]
        A[Spider train+dev] --> B[Split by db_id]
        B --> C[train.jsonl]
        B --> D[eval.jsonl<br/>fixed 300–500 queries]
    end
    subgraph s1["Stage 1 — Kaggle session 1"]
        C --> E[QLoRA SFT<br/>NF4 + paged_adamw_8bit]
        E --> F[SFT adapter<br/>→ Kaggle Dataset]
    end
    subgraph s2["Stage 2 — Kaggle session 2"]
        F --> G[Merge adapter]
        G --> H[GRPO + SQLite verifier rewards]
        H --> I[GRPO adapter]
    end
    subgraph out["Evaluate & serve"]
        I --> J[eval_sql.py<br/>base vs SFT vs GRPO]
        J --> K[compare_runs.py<br/>Markdown table]
        I --> L[merge_and_quant.py<br/>FP16 / AWQ / GGUF]
        L --> M[FastAPI serving]
    end
```

## Repository layout

```
configs/            T4 hyperparameters (sft_t4.yaml, grpo_t4.yaml)
src/sqlpilot/
  config.py         typed YAML config loading (+ env-var model override)
  data/             Spider prep, db_id-disjoint splits, DDL serializer, prompts
  verifier/         sandbox · ast_checks · comparator · rewards
  training/         common · train_sft · train_grpo · merge_and_quant
  evaluation/       eval_sql · compare_runs
  serving/          app.py (FastAPI demo endpoint)
notebooks/          Kaggle-ready cell scripts (# %%), run in order 01→04
tests/              pytest suite (verifier, data, config, training, eval, serving)
MODEL_CARD.md       model card with honest TBD metrics
```

Note: modules live under the `sqlpilot` package (`src/sqlpilot/…`) rather
than flat under `src/` — same files, import-safe names.

## Local development (CPU-only, no GPU needed for the verifier/data/tests)

```bash
pip install -e ".[dev,serve]"
pytest            # 94 tests: sandbox, AST grounding, comparator, rewards, splits
ruff check src tests notebooks
```

Training extras (`pip install -e ".[train]"`) are only needed on the GPU
machine; training modules import lazily so everything above works without
torch/peft/trl installed.

Serving demo (validation works with no model loaded):

```bash
SQLPILOT_MODEL_PATH=outputs/merged-best-fp16 \
  uvicorn sqlpilot.serving.app:app --port 8000
curl localhost:8000/validate -X POST -H 'content-type: application/json' \
  -d '{"sql":"SELECT nickname FROM users","schema":{"users":["user_id","name"]}}'
```

## Benchmarks

All checkpoints scored on the **identical** fixed eval split by the same
verifier. **Not yet measured** — run notebook 04, then paste the generated
table here (numbers must come from `eval_outputs/*_summary.json`).

| Run | n | Exec accuracy % | Valid SQL % | Hallucination % | Avg latency ms | Peak VRAM GB |
|---|---|---|---|---|---|---|
| Base (zero-shot) | TBD | TBD (not yet measured) | TBD | TBD | TBD | TBD |
| Stage 1: QLoRA SFT | TBD | TBD (not yet measured) | TBD | TBD | TBD | TBD |
| Stage 2: SFT + GRPO | TBD | TBD (not yet measured) | TBD | TBD | TBD | TBD |
| 4-bit export | TBD | TBD (not yet measured) | TBD | TBD | TBD | TBD |

Difficulty breakdowns (easy/medium/hard/extra) are in each summary JSON.

## Fastest path: train the 1.5B model on Kaggle (single script)

For a first real fine-tune with minimal compute, use the lightweight script
and config pair:

- **Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` — half the 3B config's
  weights (~0.9 GB in 4-bit), ~3–4 GB VRAM total on a T4, roughly 2× faster
  per step. Estimated **~1–2 GPU-hours** for 2 epochs over Spider train
  (estimate — extrapolate from the trainer's it/s log). Swap to the 3B with
  `SQLPILOT_BASE_MODEL=Qwen/Qwen2.5-Coder-3B-Instruct` + `configs/sft_t4.yaml`.
- **Script:** `kaggle/train_sft_1p5b.py` — one file: finds/clones the repo,
  installs deps, checks the GPU, builds the db-disjoint splits, trains
  (`--smoke` for a 32-row rehearsal), and prints next-step commands.
  Kaggle setup: GPU T4 ×2, Internet ON, attach a Dataset containing the
  extracted Spider folder, paste the script into a cell, run
  `!python train_sft_1p5b.py --smoke` then `!python train_sft_1p5b.py`.
  Save `/kaggle/working/outputs/sft-1p5b-t4` as a private Dataset when done.
- **Run-All notebook:** `notebooks/kaggle_sft_runall.ipynb` — upload it,
  attach Spider, Internet ON, then **Run All** or **Save & Run All** (keeps
  running in the background; outputs persist in the saved version). It
  smoke-tests 2-GPU distributed training first and only uses both T4s if
  that passes, falling back to one GPU automatically. Batch 4 is deliberate:
  batch 8 risks a ~6 GB fp32-logits OOM spike that would waste the session.

## Pushing accuracy: RFT, DPO, and self-consistency

An honest note on leaderboards: Spider's test leaderboard top-10 scores
~86%+ execution accuracy with GPT-4-class models. No 1.5–4B model trained on
a free T4 credibly reaches that, and this repo won't pretend otherwise. What
*is* achievable — and is the state of the art for small models — is stacking
execution-centric post-training methods, each cheap on a T4:

1. **SFT** (Stage 1) — gold supervision, schema-grounded.
2. **RFT / rejection-sampling FT** — sample k=8 from the SFT policy on train
   prompts, keep completions whose execution matches gold, continue SFT on
   the model's *own* correct reasoning modes (`training/generate_rft.py` →
   `train_sft --init-adapter`). STaR-style self-distillation, no RL infra.
3. **GRPO** (Stage 2) — policy optimization directly on the verifier reward.
4. **DPO on hard negatives** — pairs from the same rollout pass (correct vs
   highest-reward incorrect) (`training/train_dpo.py`), a cheap alternative
   or sequel to GRPO.
5. **Self-consistency / MBR decoding at inference** — sample k=5–8, execute
   every candidate, cluster by result set, answer with the majority cluster
   (`eval_sql --num-samples 5`). Voting over *answers* beats voting over SQL
   text; this is the single biggest cheap win in the Spider literature.
   `oracle@k` in every summary tells you the headroom before voting.

Measure each step on the identical held-out eval split (greedy *and*
self-consistent decoding) and keep only what actually helps. See
`notebooks/05_rft_and_dpo.py` for the Kaggle flow.

## Kaggle runbook (two sessions — never lose a checkpoint)

Prereqs (once): download Spider from <https://yale-lily.github.io/spider>
(click **Spider Dataset** → Google Drive → **Download anyway**; you get a
zip containing `train.json`, `dev.json`, `databases/`). Upload that zip —
no manual unzipping needed, the Kaggle script and Run-All notebook
auto-extract it — as a **Kaggle Dataset** (e.g. `spider-sqlite`), then
attach it via **Add Input**. (Shortcut: search Kaggle Datasets for an
existing Spider upload and attach that; verify it contains `train.json`
and `databases/`.) Clone/copy this repo into `/kaggle/working/SQLPilot`.
Enable GPU T4 ×2 + Internet on each session.

**Session 1 — data + Stage-1 SFT** (`notebooks/01`, then `02`):
1. Run `01_data_and_baseline.py`: finds Spider under `/kaggle/input`, builds
   `data/processed/{train,val,eval}.jsonl` + `splits.json` (asserts zero
   `db_id` overlap). Set `SMOKE=True` first pass in notebook 02 (32 rows).
2. Full SFT: `python -m sqlpilot.training.train_sft --config configs/sft_t4.yaml --data <train.jsonl> --output-dir outputs/sft-t4`.
   Checkpoints save every 200 steps; resume with `--resume-from outputs/sft-t4/checkpoint-N`.
3. **Before ending the session:** in the Kaggle UI, add
   `/kaggle/working/outputs/sft-t4` (and `data/processed`) as a private
   Kaggle Dataset output. This is your insurance against the 12 h limit.

**Session 2 — Stage-2 GRPO** (`notebooks/03`):
1. Attach the Session-1 output dataset + Spider dataset.
2. Smoke run (`SMOKE=True`, 8 prompts), then inspect
   `eval_outputs/grpo_rollouts_sample.jsonl` — completions + per-component
   rewards. Watch `grpo_reward_telemetry.jsonl`: per-call reward std near
   zero for many steps = no learnable signal on those prompts.
3. Full run with `--sft-adapter <mounted sft-t4> --db-root <Spider>/databases`;
   checkpoints every 50 steps to `outputs/grpo-t4`. Save as a Dataset again.

**Session 3 (short) — eval + export** (`notebooks/04`):
1. `eval_sql.py` for base / SFT / GRPO on the same `eval.jsonl`.
2. `compare_runs.py` → `eval_outputs/benchmark_table.md`; paste into README
   + `MODEL_CARD.md`, replacing every `TBD`.
3. `merge_and_quant.py --adapter <best> --output-dir outputs/merged-best-fp16`
   (add `--quantize awq` with `pip install autoawq`, or `--quantize gguf
   --llama-cpp-dir <llama.cpp checkout>` for the 4-bit artifacts).
4. Serve: `SQLPILOT_MODEL_PATH=outputs/merged-best-fp16 uvicorn sqlpilot.serving.app:app`.

Weekly budget check: SFT 3 epochs ≈ a few GPU-hours on one T4; GRPO is the
long pole (HF generation, no vLLM on T4 by design) — cap with
`--max-prompts` and `max_steps` in `configs/grpo_t4.yaml` to fit ~30 h/week,
and lean on checkpoint resume instead of heroic single sessions.

## Design choices worth knowing

- **Reward** (`verifier/rewards.py`): +0.15 format, +0.20 parse/read-only,
  +0.15 schema grounding, +1.00 exact execution match, −0.50
  destructive/timeout, −0.10 prose outside tags, −0.10 over-length.
  `reward_breakdown()` exposes each component — watch for a model farming
  format points with valid-but-wrong SQL.
- **Comparator**: column names ignored; floats at 1e-4; ordered comparison
  iff gold has top-level `ORDER BY`, else multiset; result sets capped at
  1000 rows (documented limitation).
- **Reasoning targets** are deterministic AST summaries of gold SQL
  (Spider has no rationales) — reproducible, and removable via
  `--no-reasoning` for latency.
- **TRL version drift** is absorbed by filtering config kwargs against the
  installed signatures (`training/common.py`), since TRL renames fields
  (`max_seq_length`→`max_length`, `tokenizer`→`processing_class`).

## License

MIT (see `pyproject.toml`). Spider/BIRD data and base-model weights remain
under their own licenses — check before redistributing artifacts.
