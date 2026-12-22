# SQLPilot

A production-grade **Text-to-SQL small language model** trained with a
two-stage post-training pipeline:

1. **Stage 1 — cold-start QLoRA SFT** (4-bit NF4) on Spider, with strict
   `<reasoning>…</reasoning><sql>…</sql>` output formatting.
2. **Stage 2 — execution-guided GRPO** where the reward comes from a
   deterministic, sandboxed, read-only SQLite verifier — not from a judge model.

Everything is sized for **Kaggle's free tier: 2× NVIDIA T4 (16 GB VRAM each),
~30 GPU-hours/week, 12 h/session**. No A100/H100 assumptions anywhere.

> **Status:** code-complete and unit-tested locally (CPU). No training run has
> been executed yet — benchmark numbers in this README are placeholders marked
> `TBD (not yet measured)` until a real Kaggle run produces them. See
> `MODEL_CARD.md` for the same policy.

## Why a 3B specialist?

Frontier APIs answer Text-to-SQL well but cost per-token and need network +
data leaves your VPC. A 2–4B open-weights coder model fine-tuned with
execution feedback can approach them on multi-table joins/aggregations at a
fraction of the latency and VRAM, and can be served on a single commodity GPU.

## T4 VRAM budget (the math behind the configs)

Turing (sm75) constraints: **fp16 only** (no bf16 tensor cores) and no
FlashAttention-2 (needs sm80+) → `attn_implementation="sdpa"` everywhere.

| Item | Stage 1 SFT | Stage 2 GRPO |
|---|---|---|
| Base weights, 3B in 4-bit NF4 (+ scales) | ~1.9 GB | ~1.9 GB policy |
| Frozen reference model (KL anchor) | — | ~1.9 GB |
| LoRA params (r=16, all-linear, ~1–3% of base) + grads | ~0.3 GB | ~0.3 GB |
| `paged_adamw_8bit` optimizer state (2× int8/param) | ~0.2 GB | ~0.2 GB |
| Activations (seq ≤1280, batch 2, grad checkpointing) | ~1.5–2.5 GB | ~1–1.5 GB |
| KV cache for rollouts (gen batch 8 × ~1150 tok) | — | ~1–2 GB |
| CUDA context / fragmentation headroom | ~1 GB | ~1 GB |
| **Estimated total** | **~5–7 GB of 16 GB** | **~7–10 GB of 16 GB** |

These are estimates from parameter counts, not measurements; the eval harness
records *measured* peak VRAM (`torch.cuda.max_memory_allocated`) for every run.
The headroom is deliberate: it absorbs fragmentation and lets you raise
`num_generations` 4→6 or SFT batch 2→4 if `nvidia-smi` shows room.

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
  verifier/         sandboxed SQLite executor, sqlglot AST checks, comparator, rewards
  training/         train_sft.py · train_grpo.py · merge_and_quant.py
  evaluation/       eval_sql.py · compare_runs.py
  serving/          app.py (FastAPI demo endpoint)
notebooks/          Kaggle-ready cell scripts (# %%), run in order 01→04
tests/              pytest suite for verifier, data pipeline, config
```

## Quickstart (local, CPU-only — runs the test suite)

```bash
pip install -e ".[dev]"
pytest                      # verifier + data + config tests, no GPU needed
ruff check src tests
```

Training needs a GPU; see the **Kaggle runbook** below (added with the final
docs pass) and `notebooks/01…04`.

## License

MIT (see `pyproject.toml`). Spider/BIRD data remain under their own licenses.
