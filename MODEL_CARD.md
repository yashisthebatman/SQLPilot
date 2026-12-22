# Model Card — SQLPilot (Text-to-SQL SLM)

> **Honesty note:** as of this commit the pipeline is code-complete and
> unit-tested, but **no training run has been executed yet**. Every metric
> below is a placeholder (`TBD`) to be replaced with measured values from
> `eval_outputs/*_summary.json` after real Kaggle runs. Do not quote numbers
> from this card until then.

## Model details

- **Base model:** `Qwen/Qwen2.5-Coder-3B-Instruct` (default; overridable via
  `SQLPILOT_BASE_MODEL`, e.g. `Qwen/Qwen3.5-4B`, `microsoft/Phi-4-mini-instruct`)
- **Architecture:** decoder-only causal LM, 4-bit NF4 quantized for training;
  merged checkpoints are saved in fp16; optional AWQ/GGUF 4-bit export.
- **Task:** natural-language question + SQLite schema DDL → single SQLite
  `SELECT` (optionally preceded by a 1–2 line `<reasoning>` plan).
- **Languages:** English questions, SQLite dialect SQL.

## Training data

- **Spider** (official train+dev pool), split **strictly by `db_id`**:
  ~12% of databases held out entirely; a fixed difficulty-stratified subset
  (target 400 queries) of the held-out pool is the permanent eval set.
  Zero database overlap between train and held-out is asserted in
  `data/processed/splits.json`. BIRD rows may be appended via
  `--extra-jsonl` under the same db-disjoint rule.
- **Reasoning target:** deterministic 1–2 line structural plan derived from
  the gold SQL AST (Spider ships no rationales). Toggleable
  (`--no-reasoning`) for direct `<sql>` output.
- **Schema serialization:** `CREATE TABLE` statements + one sample row per
  table (comment), sized to the ~900-token prompt budget.

## Post-training methods implemented

1. **SFT** (gold supervision) → 2. **RFT** (rejection-sampling FT on
   self-generated, execution-verified completions) → 3. **GRPO** on the
   verifier reward → 4. **DPO** on execution-verified chosen/rejected pairs.
   Inference optionally uses **self-consistency with execution-cluster
   voting** (sample k, execute all, majority result set wins; `oracle@k`
   reported as headroom). Honest ceiling: Spider's test-leaderboard top-10
   (~86%+) uses GPT-4-class models; this card claims only measured
   held-out dev-split numbers once runs exist — currently all TBD below.

## Training procedure

| | Stage 1 — SFT | Stage 2 — GRPO |
|---|---|---|
| Method | QLoRA, NF4 double-quant | GRPO (TRL) on merged SFT policy, fresh LoRA |
| LoRA | r=16, α=32, dropout 0.05, all-linear | same |
| LR | 2e-4 cosine, warmup 5% | 5e-6, KL β=0.04 to SFT reference |
| Batch | 2 × grad-accum 8 (seq ≤1280) | 1 × grad-accum 8, 4 rollouts/prompt |
| Optimizer | `paged_adamw_8bit` | `paged_adamw_8bit` |
| Precision | fp16 (T4/Turing: no bf16 cores), sdpa attn | fp16, sdpa attn |
| Reward | — (supervised targets) | +0.15 format, +0.20 parse/read-only, +0.15 schema grounding, +1.00 exact execution match, −0.50 destructive/timeout, −0.10 prose, −0.10 over-length |

Full hyperparameters: `configs/sft_t4.yaml`, `configs/grpo_t4.yaml`.

## Evaluation

Fixed eval split, identical for every checkpoint. Metrics per run:
execution accuracy (overall + easy/medium/hard/extra), valid read-only SQL
rate, schema hallucination rate, avg/p95 latency, peak VRAM, tokens/sec.

| Checkpoint | Exec acc % | Valid SQL % | Hallucination % | Avg latency ms | Peak VRAM GB |
|---|---|---|---|---|---|
| Base zero-shot | TBD (not yet measured) | TBD | TBD | TBD | TBD |
| Stage 1 SFT | TBD (not yet measured) | TBD | TBD | TBD | TBD |
| Stage 2 SFT+GRPO | TBD (not yet measured) | TBD | TBD | TBD | TBD |
| 4-bit export | TBD (not yet measured) | TBD | TBD | TBD | TBD |

## Safety guardrails

- The GRPO verifier executes candidate SQL only in a read-only SQLite
  connection (`mode=ro` URI + `PRAGMA query_only` + authorizer allowlist),
  behind an AST gate that rejects every non-SELECT statement, with a 2 s
  progress-handler timeout and a 1000-row cap (`src/verifier/`).
- The same verifier can validate SQL at serving time (`POST /validate`).
- Generated SQL is never executed by the serving app itself; consumers must
  apply their own sandboxing before executing model output anywhere.

## Known limitations / failure modes

- Spider-style questions only: single-database, SQLite dialect. No
  multi-turn context, no DML/DDL generation.
- Schema grounding is scope-aware but heuristic for exotic constructs
  (correlated subqueries referencing outer output aliases, `SELECT *`
  derived tables, table-valued functions).
- Execution comparison caps result sets at 1000 rows and compares floats at
  1e-4; gold queries returning more rows can false-match prefixes.
- GRPO uses Hugging Face generation (no vLLM) on T4 — correct but slow;
  expect rollouts, not throughput, to dominate wall-clock.
- Reasoning plans are templated summaries of gold SQL structure, not
  faithful traces of model computation.

## Intended use

On-prem / VPC Text-to-SQL over SQLite databases where schema DDL can be
provided in-prompt and generated SQL is executed inside the caller's own
sandbox. Not intended for direct execution against production databases
without the verifier gate in front.

## License

Code MIT. Base model weights under their respective upstream licenses;
Spider/BIRD data under their own licenses. Verify before redistribution.
