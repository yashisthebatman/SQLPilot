"""Render a Markdown benchmark table from eval summary JSON files.

Compares whatever checkpoints have been evaluated (base / SFT / GRPO /
quantised export) -- all scored on the identical eval split by
``eval_sql.py``. Missing runs simply do not appear; missing fields render
as an em dash rather than a fabricated number.

Usage:
    python -m sqlpilot.evaluation.compare_runs \
        --run base:eval_outputs/base_summary.json \
        --run sft:eval_outputs/sft_summary.json \
        --run grpo:eval_outputs/grpo_summary.json \
        --output eval_outputs/benchmark_table.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

_COLUMNS = [
    ("Run", lambda name, s: name),
    ("n", lambda _n, s: _fmt(s.get("n"))),
    ("Exec accuracy %", lambda _n, s: _fmt(s.get("execution_accuracy_pct"))),
    ("Valid SQL %", lambda _n, s: _fmt(s.get("valid_sql_rate_pct"))),
    ("Hallucination %", lambda _n, s: _fmt(s.get("hallucination_rate_pct"))),
    ("Avg latency ms", lambda _n, s: _fmt(s.get("avg_latency_ms"))),
    ("p95 latency ms", lambda _n, s: _fmt(s.get("p95_latency_ms"))),
    ("Peak VRAM GB", lambda _n, s: _fmt(s.get("peak_vram_gb"))),
    ("Tokens/sec", lambda _n, s: _fmt(s.get("tokens_per_sec"))),
]


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def load_summary(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Summary {path} is not a JSON object")
    return data


def render_table(runs: list[tuple[str, dict[str, Any]]]) -> str:
    """Markdown table for (run_name, summary) pairs."""
    header = "| " + " | ".join(title for title, _ in _COLUMNS) + " |"
    separator = "| " + " | ".join("---" for _ in _COLUMNS) + " |"
    lines = [
        "## Benchmark (identical eval split for every run)",
        "",
        header,
        separator,
    ]
    for name, summary in runs:
        cells = [fmt(name, summary) for _, fmt in _COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "_Latency is batch-amortized per query. VRAM is measured peak "
        "(`torch.cuda.max_memory_allocated`). A run that has not been "
        "executed is absent from this table — no placeholder numbers._"
    )
    return "\n".join(lines) + "\n"


def parse_run_arg(value: str) -> tuple[str, Path]:
    if ":" not in value:
        raise argparse.ArgumentTypeError(
            f"--run must be NAME:PATH, got {value!r}"
        )
    name, _, path = value.partition(":")
    return name.strip(), Path(path.strip())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        type=parse_run_arg,
        metavar="NAME:PATH",
        help="Eval summary JSON for a checkpoint (repeatable)",
    )
    parser.add_argument(
        "--output", default=None, help="Write table to this .md file (default: stdout)"
    )
    args = parser.parse_args(argv)

    runs: list[tuple[str, dict[str, Any]]] = []
    for name, path in args.run:
        if not path.exists():
            raise SystemExit(f"Summary not found for run {name!r}: {path}")
        runs.append((name, load_summary(path)))
    table = render_table(runs)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table, encoding="utf-8")
        print(f"Wrote {out}")
    else:
        print(table)


if __name__ == "__main__":
    main()
