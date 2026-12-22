"""Prompt and target formatting shared by SFT, GRPO and evaluation.

One canonical text layout is used everywhere so inference always matches
training exactly. Responses are wrapped in ``<reasoning>`` / ``<sql>``
tags; the reasoning is a deterministic 1-2 line plan derived from the gold
SQL's AST (Spider ships no rationales), and can be disabled with
``include_reasoning=False`` for lower-latency direct-SQL output.
"""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are SQLPilot, a precise Text-to-SQL system for SQLite.\n"
    "Rules:\n"
    "- Use ONLY the tables and columns in the schema below. Never invent names.\n"
    "- Output a single SQLite SELECT query (CTEs are allowed).\n"
    "- Answer with exactly this format and nothing else:\n"
    "  <reasoning>one or two short lines describing the join/filter plan</reasoning>\n"
    "  <sql>SELECT ...;</sql>"
)


def clean_sql(sql: str) -> str:
    """Normalize gold SQL for targets: single statement, no trailing ``;``."""
    text = " ".join(sql.split()).strip()
    return text.rstrip(";").strip()


def build_user_prompt(question: str, ddl: str) -> str:
    return f"Schema:\n{ddl}\n\nQuestion: {question.strip()}"


def build_messages(question: str, ddl: str) -> list[dict[str, str]]:
    """Chat-style messages (system + user) for chat-template tokenizers."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, ddl)},
    ]


def build_prompt_text(question: str, ddl: str) -> str:
    """Plain-text prompt used for SFT/GRPO/eval so all stages match byte-for-byte."""
    return (
        f"### System\n{SYSTEM_PROMPT}\n"
        f"### Schema\n{ddl.strip()}\n"
        f"### Question\n{question.strip()}\n"
        f"### Response\n"
    )


def reasoning_from_sql(sql: str) -> str:
    """Derive a 1-2 line join/filter plan from the gold SQL's AST.

    This is a heuristic summary of structure (tables, joins, filters,
    grouping, ordering), not a model-generated rationale. It keeps SFT
    targets honest and fully reproducible.
    """
    try:
        import sqlglot
        from sqlglot import exp

        parsed = sqlglot.parse_one(clean_sql(sql), read="sqlite")
    except Exception:
        return "Write a single SELECT query answering the question from the given tables."
    if parsed is None:
        return "Write a single SELECT query answering the question from the given tables."

    tables = [t.name for t in parsed.find_all(exp.Table) if t.name]
    # De-duplicate, preserving order.
    seen: set[str] = set()
    unique_tables = [t for t in tables if not (t in seen or seen.add(t))]

    clauses: list[str] = []
    if len(unique_tables) > 1:
        clauses.append(f"Join {', '.join(unique_tables[:4])}")
    elif unique_tables:
        clauses.append(f"Query {unique_tables[0]}")
    if parsed.find(exp.Where):
        clauses.append("apply the WHERE filters")
    if parsed.find(exp.AggFunc):
        clauses.append("compute the requested aggregation")
    if parsed.find(exp.Group):
        clauses.append("group by the requested columns")
    if parsed.find(exp.Order):
        clauses.append("order as requested")
    if parsed.find(exp.Limit):
        clauses.append("limit the result count")
    if not clauses:
        clauses.append("select the requested columns")
    plan = "; ".join(clauses) + "."
    return plan[0].upper() + plan[1:]


def format_target(
    sql: str,
    include_reasoning: bool = True,
    reasoning: str | None = None,
) -> str:
    """Wrap gold SQL in the strict ``<sql>...</sql>`` response format."""
    cleaned = clean_sql(sql)
    if not include_reasoning:
        return f"<sql>{cleaned}</sql>"
    plan = (reasoning or reasoning_from_sql(cleaned)).strip()
    return f"<reasoning>{plan}</reasoning>\n<sql>{cleaned}</sql>"
