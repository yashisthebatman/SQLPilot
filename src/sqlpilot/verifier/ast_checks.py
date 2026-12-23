"""sqlglot AST safety and schema-grounding checks for generated SQL.

Two jobs:
  * ``is_readonly`` -- deny anything that is not a single SELECT-shaped
    statement. Deny-by-default: sqlglot parses unrecognized statements
    (``VACUUM``, ``REPLACE INTO``, ``EXPLAIN``...) as ``exp.Command``,
    and those are rejected rather than trusted.
  * ``validate_against_schema`` -- every referenced table/column must exist
    in the database schema. Aliases, CTEs, FROM-subqueries and SELECT
    output aliases (``ORDER BY`` on an alias) are resolved so legitimate
    queries are not flagged.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

# sqlglot warns loudly on Command fallbacks; we classify those ourselves.
logging.getLogger("sqlglot").setLevel(logging.ERROR)

def _existing_types(names: tuple[str, ...]) -> tuple[type, ...]:
    """Resolve sqlglot expression classes by name, skipping ones this
    sqlglot version doesn't have yet (e.g. ``exp.Attach`` is absent in older
    releases — referencing it directly crashes at import time, which is
    exactly the Kaggle failure this guards against). Missing classes are
    safe to skip: unrecognized statements fall back to ``exp.Command``,
    which is never in the read-only allowlist."""
    resolved = []
    for name in names:
        cls = getattr(exp, name, None)
        if isinstance(cls, type):
            resolved.append(cls)
    return tuple(resolved)


READONLY_STATEMENT_TYPES = _existing_types(
    ("Select", "Union", "Intersect", "Except", "Values")
)

BLOCKED_NODE_TYPES = _existing_types(
    (
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Create",
        "Alter",
        "TruncateTable",
        "Pragma",
        "Attach",
        "Detach",
        "Transaction",
        "Analyze",
        "Cache",
        "Command",
        "Schema",
        "LoadData",
        "Merge",
    )
)

SQLITE_ROWID_ALIASES = {"rowid", "_rowid_", "oid"}


@dataclass(frozen=True)
class ParseResult:
    ok: bool
    statements: tuple[exp.Expression, ...] = ()
    error: str | None = None

    @property
    def statement(self) -> exp.Expression | None:
        return self.statements[0] if len(self.statements) == 1 else None


@dataclass(frozen=True)
class SchemaCheckResult:
    ok: bool
    hallucinated_tables: tuple[str, ...] = ()
    hallucinated_columns: tuple[str, ...] = ()

    @property
    def invalid_identifier_count(self) -> int:
        return len(self.hallucinated_tables) + len(self.hallucinated_columns)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_ok": self.ok,
            "hallucinated_tables": list(self.hallucinated_tables),
            "hallucinated_columns": list(self.hallucinated_columns),
            "invalid_identifier_count": self.invalid_identifier_count,
        }


def parse_sql(sql: str) -> ParseResult:
    """Parse SQL with the SQLite dialect; never raises."""
    if not sql or not sql.strip():
        return ParseResult(ok=False, error="empty SQL")
    try:
        statements = tuple(
            stmt for stmt in sqlglot.parse(sql, read="sqlite") if stmt is not None
        )
    except Exception as exc:  # sqlglot raises ParseError subclasses
        return ParseResult(ok=False, error=f"syntax error: {exc}")
    if not statements:
        return ParseResult(ok=False, error="empty SQL")
    return ParseResult(ok=True, statements=statements)


def is_readonly(parsed: ParseResult) -> bool:
    """True iff exactly one SELECT-shaped statement with no blocked nodes."""
    if not parsed.ok or parsed.statement is None:
        return False
    statement = parsed.statement
    if not isinstance(statement, READONLY_STATEMENT_TYPES):
        return False
    return all(statement.find(blocker) is None for blocker in BLOCKED_NODE_TYPES)


def load_schema_lower(db_path: str | Path) -> dict[str, set[str]]:
    """``{table_lower: {column_lower, ...}}`` from a live SQLite database."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    schema: dict[str, set[str]] = {}
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for (table,) in tables:
            escaped = table.replace('"', '""')
            cols = conn.execute(f'PRAGMA table_info("{escaped}")').fetchall()
            schema[table.lower()] = {row[1].lower() for row in cols}
    finally:
        conn.close()
    return schema


def _output_column_names(select: exp.Expression | None) -> set[str]:
    """Names a SELECT exposes: aliases where present, else column names."""
    if select is None:
        return set()
    if isinstance(select, (exp.Union, exp.Intersect, exp.Except)):
        return _output_column_names(select.this)  # leftmost branch defines names
    names: set[str] = set()
    for projection in select.expressions:
        alias = projection.args.get("alias")
        if alias:
            names.add(alias.name.lower())
        elif isinstance(projection, exp.Column):
            names.add(projection.name.lower())
        elif isinstance(projection, exp.Star):
            names.add("*")
    return names


def _cte_outputs(cte: exp.CTE) -> set[str]:
    alias_node = cte.args.get("alias")
    if alias_node is not None:
        # sqlglot stores explicit column lists under args["columns"].
        explicit = alias_node.args.get("columns") or alias_node.expressions
        if explicit:
            return {expr.name.lower() for expr in explicit if expr.name}
    return _output_column_names(cte.this)


def _projection_aliases(select: exp.Expression) -> set[str]:
    """Explicit ``AS`` aliases of a SELECT's projections (for ORDER BY <alias>)."""
    if isinstance(select, (exp.Union, exp.Intersect, exp.Except)):
        return _projection_aliases(select.this)
    names: set[str] = set()
    for projection in select.expressions:
        alias = projection.args.get("alias")
        if alias and alias.name:
            names.add(alias.name.lower())
    return names


def _parent_map(root: exp.Expression) -> dict[int, exp.Expression | None]:
    parents: dict[int, exp.Expression | None] = {id(root): None}
    stack = [root]
    while stack:
        node = stack.pop()
        for value in node.args.values():
            children = value if isinstance(value, list) else [value]
            for child in children:
                if isinstance(child, exp.Expression):
                    parents[id(child)] = node
                    stack.append(child)
    return parents


def _all_nodes(root: exp.Expression) -> list[exp.Expression]:
    nodes: list[exp.Expression] = []
    stack = [root]
    while stack:
        node = stack.pop()
        nodes.append(node)
        for value in node.args.values():
            children = value if isinstance(value, list) else [value]
            for child in children:
                if isinstance(child, exp.Expression):
                    stack.append(child)
    return nodes


def _nearest_select(
    node: exp.Expression | None, parents: dict[int, exp.Expression | None]
) -> exp.Expression | None:
    current: exp.Expression | None = node
    while current is not None:
        if isinstance(current, exp.Select):
            return current
        current = parents.get(id(current))
    return None


def _depth(node: exp.Expression, parents: dict[int, exp.Expression | None]) -> int:
    depth = 0
    current = parents.get(id(node))
    while current is not None:
        depth += 1
        current = parents.get(id(current))
    return depth


def validate_against_schema(
    parsed: ParseResult,
    schema: dict[str, Any],
) -> SchemaCheckResult:
    """Flag every table/column identifier that does not exist in ``schema``.

    Validation is scope-aware: each SELECT (including CTE bodies and
    subqueries) is checked against the tables visible at that level, with
    outer scopes inherited for correlated references. That matters because
    a hallucinated column inside a CTE body must not be laundered by the
    CTE's own output list. Qualified names resolve through table aliases;
    names qualified by a CTE/subquery alias are checked against that
    derived table's outputs (skipped for ``SELECT *``); unqualified names
    must exist in a visible table, a visible derived table, or be a SELECT
    output alias (for ``ORDER BY <alias>``). Comparison is case-insensitive,
    matching SQLite semantics.
    """
    if not parsed.ok or parsed.statement is None:
        return SchemaCheckResult(ok=False)
    # Accept both {table: [cols]} (data.load_schema) and the lower-set form.
    schema = {
        table.lower(): {str(col).lower() for col in cols} for table, cols in schema.items()
    }
    statement = parsed.statement
    parents = _parent_map(statement)
    nodes = _all_nodes(statement)
    units = [n for n in nodes if isinstance(n, exp.Select)]
    units.sort(key=lambda n: _depth(n, parents))  # outer scopes first

    # Per-unit computed visibility, filled in outer-to-inner order.
    unit_aliases: dict[int, dict[str, str]] = {}
    unit_derived: dict[int, dict[str, set[str]]] = {}
    # Schema columns of real tables visible at each unit (inherited by
    # nested units for correlated references). Derived-table outputs are
    # deliberately NOT inherited through this pool: a CTE body must not
    # see its own output list, or hallucinated columns launder themselves.
    unit_table_pool: dict[int, set[str]] = {}

    hallucinated_tables: list[str] = []
    hallucinated_columns: list[str] = []

    def flag_table(label: str) -> None:
        if label not in hallucinated_tables:
            hallucinated_tables.append(label)

    def flag_column(label: str) -> None:
        if label not in hallucinated_columns:
            hallucinated_columns.append(label)

    for unit in units:
        parent_unit = _nearest_select(parents.get(id(unit)), parents)

        aliases: dict[str, str] = (
            dict(unit_aliases.get(id(parent_unit), {})) if parent_unit else {}
        )
        derived: dict[str, set[str]] = (
            dict(unit_derived.get(id(parent_unit), {})) if parent_unit else {}
        )
        table_pool: set[str] = (
            set(unit_table_pool.get(id(parent_unit), set())) if parent_unit else set()
        )

        # Ancestor CTEs are visible inside their own bodies (needed for
        # WITH RECURSIVE self-references).
        ancestor = parents.get(id(unit))
        while ancestor is not None:
            if isinstance(ancestor, exp.CTE) and ancestor.alias:
                derived.setdefault(ancestor.alias.lower(), _cte_outputs(ancestor))
            ancestor = parents.get(id(ancestor))

        # CTEs defined on this unit are visible to this unit.
        # (sqlglot >= 29 stores them under "with_", older under "with".)
        with_node = unit.args.get("with_") or unit.args.get("with")
        if with_node is not None:
            for cte in with_node.expressions:
                if isinstance(cte, exp.CTE) and cte.alias:
                    derived[cte.alias.lower()] = _cte_outputs(cte)

        local_tables = [
            n for n in nodes
            if isinstance(n, exp.Table) and _nearest_select(n, parents) is unit
        ]
        for table in local_tables:
            if not table.name:
                continue
            name_lower = table.name.lower()
            if name_lower not in schema and name_lower not in derived:
                flag_table(name_lower)
            aliases[name_lower] = name_lower
            if table.alias:
                aliases[table.alias.lower()] = name_lower

        # FROM-subqueries at this level contribute derived tables.
        for node in nodes:
            if (
                isinstance(node, exp.Subquery)
                and node.alias
                and _nearest_select(node, parents) is unit
            ):
                derived[node.alias.lower()] = _output_column_names(node.this)

        referenced_derived_outputs: set[str] = set()
        star_derived_visible = False
        for table in local_tables:
            if not table.name:
                continue
            resolved = aliases.get(table.name.lower(), table.name.lower())
            if resolved in schema:
                table_pool |= schema[resolved]
            elif resolved in derived:
                # Only derived tables this level actually FROM-references
                # contribute unqualified columns (or star leniency).
                outputs = derived[resolved]
                referenced_derived_outputs |= outputs
                star_derived_visible = star_derived_visible or "*" in outputs
        pool = table_pool | {c for c in referenced_derived_outputs if c != "*"}
        pool |= _projection_aliases(unit)

        unit_aliases[id(unit)] = aliases
        unit_derived[id(unit)] = derived
        unit_table_pool[id(unit)] = table_pool

        for column in nodes:
            if not isinstance(column, exp.Column) or _nearest_select(column, parents) is not unit:
                continue
            col_name = column.name.lower()
            if not col_name or col_name in SQLITE_ROWID_ALIASES:
                continue
            qualifier = (column.table or "").lower()
            if not qualifier:
                if col_name in pool or star_derived_visible:
                    continue
                flag_column(col_name)
                continue
            resolved = aliases.get(qualifier, qualifier)
            if resolved in derived:
                outputs = derived[resolved]
                if "*" not in outputs and col_name not in outputs:
                    flag_column(f"{qualifier}.{col_name}")
            elif resolved in schema:
                if col_name not in schema[resolved]:
                    flag_column(f"{qualifier}.{col_name}")
            else:
                flag_column(f"{qualifier}.{col_name}")

    return SchemaCheckResult(
        ok=not hallucinated_tables and not hallucinated_columns,
        hallucinated_tables=tuple(hallucinated_tables),
        hallucinated_columns=tuple(hallucinated_columns),
    )
