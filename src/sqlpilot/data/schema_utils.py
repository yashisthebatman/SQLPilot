"""Compact DDL serialization from a live SQLite database.

The prompt budget is ~900 tokens, so the serializer emits only what the
model needs to ground its SQL: the ``CREATE TABLE`` statements (which carry
column types, primary keys and foreign keys) plus one sample row per table
as a comment, so value formats (dates, codes, casing) are visible.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    declared_type: str
    is_pk: bool


def _connect_ro(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


def list_tables(db_path: str | Path) -> list[str]:
    """User tables in the database (SQLite internal tables excluded)."""
    with _connect_ro(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    return [row[0] for row in rows]


def table_columns(db_path: str | Path, table: str) -> list[ColumnInfo]:
    """Columns of one table via ``PRAGMA table_info``."""
    escaped = table.replace('"', '""')
    with _connect_ro(db_path) as conn:
        rows = conn.execute(f'PRAGMA table_info("{escaped}")').fetchall()
    # PRAGMA table_info columns: cid, name, type, notnull, dflt_value, pk
    return [
        ColumnInfo(name=row[1], declared_type=row[2] or "", is_pk=bool(row[5]))
        for row in rows
    ]


def load_schema(db_path: str | Path) -> dict[str, list[str]]:
    """Map of ``{table: [column, ...]}`` preserving the declared casing."""
    return {
        table: [c.name for c in table_columns(db_path, table)]
        for table in list_tables(db_path)
    }


def _clean_ddl(sql: str) -> str:
    return " ".join(sql.split()).strip()


def _sample_comment(conn: sqlite3.Connection, table: str, n_rows: int) -> str | None:
    escaped = table.replace('"', '""')
    try:
        cursor = conn.execute(f'SELECT * FROM "{escaped}" LIMIT ?', (n_rows,))
        columns = [d[0] for d in cursor.description or []]
        rows = cursor.fetchmany(n_rows)
    except sqlite3.Error:
        return None
    if not rows:
        return None
    parts: list[str] = []
    for row in rows:
        cells = []
        for value in row[:6]:  # cap width: samples are hints, not data dumps
            if isinstance(value, bytes):
                cells.append("<blob>")
            else:
                text = repr(value)
                cells.append(text if len(text) <= 32 else text[:29] + "...")
        parts.append(", ".join(f"{col}={cell}" for col, cell in zip(columns, row, strict=False)))
    return f"-- sample rows from {table}: " + " | ".join(parts)


def build_ddl(
    db_path: str | Path,
    sample_rows_per_table: int = 1,
    include_samples: bool = True,
) -> str:
    """Serialize a database schema as compact CREATE TABLE statements.

    Falls back to a generated ``CREATE TABLE`` when SQLite has no stored
    DDL for a table (e.g. virtual tables).
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    with _connect_ro(path) as conn:
        ddl_rows = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        lines: list[str] = []
        for table, ddl in ddl_rows:
            if ddl:
                lines.append(_clean_ddl(ddl).rstrip(";") + ";")
            else:
                cols = table_columns(path, table)
                col_defs = ", ".join(
                    f"{c.name} {c.declared_type}".strip() for c in cols
                )
                lines.append(f'CREATE TABLE "{table}" ({col_defs});')
            if include_samples and sample_rows_per_table > 0:
                comment = _sample_comment(conn, table, sample_rows_per_table)
                if comment:
                    lines.append(comment)
    return "\n".join(lines)
