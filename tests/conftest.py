"""Shared fixtures: a tiny two-database SQLite world for verifier tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest


def make_db(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE users (
                user_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                country TEXT
            );
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(user_id),
                amount REAL,
                status TEXT
            );
            CREATE TABLE empty_notes (note_id INTEGER PRIMARY KEY, body TEXT);
            """
        )
        conn.executemany(
            "INSERT INTO users VALUES (?, ?, ?)",
            [(1, "Ada", "UK"), (2, "Ben", "US"), (3, "Cid", "UK")],
        )
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?)",
            [
                (10, 1, 19.99, "paid"),
                (11, 1, 0.01, "paid"),
                (12, 2, 20.0, "pending"),
                (13, 3, 5.5, "paid"),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return path


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return make_db(tmp_path / "shop" / "shop.sqlite")


@pytest.fixture()
def schema(db_path: Path) -> dict[str, list[str]]:
    from sqlpilot.data.schema_utils import load_schema

    return load_schema(db_path)
