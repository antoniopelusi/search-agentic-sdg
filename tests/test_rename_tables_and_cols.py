"""Tests for the rename_tables_and_cols script."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.rename_tables_and_cols import rename_tables_and_columns
from search.experiments.datasets import positional_mapping


def test_rename_tables_and_columns_in_place(tmp_path: Path):
    db_path = tmp_path / "test.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE users (id INTEGER, name TEXT, email TEXT)")
        conn.execute("CREATE TABLE orders (order_id INTEGER, user_id INTEGER, amount REAL)")
        conn.execute("INSERT INTO users VALUES (1, 'Alice', 'alice@example.com')")
        conn.execute("INSERT INTO orders VALUES (100, 1, 49.99)")

    orig_copy = tmp_path / "orig.db"
    import shutil

    shutil.copy2(db_path, orig_copy)

    mapping = rename_tables_and_columns(db_path, verbose=False)

    assert mapping["tables"] == {"users": "T0", "orders": "T1"}
    assert mapping["columns"]["users"] == {"id": "C0", "name": "C1", "email": "C2"}
    assert mapping["columns"]["orders"] == {"order_id": "C0", "user_id": "C1", "amount": "C2"}

    # Verify compatibility with datasets.positional_mapping
    pos_map = positional_mapping(orig_copy, db_path)
    assert pos_map == mapping

    with sqlite3.connect(db_path) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY rowid").fetchall()]
        assert tables == ["T0", "T1"]

        user_rows = conn.execute("SELECT C0, C1, C2 FROM T0").fetchall()
        assert user_rows == [(1, "Alice", "alice@example.com")]

        order_rows = conn.execute("SELECT C0, C1, C2 FROM T1").fetchall()
        assert order_rows == [(100, 1, 49.99)]


def test_rename_with_output_path(tmp_path: Path):
    source_db = tmp_path / "source.db"
    target_db = tmp_path / "target.db"

    with sqlite3.connect(source_db) as conn:
        conn.execute("CREATE TABLE products (sku TEXT, price REAL)")
        conn.execute("INSERT INTO products VALUES ('ABC', 9.99)")

    rename_tables_and_columns(source_db, output_path=target_db, verbose=False)

    # Source should remain unchanged
    with sqlite3.connect(source_db) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        assert tables == ["products"]

    # Target should be renamed
    with sqlite3.connect(target_db) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        assert tables == ["T0"]
        rows = conn.execute("SELECT C0, C1 FROM T0").fetchall()
        assert rows == [("ABC", 9.99)]


def test_rename_with_backup(tmp_path: Path):
    db_path = tmp_path / "backup_test.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE demo (a INT)")
        conn.execute("INSERT INTO demo VALUES (42)")

    rename_tables_and_columns(db_path, backup=True, verbose=False)

    bak_path = tmp_path / "backup_test.db.bak"
    assert bak_path.exists()

    with sqlite3.connect(bak_path) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        assert tables == ["demo"]


def test_collision_handling(tmp_path: Path):
    # Tests that existing tables named T0, T1 or columns named C0, C1 don't cause rename collision errors
    db_path = tmp_path / "collision.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE T1 (C1 TEXT, C0 TEXT)")
        conn.execute("CREATE TABLE T0 (x TEXT, y TEXT)")
        conn.execute("INSERT INTO T1 VALUES ('v1', 'v0')")
        conn.execute("INSERT INTO T0 VALUES ('a', 'b')")

    mapping = rename_tables_and_columns(db_path, verbose=False)

    assert mapping["tables"] == {"T1": "T0", "T0": "T1"}
    assert mapping["columns"]["T1"] == {"C1": "C0", "C0": "C1"}
    assert mapping["columns"]["T0"] == {"x": "C0", "y": "C1"}

    with sqlite3.connect(db_path) as conn:
        t0_rows = conn.execute("SELECT C0, C1 FROM T0").fetchall()
        assert t0_rows == [("v1", "v0")]
        t1_rows = conn.execute("SELECT C0, C1 FROM T1").fetchall()
        assert t1_rows == [("a", "b")]


def test_cli_execution(tmp_path: Path):
    db_path = tmp_path / "cli.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE accounts (acc_id INT, balance REAL)")
        conn.execute("INSERT INTO accounts VALUES (1, 100.50)")

    mapping_file = tmp_path / "mapping.json"
    script = Path(__file__).resolve().parents[1] / "scripts" / "rename_tables_and_cols.py"

    result = subprocess.run(
        [sys.executable, str(script), str(db_path), "--mapping-file", str(mapping_file)],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "Renamed table #0 -> T0" in result.stdout
    assert "Renamed column #0 -> C0" in result.stdout
    assert mapping_file.exists()

    mapping_data = json.loads(mapping_file.read_text(encoding="utf-8"))
    assert mapping_data["tables"] == {"accounts": "T0"}
    assert mapping_data["columns"]["accounts"] == {"acc_id": "C0", "balance": "C1"}
