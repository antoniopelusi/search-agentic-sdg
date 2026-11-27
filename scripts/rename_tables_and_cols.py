#!/usr/bin/env python3
"""
Obfuscate table and column names in a SQLite database.

Python equivalent of scripts/rename_tables_and_cols.sh.
Renames all user-created tables to T0, T1, T2, ... (in sqlite_master rowid order)
and their columns to C0, C1, C2, ... (in column definition order).
Uses a two-pass rename strategy with temporary identifiers to prevent collisions.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any


def _quote_identifier(name: str) -> str:
    """Escape and double-quote a SQLite identifier (table or column name)."""
    return '"' + name.replace('"', '""') + '"'


def rename_tables_and_columns(
    db_path: Path | str,
    output_path: Path | str | None = None,
    backup: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Rename all user tables to T0, T1, ... and columns to C0, C1, ... in a SQLite database.

    Args:
        db_path: Path to the SQLite database.
        output_path: Optional path for the modified database. If None, modifies in-place.
        backup: If True and modifying in-place, creates a .bak backup file.
        verbose: If True, prints renaming progress.

    Returns:
        Mapping dict: {"tables": {old: new}, "columns": {old_table: {old_col: new_col}}}
    """
    source_db = Path(db_path)
    if not source_db.is_file():
        raise FileNotFoundError(f"Database file not found: {source_db}")

    target_db = Path(output_path) if output_path else source_db

    if output_path:
        target_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_db, target_db)
    elif backup:
        backup_path = source_db.with_suffix(source_db.suffix + ".bak")
        shutil.copy2(source_db, backup_path)
        if verbose:
            print(f"Backup created at {backup_path}")

    mapping: dict[str, Any] = {"tables": {}, "columns": {}}

    with sqlite3.connect(target_db) as conn:
        if verbose:
            sqlite_version = conn.execute("SELECT sqlite_version()").fetchone()[0]
            print(f"Using SQLite version: {sqlite_version}")

        # Fetch all user tables in rowid order (matching sqlite_master rowid ordering in bash script)
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        )
        tables = [row[0] for row in cursor.fetchall()]

        if not tables:
            if verbose:
                print(f"No user tables found in {target_db}.")
            return mapping

        # Table Pass 1: Rename tables to temporary names to avoid collisions
        temp_tables: list[tuple[str, str]] = []  # (old_name, temp_name)
        for i, old_name in enumerate(tables):
            temp_name = f"__tmp_table_{i}"
            conn.execute(
                f"ALTER TABLE {_quote_identifier(old_name)} RENAME TO {_quote_identifier(temp_name)}"
            )
            temp_tables.append((old_name, temp_name))

        # Table Pass 2: Rename temporary tables to T0, T1, ... and rename their columns
        for t_idx, (old_table, temp_table) in enumerate(temp_tables):
            new_table = f"T{t_idx}"
            conn.execute(
                f"ALTER TABLE {_quote_identifier(temp_table)} RENAME TO {_quote_identifier(new_table)}"
            )
            mapping["tables"][old_table] = new_table
            mapping["columns"][old_table] = {}

            if verbose:
                print(f"Renamed table #{t_idx} -> {new_table}")

            # Fetch columns in definition order
            col_cursor = conn.execute(
                f"SELECT name FROM pragma_table_info({_quote_identifier(new_table)}) ORDER BY cid"
            )
            columns = [row[0] for row in col_cursor.fetchall()]

            # Column Pass 1: Rename columns to temporary names
            temp_columns: list[tuple[str, str]] = []  # (old_col, temp_col)
            for c_idx, old_col in enumerate(columns):
                temp_col = f"__tmp_col_{c_idx}"
                conn.execute(
                    f"ALTER TABLE {_quote_identifier(new_table)} RENAME COLUMN "
                    f"{_quote_identifier(old_col)} TO {_quote_identifier(temp_col)}"
                )
                temp_columns.append((old_col, temp_col))

            # Column Pass 2: Rename temporary columns to C0, C1, ...
            for c_idx, (old_col, temp_col) in enumerate(temp_columns):
                new_col = f"C{c_idx}"
                conn.execute(
                    f"ALTER TABLE {_quote_identifier(new_table)} RENAME COLUMN "
                    f"{_quote_identifier(temp_col)} TO {_quote_identifier(new_col)}"
                )
                mapping["columns"][old_table][old_col] = new_col

                if verbose:
                    print(f"  └── Renamed column #{c_idx} -> {new_col}")

        conn.commit()

    if verbose:
        print(f"Done! Renamed {len(tables)} tables and all their columns.")

    return mapping


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Obfuscate table and column names in a SQLite database (T0, T1... and C0, C1...)."
    )
    parser.add_argument("db_file", type=Path, help="Path to SQLite database file")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output database path (default: modify in-place)",
    )
    parser.add_argument(
        "--backup",
        "-b",
        action="store_true",
        help="Create a .bak backup file before modifying in-place",
    )
    parser.add_argument(
        "--mapping-file",
        "-m",
        type=Path,
        default=None,
        help="Optional path to save the JSON name mapping",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress output messages",
    )

    args = parser.parse_args()

    mapping = rename_tables_and_columns(
        db_path=args.db_file,
        output_path=args.output,
        backup=args.backup,
        verbose=not args.quiet,
    )

    if args.mapping_file:
        args.mapping_file.write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
