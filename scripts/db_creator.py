#!/usr/bin/env python3
"""
Create a SQLite database from a directory of CSV files.

Python equivalent of scripts/db-creator.sh.
Each CSV file in the specified directory is imported as a separate table,
named after the file stem (e.g., ADMISSIONS.csv -> table ADMISSIONS).
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path


def _quote_identifier(name: str) -> str:
    """Escape and double-quote a SQLite table or column identifier."""
    return '"' + name.replace('"', '""') + '"'


def import_csv_to_table(
    conn: sqlite3.Connection,
    csv_path: Path,
    table_name: str,
    batch_size: int = 50_000,
) -> int:
    """
    Import a single CSV file into the SQLite database.

    Returns the number of rows imported.
    """
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            # Empty file: create an empty table with a dummy column or skip
            return 0

        if not header:
            return 0

        # Create table with all columns as TEXT (matches SQLite .import --csv behavior)
        cols_sql = ", ".join(f"{_quote_identifier(col)} TEXT" for col in header)
        quoted_table = _quote_identifier(table_name)
        conn.execute(f"DROP TABLE IF EXISTS {quoted_table}")
        conn.execute(f"CREATE TABLE {quoted_table} ({cols_sql})")

        placeholders = ", ".join("?" for _ in header)
        insert_sql = f"INSERT INTO {quoted_table} VALUES ({placeholders})"

        total_rows = 0
        batch: list[list[str]] = []
        expected_cols = len(header)

        for row in reader:
            # Normalize row length to match header if ragged
            if len(row) < expected_cols:
                row.extend([""] * (expected_cols - len(row)))
            elif len(row) > expected_cols:
                row = row[:expected_cols]

            batch.append(row)
            if len(batch) >= batch_size:
                conn.executemany(insert_sql, batch)
                total_rows += len(batch)
                batch.clear()

        if batch:
            conn.executemany(insert_sql, batch)
            total_rows += len(batch)

        return total_rows


def create_database(
    db_path: Path | str,
    csv_dir: Path | str,
    pattern: str = "*.csv",
    overwrite: bool = True,
    batch_size: int = 50_000,
    verbose: bool = True,
) -> list[str]:
    """
    Create a SQLite database from all matching CSV files in csv_dir.

    Args:
        db_path: Path to the target SQLite database file.
        csv_dir: Directory containing CSV files.
        pattern: Glob pattern to find CSV files.
        overwrite: If True, removes any existing database file first.
        batch_size: Number of rows per batch insert.
        verbose: If True, prints each CSV file being processed.

    Returns:
        List of created table names.
    """
    db = Path(db_path)
    source_dir = Path(csv_dir)

    if not source_dir.is_dir():
        raise NotADirectoryError(f"CSV directory not found: {source_dir}")

    csv_files = sorted(source_dir.glob(pattern))
    if not csv_files and verbose:
        print(f"Warning: No files matching '{pattern}' found in {source_dir}", file=sys.stderr)

    if overwrite and db.exists():
        db.unlink()

    db.parent.mkdir(parents=True, exist_ok=True)

    created_tables: list[str] = []
    with sqlite3.connect(db) as conn:
        # Performance optimizations for bulk imports
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA journal_mode = MEMORY")

        for csv_file in csv_files:
            if verbose:
                print(str(csv_file))

            table_name = csv_file.stem
            import_csv_to_table(conn, csv_file, table_name, batch_size=batch_size)
            created_tables.append(table_name)

        conn.commit()

    return created_tables


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a SQLite database by importing all CSV files in a directory."
    )
    parser.add_argument("db", type=Path, help="Path to the output SQLite database file")
    parser.add_argument("csv_dir", type=Path, help="Directory containing CSV files")
    parser.add_argument(
        "--pattern",
        "-p",
        default="*.csv",
        help="Glob pattern for CSV files (default: *.csv)",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Do not delete existing database file before importing",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=50_000,
        help="Batch size for SQL inserts (default: 50000)",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress output messages",
    )

    args = parser.parse_args()

    create_database(
        db_path=args.db,
        csv_dir=args.csv_dir,
        pattern=args.pattern,
        overwrite=not args.no_overwrite,
        batch_size=args.batch_size,
        verbose=not args.quiet,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
