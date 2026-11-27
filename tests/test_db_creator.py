"""Tests for the db_creator script."""

import sqlite3
import subprocess
import sys
from pathlib import Path

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.db_creator import create_database, import_csv_to_table


def test_import_single_csv(tmp_path: Path):
    csv_file = tmp_path / "patients.csv"
    csv_file.write_text("subject_id,gender,dob\n1001,M,1980-01-01\n1002,F,1975-05-12\n", encoding="utf-8")

    db_path = tmp_path / "test.db"
    with sqlite3.connect(db_path) as conn:
        rows_imported = import_csv_to_table(conn, csv_file, "patients")
        conn.commit()

    assert rows_imported == 2

    with sqlite3.connect(db_path) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        assert tables == ["patients"]

        rows = conn.execute("SELECT * FROM patients ORDER BY subject_id").fetchall()
        assert rows == [("1001", "M", "1980-01-01"), ("1002", "F", "1975-05-12")]


def test_create_database_multiple_csvs(tmp_path: Path):
    csv_dir = tmp_path / "csv_data"
    csv_dir.mkdir()

    (csv_dir / "ADMISSIONS.csv").write_text(
        "hadm_id,subject_id,admittime\n2001,1001,2020-01-01 10:00:00\n", encoding="utf-8"
    )
    (csv_dir / "DIAGNOSES_ICD.csv").write_text(
        "subject_id,hadm_id,icd9_code\n1001,2001,4019\n1001,2001,25000\n", encoding="utf-8"
    )

    db_path = tmp_path / "mimic.db"
    tables = create_database(db_path, csv_dir, verbose=False)

    assert set(tables) == {"ADMISSIONS", "DIAGNOSES_ICD"}

    with sqlite3.connect(db_path) as conn:
        db_tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert db_tables == {"ADMISSIONS", "DIAGNOSES_ICD"}

        adm_count = conn.execute("SELECT count(*) FROM ADMISSIONS").fetchone()[0]
        diag_count = conn.execute("SELECT count(*) FROM DIAGNOSES_ICD").fetchone()[0]
        assert adm_count == 1
        assert diag_count == 2


def test_special_characters_and_reserved_keywords(tmp_path: Path):
    csv_dir = tmp_path / "csv_special"
    csv_dir.mkdir()

    # Table and column names with spaces, dashes, SQLite reserved keywords
    (csv_dir / "order-history.csv").write_text(
        '"order","select","user name","note"\n101,A,Alice,"Contains, comma and ""quotes"""\n',
        encoding="utf-8-sig",
    )

    db_path = tmp_path / "special.db"
    tables = create_database(db_path, csv_dir, verbose=False)

    assert tables == ["order-history"]

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute('SELECT "order", "select", "user name", "note" FROM "order-history"').fetchall()
        assert rows == [("101", "A", "Alice", 'Contains, comma and "quotes"')]


def test_empty_and_header_only_csv(tmp_path: Path):
    csv_dir = tmp_path / "csv_empty"
    csv_dir.mkdir()

    (csv_dir / "empty.csv").write_text("", encoding="utf-8")
    (csv_dir / "header_only.csv").write_text("col1,col2\n", encoding="utf-8")

    db_path = tmp_path / "empty.db"
    create_database(db_path, csv_dir, verbose=False)

    with sqlite3.connect(db_path) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        assert "header_only" in tables
        rows = conn.execute("SELECT * FROM header_only").fetchall()
        assert rows == []


def test_cli_execution(tmp_path: Path):
    csv_dir = tmp_path / "csv_cli"
    csv_dir.mkdir()
    (csv_dir / "test.csv").write_text("x,y\n1,2\n3,4\n", encoding="utf-8")

    db_path = tmp_path / "cli.db"
    script = Path(__file__).resolve().parents[1] / "scripts" / "db_creator.py"

    result = subprocess.run(
        [sys.executable, str(script), str(db_path), str(csv_dir)],
        capture_output=True,
        text=True,
        check=True,
    )

    assert str(csv_dir / "test.csv") in result.stdout
    assert db_path.exists()

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM test").fetchall()
        assert rows == [("1", "2"), ("3", "4")]
