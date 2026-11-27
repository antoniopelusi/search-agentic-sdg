"""
Dataset registry for the experiments.

``experiments/datasets.json`` lists the datasets.  A dataset is *available* only if its path exists
(directly or through the environment variable named in ``path_env``), so the harness can run on
whatever data the machine is allowed to hold (MIMIC-III in particular is under a data-use agreement).
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_REGISTRY = Path(__file__).resolve().parents[3] / "experiments" / "datasets.json"


@dataclass(frozen=True)
class DatasetSpec:
    """One dataset of the evaluation (see ``paper/experiment_plan.md`` section 2)."""

    id: str
    description: str
    generation_prompt: str
    path: Path | None
    primary_table: str
    experiments: tuple[str, ...] = ("E1", "E2", "E3", "E4", "E5", "E6")
    obfuscate_of: str | None = None
    reference: dict[str, Any] | None = None
    notes: str = ""
    task: dict[str, Any] | None = None
    split: dict[str, Any] | None = None
    sequence: dict[str, str] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.path is not None and self.path.exists()

    @property
    def reference_status(self) -> str:
        return (self.reference or {}).get("status", "none")


def load_registry(path: Path | None = None) -> dict[str, DatasetSpec]:
    """Load ``datasets.json``; relative paths are resolved against the repository root."""
    registry_path = Path(path) if path else DEFAULT_REGISTRY
    root = registry_path.parent.parent
    raw = json.loads(registry_path.read_text(encoding="utf-8"))
    specs: dict[str, DatasetSpec] = {}
    for entry in raw["datasets"]:
        env_name = entry.get("path_env")
        chosen = (os.environ.get(env_name, "") if env_name else "") or entry.get("path")
        resolved = None
        if chosen:
            resolved = Path(chosen) if Path(chosen).is_absolute() else root / chosen

        reference = None
        if entry.get("reference"):
            ref_path = registry_path.parent / entry["reference"]
            reference = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else None
        notes = ""
        if entry.get("notes"):
            notes_path = root / entry["notes"]
            notes = notes_path.read_text(encoding="utf-8", errors="replace") if notes_path.exists() else ""

        specs[entry["id"]] = DatasetSpec(
            id=entry["id"],
            description=entry["description"],
            generation_prompt=entry["generation_prompt"],
            path=resolved,
            primary_table=entry["primary_table"],
            experiments=tuple(entry.get("experiments", ("E1", "E2", "E3", "E4", "E5", "E6"))),
            obfuscate_of=entry.get("obfuscate_of"),
            reference=reference,
            notes=notes,
            task=entry.get("task"),
            split=entry.get("split"),
            sequence=entry.get("sequence"),
        )
    # An obfuscated dataset either has a pre-built file of its own (mapped to its parent by position) or, without one,
    # is derived from its parent's file at preparation time.
    for spec_id, spec in list(specs.items()):
        if spec.obfuscate_of:
            parent = specs.get(spec.obfuscate_of)
            parent_path = parent.path if parent else None
            has_own_file = spec.path is not None and spec.path.exists()
            specs[spec_id] = DatasetSpec(
                **{
                    **spec.__dict__,
                    "path": spec.path if has_own_file else parent_path,
                    "reference": spec.reference or (parent.reference if parent else None),
                    "extra": {**spec.extra, "parent_path": parent_path} if has_own_file else spec.extra,
                }
            )
    return specs


# ---------------------------------------------------------------------------
# Loading and splitting
# ---------------------------------------------------------------------------


def coerce_numeric(df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """Convert text columns that are (almost) entirely numeric to numbers (SQLite imports are often all-TEXT)."""
    out = df.copy()
    for column in out.columns:
        if pd.api.types.is_numeric_dtype(out[column]):
            continue
        present = out[column].notna().sum()
        converted = pd.to_numeric(out[column], errors="coerce")
        if present and converted.notna().sum() >= threshold * present:
            out[column] = converted
    return out


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def read_raw_table(db_path: Path, table: str) -> pd.DataFrame:
    """Read one table exactly as stored (read-only connection)."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
        return pd.read_sql_query(f"SELECT * FROM {_quote(table)}", con)


def read_table(db_path: Path, table: str) -> pd.DataFrame:
    """Read one table and coerce numeric-looking columns."""
    return coerce_numeric(read_raw_table(db_path, table))


def list_sqlite_tables(db_path: Path) -> list[str]:
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
        return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]


def schema_text(db_path: Path, sample_rows: int = 0) -> str:
    """Plain-text schema of every table, optionally with ``sample_rows`` example rows (for the single-shot baselines)."""
    parts: list[str] = []
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
        for table in list_sqlite_tables(db_path):
            columns = con.execute(f"PRAGMA table_info({_quote(table)})").fetchall()
            parts.append(f"TABLE {table} ({', '.join(f'{c[1]} {c[2]}' for c in columns)})")
            if sample_rows:
                rows = con.execute(f"SELECT * FROM {_quote(table)} LIMIT {int(sample_rows)}").fetchall()
                parts.extend("  " + json.dumps(list(r), default=str) for r in rows)
    return "\n".join(parts)


@dataclass
class DataBundle:
    """Everything one cell needs: the DB shown to the pipeline and the real train/holdout frames."""

    spec: DatasetSpec
    pipeline_db: Path
    train: pd.DataFrame
    holdout: pd.DataFrame | None
    reference: dict[str, Any] | None
    obfuscation: dict[str, Any] | None = None


def _none_if_nan(value: Any) -> Any:
    return None if pd.isna(value) else value


def clone_sqlite(src: Path, dst: Path) -> None:
    """
    Copy a SQLite file.  On macOS the copy-on-write clone (``cp -c``) is tried first, because the MIMIC files are about
    50 GB; anywhere else, or if cloning fails, the SQLite backup API is used.
    """
    dst.unlink(missing_ok=True)
    if sys.platform == "darwin":
        done = subprocess.run(["/bin/cp", "-c", str(src), str(dst)], check=False, capture_output=True, timeout=600)
        if done.returncode == 0:
            return
        dst.unlink(missing_ok=True)
    with sqlite3.connect(f"file:{src}?mode=ro", uri=True) as source, sqlite3.connect(dst) as target:
        source.backup(target)


def prepare_data(spec: DatasetSpec, workdir: Path, seed: int, holdout_fraction: float = 0.3) -> DataBundle:
    """
    Build the database the pipeline is allowed to see.

    With a ``split`` configured the primary table is split into train and holdout and the pipeline
    database contains **only the train rows**, so holdout-based utility and privacy numbers are not
    contaminated.  Without a split the pipeline sees everything and no holdout exists (TSTR/privacy
    metrics are then reported as missing, never faked).  Obfuscated datasets are derived here.
    """
    if spec.path is None or not spec.path.exists():
        raise FileNotFoundError(f"Dataset {spec.id} is not available on this machine")
    workdir.mkdir(parents=True, exist_ok=True)

    source_db = spec.path
    primary = spec.primary_table
    reference = spec.reference
    mapping = None
    if spec.obfuscate_of:
        parent_path = spec.extra.get("parent_path")
        if "parent_path" in spec.extra:
            # pre-built obfuscated file: recover the name mapping by position from the original schema
            if parent_path is None or not Path(parent_path).exists():
                raise FileNotFoundError(f"Dataset {spec.id} needs the original database {spec.obfuscate_of} to map names")
            mapping = positional_mapping(Path(parent_path), spec.path)
            source_db = spec.path
        else:
            obf_db = workdir / f"{spec.id}.db"
            mapping = obfuscate_sqlite(spec.path, obf_db)
            source_db = obf_db
        primary = mapping["tables"].get(spec.primary_table, spec.primary_table)
        reference = map_reference(spec.reference, mapping) if spec.reference else None

    raw = read_raw_table(source_db, primary)
    if not spec.split:
        return DataBundle(spec, source_db, coerce_numeric(raw), None, reference, mapping)

    order = raw.sample(frac=1.0, random_state=seed).index
    cut = int(len(raw) * (1 - holdout_fraction))
    raw_train, raw_holdout = raw.loc[order[:cut]].reset_index(drop=True), raw.loc[order[cut:]].reset_index(drop=True)

    target = workdir / f"{spec.id}_seed{seed}.db"
    clone_sqlite(source_db, target)
    with sqlite3.connect(target) as con:
        con.execute(f"DELETE FROM {_quote(primary)}")
        columns = list(raw_train.columns)
        col_sql = ",".join(_quote(c) for c in columns)
        placeholders = ",".join("?" for _ in columns)
        rows = (tuple(_none_if_nan(v) for v in row) for row in raw_train.itertuples(index=False, name=None))
        con.executemany(f"INSERT INTO {_quote(primary)} ({col_sql}) VALUES ({placeholders})", rows)
        con.commit()
    return DataBundle(spec, target, coerce_numeric(raw_train), coerce_numeric(raw_holdout), reference, mapping)


# ---------------------------------------------------------------------------
# D1-obf: contamination control
# ---------------------------------------------------------------------------


def obfuscate_sqlite(src: Path, dst: Path) -> dict[str, Any]:
    """
    Copy ``src`` to ``dst`` with opaque names (tables ``T01..``, columns ``C01..``).

    Returns ``{"tables": {old: new}, "columns": {old_table: {old_col: new_col}}}``.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    mapping: dict[str, Any] = {"tables": {}, "columns": {}}
    with sqlite3.connect(f"file:{src}?mode=ro", uri=True) as source, sqlite3.connect(dst) as target:
        tables = [r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        for i, table in enumerate(tables, 1):
            new_table = f"T{i:02d}"
            info = source.execute(f"PRAGMA table_info({_quote(table)})").fetchall()
            col_map = {row[1]: f"C{j:02d}" for j, row in enumerate(info, 1)}
            mapping["tables"][table] = new_table
            mapping["columns"][table] = col_map
            defs = ", ".join(f"{_quote(col_map[row[1]])} {row[2] or 'TEXT'}" for row in info)
            target.execute(f"CREATE TABLE {_quote(new_table)} ({defs})")
            placeholders = ",".join("?" for _ in info)
            rows = source.execute(f"SELECT * FROM {_quote(table)}")
            target.executemany(f"INSERT INTO {_quote(new_table)} VALUES ({placeholders})", rows)
        target.commit()
    return mapping


def positional_mapping(original: Path, obfuscated: Path) -> dict[str, Any]:
    """
    Name mapping between a database and its pre-built obfuscated copy (tables ``T0..`` in ``rowid`` order of
    ``sqlite_master``, columns ``C0..`` in column order, as written by ``scripts/rename_tables_and_cols.sh``).

    The mapping is checked against the table count and the declared column types of both files; it raises ``ValueError`` on a mismatch.
    """

    def schema(db: Path) -> list[tuple[str, list[tuple[str, str]]]]:
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
            tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
            return [(t, [(c[1], (c[2] or "").upper()) for c in con.execute(f"PRAGMA table_info({_quote(t)})")]) for t in tables]

    source, target = schema(original), schema(obfuscated)
    if len(source) != len(target):
        raise ValueError(f"table count differs: {len(source)} in the original, {len(target)} in the obfuscated copy")
    mapping: dict[str, Any] = {"tables": {}, "columns": {}}
    for i, ((table, columns), (new_table, new_columns)) in enumerate(zip(source, target, strict=True)):
        if new_table != f"T{i}" or [t for _, t in columns] != [t for _, t in new_columns]:
            raise ValueError(f"table {table!r} does not match {new_table!r} by position")
        mapping["tables"][table] = new_table
        mapping["columns"][table] = {name: new for (name, _), (new, _) in zip(columns, new_columns, strict=True)}
    return mapping


def map_reference(reference: dict[str, Any], mapping: dict[str, Any]) -> dict[str, Any]:
    """Rewrite a reference annotation through an obfuscation mapping (actors are matched by table overlap, so aliases are dropped)."""
    tables = mapping["tables"]
    out = json.loads(json.dumps(reference))
    for actor in out.get("actors", []):
        actor["tables"] = [tables.get(t, t) for t in actor.get("tables", [])]
        actor["aliases"] = []
    out["semantic_types"] = {tables.get(t, t): {mapping["columns"].get(t, {}).get(c, c): v for c, v in cols.items()} for t, cols in (out.get("semantic_types") or {}).items()}
    return out
