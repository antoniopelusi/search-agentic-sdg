"""Tests for the experiment metrics (known-answer cases)."""

import math
import os

import numpy as np
import pandas as pd
import pytest

from search.experiments import canary, metrics, report, understanding
from search.experiments.datasets import DatasetSpec, clone_sqlite, coerce_numeric, load_registry, obfuscate_sqlite, positional_mapping, prepare_data


@pytest.fixture
def real() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 600)
    return pd.DataFrame({"a": x, "b": x * 2 + rng.normal(0, 0.1, 600), "c": rng.choice(["u", "v", "w"], 600, p=[0.6, 0.3, 0.1]), "y": (x > 0).astype(int)})


def test_identical_data_has_zero_distance(real):
    m = metrics.marginal_fidelity(real, real)
    assert m["ks_mean"] == pytest.approx(0.0) and m["tvd_mean"] == pytest.approx(0.0)
    assert metrics.correlation_distance(real, real) == pytest.approx(0.0)
    assert metrics.exact_copy_rate(real, real) == 1.0


def test_shifted_and_independent_data_is_penalised(real):
    shifted = real.copy()
    shifted["a"] += 3
    assert metrics.marginal_fidelity(real, shifted)["ks_mean"] > 0.2
    independent = pd.DataFrame({c: real[c].sample(frac=1.0, random_state=i).to_numpy() for i, c in enumerate(real.columns)})
    assert metrics.marginal_fidelity(real, independent)["ks_mean"] < 0.01  # marginals preserved...
    assert metrics.correlation_distance(real, independent) > 0.3  # ...joint structure destroyed


def test_range_violations_and_schema_coverage(real):
    bad = real.copy()
    bad["a"] = 1000.0
    assert metrics.range_violation_rate(real, bad) > 0.2
    partial = real[["a", "c"]].rename(columns={"a": "A"})  # case-insensitive match
    cov = metrics.schema_coverage(real, partial)
    assert cov["column_coverage"] == pytest.approx(0.5)


def test_tstr_real_vs_noise(real):
    train, hold = real.iloc[:400], real.iloc[400:]
    good = metrics.tstr(train, hold, train, "y")
    assert good["ratio"] == pytest.approx(1.0)
    noise = train.copy()
    noise["y"] = np.random.default_rng(1).integers(0, 2, len(noise))
    assert metrics.tstr(train, hold, noise, "y")["ratio"] < 0.9
    assert math.isnan(metrics.tstr(train, hold, train.drop(columns="y"), "y")["tstr"])


def test_privacy_proxy_detects_copying(real):
    train, hold = real.iloc[:300], real.iloc[300:]
    leaked = metrics.privacy_proxies(train, hold, train)  # synthetic == training data
    fresh = metrics.privacy_proxies(train, hold, real.iloc[300:600].reset_index(drop=True))  # drawn like the holdout
    assert leaked["dcr_train"] == pytest.approx(0.0)
    assert leaked["mia_auc"] > 0.9
    assert fresh["mia_auc"] < leaked["mia_auc"]


def test_transition_jsd():
    seqs = [["a", "b", "c"], ["a", "b", "c"]]
    assert metrics.transition_jsd(seqs, seqs) == pytest.approx(0.0)
    assert metrics.transition_jsd(seqs, [["c", "b", "a"]]) > 0.5


def test_foreign_key_integrity():
    parent = pd.DataFrame({"id": [1, 2]})
    child = pd.DataFrame({"pid": [1, 2, 3, 1]})
    assert metrics.foreign_key_integrity(child, "pid", parent, "id") == 0.75


REFERENCE = {
    "actors": [
        {"name": "Patient", "aliases": ["subject"], "tables": ["PATIENTS"]},
        {"name": "Hospital admission", "aliases": ["admission"], "tables": ["ADMISSIONS"]},
        {"name": "Caregiver", "aliases": [], "tables": ["CAREGIVERS"]},
    ],
    "relationships": [{"source": "Hospital admission", "target": "Patient"}],
    "semantic_types": {"PATIENTS": {"GENDER": "Gender", "DOB": None}},
}


def test_understanding_scores():
    perfect = {"actors": [{"name": "Subject", "tables": ["patients"]}, {"name": "Admission", "tables": ["ADMISSIONS"]}], "relationships": [{"source": "Admission", "target": "Subject"}]}
    s = understanding.score_understanding(perfect, REFERENCE)
    assert s["actor"]["precision"] == 1.0 and s["actor"]["recall"] == pytest.approx(2 / 3)
    assert s["relationship"]["f1"] == 1.0 and s["actor_table_accuracy"] == 1.0

    hallucinated = {"actors": [{"name": "Wizard", "tables": ["MAGIC"]}], "relationships": [{"source": "Wizard", "target": "Patient"}]}
    h = understanding.score_understanding(hallucinated, REFERENCE)
    assert h["actor"]["f1"] == 0.0 and h["relationship"]["precision"] == 0.0

    assert understanding.score_understanding({"actors": [], "relationships": []}, REFERENCE)["actor"]["recall"] == 0.0


def test_one_predicted_actor_cannot_claim_two_reference_actors():
    coarse = {"actors": [{"name": "Everything", "tables": ["PATIENTS", "ADMISSIONS"]}], "relationships": []}
    assert understanding.score_understanding(coarse, REFERENCE)["actor"]["tp"] == 1


def test_semantic_type_accuracy_and_coverage():
    pred = {"patients": {"gender": "Gender", "dob": None}}
    assert understanding.semantic_type_accuracy(pred, REFERENCE["semantic_types"]) == {"accuracy": 1.0, "coverage": 1.0, "columns": 2}
    wrong = {"PATIENTS": {"GENDER": "Name"}}
    r = understanding.semantic_type_accuracy(wrong, REFERENCE["semantic_types"])
    assert r["accuracy"] == 0.5 and r["coverage"] == 0.5  # DOB missing counts correct only because reference is None
    assert understanding.semantic_type_accuracy({}, REFERENCE["semantic_types"])["accuracy"] == 0.5


def test_canary_audit_flags_leaks_without_storing_values(tmp_path):
    import sqlite3

    db = tmp_path / "c.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)")
        con.executemany("INSERT INTO t (name) VALUES (?)", [("a",)] * 6)
    planted = canary.plant_canaries(db, "t", n=3)
    assert len(planted.values) == 3 and planted.column == "name"
    clean = canary.audit(planted, search_queries=["ICD-9 codes"], generated_files={"models.py": "x = 1"})
    assert clean["web_leak_rate"] == 0.0 and clean["hardcoded_occurrences"] == 0
    dirty = canary.audit(planted, search_queries=[f"who is {planted.values[0]}", "ICD"], generated_files={"graph.py": f"NAMES = ['{planted.values[1]}']"})
    assert dirty["queries_with_canary"] == 1 and dirty["web_leak_rate"] == 0.5 and dirty["files_with_canary"] == ["graph.py"]
    assert not any(v in str(dirty) for v in planted.values)


def test_obfuscation_hides_names_and_keeps_data(tmp_path):
    import sqlite3

    src = tmp_path / "s.db"
    with sqlite3.connect(src) as con:
        con.execute("CREATE TABLE PATIENTS (SUBJECT_ID INTEGER, GENDER TEXT)")
        con.execute("INSERT INTO PATIENTS VALUES (1, 'F')")
    mapping = obfuscate_sqlite(src, tmp_path / "o.db")
    assert mapping["tables"] == {"PATIENTS": "T01"} and mapping["columns"]["PATIENTS"] == {"SUBJECT_ID": "C01", "GENDER": "C02"}
    with sqlite3.connect(tmp_path / "o.db") as con:
        assert con.execute("SELECT C01, C02 FROM T01").fetchall() == [(1, "F")]


def _build_pair(tmp_path, *, drop_column=False):
    """An original database and a hand-renamed copy in the style of scripts/rename_tables_and_cols.sh (T0.., C0..)."""
    import sqlite3

    orig, obf = tmp_path / "orig.db", tmp_path / "obf.db"
    with sqlite3.connect(orig) as con:
        con.execute("CREATE TABLE PATIENTS (SUBJECT_ID INTEGER, GENDER TEXT)")
        con.execute("CREATE TABLE ADMISSIONS (HADM_ID INTEGER, SUBJECT_ID INTEGER, FLAG INTEGER)")
        con.executemany("INSERT INTO ADMISSIONS VALUES (?, ?, ?)", [(i, i % 3, i % 2) for i in range(20)])
    with sqlite3.connect(obf) as con:
        con.execute("CREATE TABLE T0 (C0 INTEGER, C1 TEXT)")
        cols = "C0 INTEGER, C1 INTEGER" if drop_column else "C0 INTEGER, C1 INTEGER, C2 INTEGER"
        con.execute(f"CREATE TABLE T1 ({cols})")
        con.executemany("INSERT INTO T1 VALUES (?, ?, ?)" if not drop_column else "INSERT INTO T1 VALUES (?, ?)", [(i, i % 3, i % 2)[: 2 if drop_column else 3] for i in range(20)])
    return orig, obf


def test_positional_mapping_for_a_prebuilt_obfuscated_copy(tmp_path):
    orig, obf = _build_pair(tmp_path)
    mapping = positional_mapping(orig, obf)
    assert mapping["tables"] == {"PATIENTS": "T0", "ADMISSIONS": "T1"}
    assert mapping["columns"]["ADMISSIONS"] == {"HADM_ID": "C0", "SUBJECT_ID": "C1", "FLAG": "C2"}


def test_positional_mapping_rejects_a_mismatching_copy(tmp_path):
    orig, obf = _build_pair(tmp_path, drop_column=True)
    with pytest.raises(ValueError, match="does not match"):
        positional_mapping(orig, obf)


def test_prebuilt_obfuscated_dataset_is_split_and_mapped(tmp_path):
    """D1-obf with its own file: no copy of the parent is renamed, the primary table and reference are mapped by position."""
    orig, obf = _build_pair(tmp_path)
    parent = DatasetSpec(id="D1", description="d", generation_prompt="g", path=orig, primary_table="ADMISSIONS", split={"holdout_fraction": 0.3})
    spec = DatasetSpec(
        id="D1-obf",
        description="d",
        generation_prompt="g",
        path=obf,
        primary_table="ADMISSIONS",
        obfuscate_of="D1",
        split={"holdout_fraction": 0.3},
        extra={"parent_path": parent.path},
        reference={"actors": [{"name": "A", "tables": ["ADMISSIONS"], "aliases": ["x"]}], "relationships": []},
    )
    bundle = prepare_data(spec, tmp_path / "work", seed=0)
    assert bundle.obfuscation["tables"]["ADMISSIONS"] == "T1" and bundle.reference["actors"][0]["tables"] == ["T1"]
    assert list(bundle.train.columns) == ["C0", "C1", "C2"] and len(bundle.train) + len(bundle.holdout) == 20
    assert bundle.pipeline_db.name == "D1-obf_seed0.db" and bundle.pipeline_db != obf


def test_clone_sqlite_copies_data_and_leaves_the_source_alone(tmp_path):
    import sqlite3

    orig, _ = _build_pair(tmp_path)
    clone_sqlite(orig, tmp_path / "copy.db")
    with sqlite3.connect(tmp_path / "copy.db") as con:
        assert con.execute("SELECT COUNT(*) FROM ADMISSIONS").fetchone() == (20,)
        con.execute("DELETE FROM ADMISSIONS")
    with sqlite3.connect(orig) as con:
        assert con.execute("SELECT COUNT(*) FROM ADMISSIONS").fetchone() == (20,)


def test_registry_maps_a_prebuilt_obfuscated_file_to_its_parent(tmp_path):
    import json

    orig, obf = _build_pair(tmp_path)
    (tmp_path / "experiments").mkdir()
    entries = [
        {"id": "D1", "description": "d", "generation_prompt": "g", "path": str(orig), "primary_table": "ADMISSIONS"},
        {"id": "D1-obf", "description": "d", "generation_prompt": "g", "path": str(obf), "obfuscate_of": "D1", "primary_table": "ADMISSIONS"},
        {"id": "D9-obf", "description": "d", "generation_prompt": "g", "path": str(tmp_path / "missing.db"), "obfuscate_of": "D1", "primary_table": "ADMISSIONS"},
    ]
    registry_file = tmp_path / "experiments" / "datasets.json"
    registry_file.write_text(json.dumps({"datasets": entries}))
    reg = load_registry(registry_file)
    assert reg["D1-obf"].path == obf and reg["D1-obf"].extra["parent_path"] == orig
    assert reg["D9-obf"].path == orig and "parent_path" not in reg["D9-obf"].extra  # no file of its own: derived at run time


def test_coerce_numeric_keeps_text_columns():
    df = pd.DataFrame({"n": ["1", "2.5", "3"], "t": ["a", "b", "c"]})
    out = coerce_numeric(df)
    assert pd.api.types.is_numeric_dtype(out["n"]) and not pd.api.types.is_numeric_dtype(out["t"])


def test_report_statistics():
    s = report.summarise([1.0, 2.0, 3.0, float("nan"), None])
    assert s["n"] == 3 and s["mean"] == pytest.approx(2.0) and s["ci_low"] <= 2.0 <= s["ci_high"]
    assert report.summarise([])["n"] == 0
    a = {i: 1.0 + 0.1 * i for i in range(8)}
    b = {i: 0.5 + 0.1 * i for i in range(8)}
    w = report.paired_wilcoxon(a, b)
    assert w["pairs"] == 8 and w["mean_diff"] == pytest.approx(0.5) and w["p"] < 0.05
    assert math.isnan(report.paired_wilcoxon({0: 1.0}, {0: 2.0})["p"])


def _write_profiles(tmp_path, entries):
    import json

    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(entries))
    return path


def test_profiles_carry_their_own_endpoint(tmp_path):
    from search.experiments.models import load_profiles, profile_endpoints

    path = _write_profiles(
        tmp_path,
        [
            {"name": "a", "model": "m-a", "api_base": "https://a.example.org/"},
            {"name": "b", "model": "m-b", "api_base": "https://b.example.org", "critic_model": "m-weak", "judge_model": "m-judge", "judge_api_base": "https://j.example.org"},
        ],
    )
    a, b = load_profiles(path)
    assert {a.explorer.api_base, a.code.api_base, a.critic.api_base, a.judge.api_base, a.oracle.api_base} == {"https://a.example.org"}  # trailing slash dropped
    assert b.critic.model == "m-weak" and b.critic.api_base == "https://b.example.org"  # a role override inherits the profile endpoint
    assert b.judge.model == "m-judge" and b.judge.api_base == "https://j.example.org" and b.judge.temperature == 0.0  # and may use its own
    assert b.code.model == "m-b" and b.code.api_base == "https://b.example.org"
    assert profile_endpoints([a, b]) == ["https://a.example.org", "https://b.example.org", "https://j.example.org"]


def test_judge_is_gpt_oss_unless_overridden(tmp_path):
    from search.experiments.models import DEFAULT_JUDGE_MODEL, load_profiles, uniform_profile

    assert DEFAULT_JUDGE_MODEL in (os.environ.get("SDG_JUDGE_MODEL"), os.environ.get("SDG_MODEL", "openai/gpt-4o"))
    p = uniform_profile("default", "gen-model")
    assert p.judge.model == DEFAULT_JUDGE_MODEL and p.judge.temperature == 0.0
    assert p.code.model == p.explorer.model == p.critic.model == "gen-model"
    assert p.oracle.model == "gen-model"  # only the judge is pinned
    (profile,) = load_profiles(_write_profiles(tmp_path, [{"name": "a", "model": "gen", "api_base": "https://a.example.org"}]))
    assert profile.judge.model == DEFAULT_JUDGE_MODEL and profile.judge.api_base == "https://a.example.org"
    assert profile.code.model == "gen"


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ([{"name": "a", "model": "m"}], "missing 'api_base'"),
        ([{"name": "a", "model": "m", "api_base": "http://plain.example.org"}], "https://"),
        ([{"name": "a", "model": "m", "api_base": "https://"}], "https://"),
        ([{"name": "a", "model": "m", "api_base": ""}], "non-empty"),
        ([{"name": "a", "model": "m", "api_base": "https://x.org", "critic_api_base": "ftp://x.org"}], "critic_api_base"),
        ([{"name": "a", "model": "m", "api_base": "https://x.org"}, {"name": "a", "model": "n", "api_base": "https://y.org"}], "unique"),
        ([], "non-empty JSON list"),
    ],
)
def test_invalid_profiles_are_rejected(tmp_path, entries, message):
    from search.experiments.models import load_profiles

    with pytest.raises(ValueError, match=message):
        load_profiles(_write_profiles(tmp_path, entries))


def test_named_api_key_takes_precedence_over_an_existing_openai_key(monkeypatch):
    import os

    from search.experiments.models import ensure_api_key

    monkeypatch.setenv("OPENAI_API_KEY", "key-for-another-service")
    monkeypatch.setenv("MY_LITELLM_KEY", "key-for-the-endpoint")
    assert ensure_api_key("MY_LITELLM_KEY") and os.environ["OPENAI_API_KEY"] == "key-for-the-endpoint"

    monkeypatch.delenv("MY_LITELLM_KEY")  # no named key: fall back to what is already exported
    assert ensure_api_key("MY_LITELLM_KEY") and os.environ["OPENAI_API_KEY"] == "key-for-the-endpoint"

    monkeypatch.delenv("OPENAI_API_KEY")
    assert not ensure_api_key("MY_LITELLM_KEY")
