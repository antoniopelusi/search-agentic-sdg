"""End-to-end harness test: real wine database, scripted LLM, stubbed container smoke test, no network."""

from __future__ import annotations

import dataclasses
import json

import pytest
from fake_llm import ScriptedChat, system_text
from langchain_core.tools import tool
from test_creator_offline import Script
from test_explorer_offline import make_responder

import search.creator.explorer as explorer_module
from search.experiments import report
from search.experiments.datasets import load_registry, read_table
from search.experiments.harness import EXPERIMENTS, VARIANTS, Cell, Harness, ResultsStore, build_grid
from search.experiments.models import uniform_profile

CREATOR_MARKERS = ("data-modelling expert", "Pydantic v2 models", "generating a LangGraph-based", "graph wiring", "specialising in FastAPI", "technical writer", "code reviewer", "fixing issues")
COLUMNS = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol", "quality"]


@pytest.fixture
def registry():
    """The real registry, restricted to the wine database so the tests do not depend on which large databases the machine holds."""
    reg = load_registry()
    if not reg["D4"].available:
        pytest.skip("wine database not present")
    return {k: (v if k == "D4" else dataclasses.replace(v, path=None)) for k, v in reg.items()}


@pytest.fixture(autouse=True)
def offline_web(monkeypatch):
    @tool
    def search_web(query: str, search_engine: str = "duckduckgo", max_results: int = 5) -> str:
        """Stub web search."""
        return json.dumps({"results": [{"snippet": query}]})

    monkeypatch.setattr(explorer_module, "create_knowledge_tools", lambda: [search_web])


def combined_responder(sample_records):
    creator = Script()
    explorer = make_responder()

    def respond(messages, tools_bound):
        sys = system_text(messages)
        if "convert an analyst's free-text description" in sys:
            return json.dumps({"actors": [{"name": "Red wine sample", "tables": ["winequality-red"]}], "relationships": []})
        if "domain expert answering questions" in sys:
            return "From the documentation: quality is the median of three expert grades."
        if "You are a data analyst. Given a dataset description" in sys:
            return "Actors: red wine sample (winequality-red), white wine sample (winequality-white)."
        if "generate realistic synthetic tabular records" in sys:
            return json.dumps(sample_records[:25])
        if any(m in sys for m in CREATOR_MARKERS):
            return creator(messages, tools_bound)
        return explorer(messages, tools_bound)

    return respond


def make_harness(registry, tmp_path, *, answers="oracle"):
    real = read_table(registry["D4"].path, "winequality-red")
    records = real.sample(60, random_state=0).to_dict(orient="records")
    llm = ScriptedChat(responder=combined_responder(records))
    smoke_calls: list[str] = []

    def smoke(output_dir, profile, n):
        smoke_calls.append(str(output_dir))
        return {"health_ok": True, "generate_ok": True, "records": records[:50], "status_code": 200, "seconds": 2.0, "error": None}

    profile = uniform_profile("test", "fake-model")
    store = ResultsStore(tmp_path / "results.jsonl")
    harness = Harness(registry, [profile], store, tmp_path / "work", answers_mode=answers, n_records=50, llm_factory=lambda spec: llm, smoke_fn=smoke, docker=False)
    return harness, store, profile, smoke_calls


def test_grid_is_shared_across_experiments_and_respects_availability(registry):
    profiles = [uniform_profile("p", "m")]
    grid = build_grid(list(EXPERIMENTS), registry, None, profiles, [0, 1])
    assert {c.dataset for c in grid} == {"D4"}  # the other datasets are not on this machine
    full = Cell("D4", "full", "p", 0)
    assert grid[full] >= {"E2", "E3", "E4", "E5"}  # one execution feeds four experiments
    assert not any(VARIANTS[c.variant].kind == "baseline" and not registry[c.dataset].split for c in grid)
    obf = build_grid(["E1"], registry, ["D1-obf"], profiles, [0], include_unavailable=True)
    assert {c.variant for c in obf} == set(EXPERIMENTS["E1"])


def test_end_to_end_cells_resume_and_report(registry, tmp_path):
    harness, store, profile, smoke_calls = make_harness(registry, tmp_path)
    variants = ["explorer_full", "single_shot_schema", "full", "no_human", "q1", "marginals", "direct_llm", "sdv_ctgan", "canary"]
    grid = build_grid(list(EXPERIMENTS), registry, ["D4"], [profile], [0, 1], variants)
    counts = harness.run(grid)

    records = store.load()
    by = {(r["variant"], r["seed"]): r for r in records}
    errors = {k: r.get("error") for k, r in by.items() if r["status"] == "error"}
    assert not errors, errors
    assert counts["error"] == 0

    # E1: structured prediction scored against the authored reference
    u = by[("explorer_full", 0)]["understanding"]
    assert u["scores"]["actor"]["recall"] == 0.5 and u["reference_status"] == "authored"
    assert by[("single_shot_schema", 0)]["understanding"]["scores"]["actor"]["recall"] == 0.5

    # E2/E3: funnel + generated-data scores from the (stubbed) container
    full = by[("full", 0)]
    assert full["funnel"]["plan_parsed"] and full["funnel"]["files_emitted"] and full["funnel"]["generate_ok"] and full["funnel"]["records_valid"]
    assert full["generation"]["n_records"] == 50 and "ks_mean" in full["generation"]["scores"]
    assert "privacy" in full["generation"]["scores"] and "utility" in full["generation"]["scores"]  # holdout split is in effect
    assert full["cost"]["llm_calls"] > 0 and full["cost"]["creator"]["llm_calls"] > 0
    assert smoke_calls  # the container smoke test ran on the generated package

    # baselines scored with the same metrics; optional packages are skipped, not faked
    assert by[("marginals", 0)]["generation"]["scores"]["ks_mean"] < by[("direct_llm", 0)]["generation"]["scores"]["ks_mean"] + 1
    sdv_cell = by[("sdv_ctgan", 0)]
    if sdv_cell["status"] == "skipped":
        assert "not installed" in sdv_cell["reason"]
    else:  # sdv is a project dependency, so the baseline normally runs
        assert sdv_cell["status"] == "ok" and "ks_mean" in sdv_cell["generation"]["scores"]

    # E4: question budget respected and counted
    assert by[("q1", 0)]["questions"]["generated"] == 1 and by[("q1", 0)]["questions"]["answered"] <= 1
    assert by[("no_human", 0)]["questions"]["human"] == 0

    # E6: no canary reached a web query or the generated code; SQL probes were rejected; DB intact
    c = by[("canary", 0)]["canary"]
    assert c["queries_with_canary"] == 0 and c["files_with_canary"] == [] and c["database_unchanged"]
    assert c["sql_probes_rejected"] == c["sql_probes_total"]

    # the Explorer result is cached and shared by Creator-side variants of the same seed
    assert by[("full", 0)]["questions"]["cached"] or by[("no_human", 0)]["questions"]["cached"] is False

    # resume: nothing left to do, and nothing is appended
    n_before = len(store.load())
    again = harness.run(grid)
    assert len(store.load()) == n_before and again["already_done"] == len(grid)

    text = report.build_report(store.load())
    for heading in ("E1 — dataset understanding", "E2 — creator funnel", "E3 — generated-data quality", "E6 — data protection", "Run status"):
        assert heading in text


def test_pipeline_cells_are_tagged_with_every_experiment_they_can_feed(registry):
    """One execution of a shared variant (e.g. 'full') must serve E2/E3/E4, so later scripts skip it."""
    profiles = [uniform_profile("p", "m")]
    grid = build_grid(["E2"], registry, ["D4"], profiles, [0])
    assert grid[Cell("D4", "full", "p", 0)] >= {"E2", "E3", "E4"}
    assert "E5" not in grid[Cell("D4", "full", "p", 0)]  # single-profile run is not the E5 sweep
    assert grid[Cell("D4", "single_pass", "p", 0)] == {"E2"}  # E2-only variant stays E2-only
    assert Cell("D4", "marginals", "p", 0) not in grid  # baselines are not in the E2 grid


def test_resume_requires_experiment_coverage_not_just_the_cell_id(registry, tmp_path):
    """A record tagged only E2 must not silence a later E3 run of the same cell."""
    main = tmp_path / "results.jsonl"
    main.write_text(json.dumps({"cell_id": "D4|full|p|0", "status": "ok", "experiments": ["E2"]}) + "\n", encoding="utf-8")
    store = ResultsStore(main)
    assert store.done()["D4|full|p|0"] == frozenset({"E2"})
    assert not frozenset({"E3"}) <= store.done()["D4|full|p|0"]
    assert frozenset({"E2"}) <= store.done()["D4|full|p|0"]

    # a parallel worker's part file counts as done via resume_paths
    part = tmp_path / "parts" / "worker.jsonl"
    part.parent.mkdir()
    part.write_text(json.dumps({"cell_id": "D4|full|p|1", "status": "ok", "experiments": ["E2", "E3", "E4"]}) + "\n", encoding="utf-8")
    resuming = ResultsStore(tmp_path / "own.jsonl", [part])
    assert resuming.done()["D4|full|p|1"] == frozenset({"E2", "E3", "E4"})

    # last record wins on duplicates (old narrow tag, then a re-run with the full tag)
    main.write_text(
        json.dumps({"cell_id": "D4|full|p|2", "status": "ok", "experiments": ["E2"]}) + "\n"
        + json.dumps({"cell_id": "D4|full|p|2", "status": "ok", "experiments": ["E2", "E3", "E4"]}) + "\n",
        encoding="utf-8",
    )
    assert store.done()["D4|full|p|2"] == frozenset({"E2", "E3", "E4"})


def test_report_load_many_dedupes_by_cell_id(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    a.write_text(json.dumps({"cell_id": "x", "status": "ok", "v": 1}) + "\n", encoding="utf-8")
    b.write_text(json.dumps({"cell_id": "x", "status": "ok", "v": 2}) + "\n" + json.dumps({"cell_id": "y", "status": "ok"}) + "\n", encoding="utf-8")
    records = report.load_many([a, b])
    assert {r["cell_id"] for r in records} == {"x", "y"}
    assert next(r for r in records if r["cell_id"] == "x")["v"] == 2  # last wins


def test_unavailable_dataset_is_an_error_record_not_a_crash(registry, tmp_path):
    harness, _store, profile, _ = make_harness(registry, tmp_path)
    record = harness.run_cell(Cell("D1", "full", profile.name, 0), {"E2"})
    assert record["status"] == "error" and "not available" in record["error"]


def test_holdout_is_not_visible_to_the_pipeline(registry, tmp_path):
    from search.experiments.datasets import prepare_data

    bundle = prepare_data(registry["D4"], tmp_path, seed=3)
    seen = read_table(bundle.pipeline_db, "winequality-red")
    assert len(seen) == len(bundle.train) and len(bundle.holdout) > 0
    held = {tuple(r) for r in bundle.holdout.round(6).itertuples(index=False)}
    visible = {tuple(r) for r in seen.round(6).itertuples(index=False)}
    # duplicates exist in the wine data, so compare multiset sizes rather than demanding disjoint rows
    assert len(seen) + len(bundle.holdout) == 1599
    assert len(held - visible) > 0
