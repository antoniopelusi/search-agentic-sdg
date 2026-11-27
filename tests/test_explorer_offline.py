"""Offline tests for the Explorer graph (scripted LLM, tiny SQLite database)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fake_llm import ScriptedChat, system_text, tool_call
from langchain_core.tools import tool

import search.creator.explorer as explorer_module
from search.creator.config import ExplorerConfig
from search.creator.explorer import run_agent_interactive
from search.creator.instrumentation import RunRecorder

QUESTIONS = [
    {"priority": 1, "text": "What does ICD9_CODE denote?", "can_auto_answer": True, "type": "metadata", "search_hint": "ICD-9"},
    {"priority": 2, "text": "Are ICU stays always preceded by an admission?", "can_auto_answer": False, "type": "domain_expert"},
    {"priority": 3, "text": "What is the discharge policy?", "can_auto_answer": False, "type": "domain_expert"},
]


@pytest.fixture(autouse=True)
def offline_web(monkeypatch):
    """Replace the web-search tool so no test touches the network."""

    @tool
    def search_web(query: str, search_engine: str = "duckduckgo", max_results: int = 5) -> str:
        """Stub web search."""
        return json.dumps({"results": [{"title": "stub", "snippet": query}]})

    monkeypatch.setattr(explorer_module, "create_knowledge_tools", lambda: [search_web])


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "toy.db"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE patients (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE "admissions-2020" (id INTEGER PRIMARY KEY, patient_id INTEGER, ts TEXT);
        INSERT INTO patients VALUES (1,'A'),(2,'B');
        INSERT INTO "admissions-2020" VALUES (1,1,'2020-01-01'),(2,2,'2020-02-01');
        """
    )
    con.commit()
    con.close()
    return path


def make_responder(*, complete: bool = False, auto_ok: bool = True, auto_reply: str | None = None, planner_never_finishes: bool = False):
    """Script keyed on the node's system prompt."""
    state = {"planner_calls": 0}

    def respond(messages, tools_bound):
        sys = system_text(messages)
        last = str(messages[-1].content)
        if "rephrase it into a more concise" in sys:
            return "Toy hospital database."
        if "database analysis planner" in sys:
            if "budget is exhausted" in last:
                return "PLANNING_COMPLETE forced summary"
            state["planner_calls"] += 1
            if planner_never_finishes or state["planner_calls"] == 1:
                return tool_call("list_tables", {}, f"p{state['planner_calls']}")
            return "PLANNING_COMPLETE two tables: patients, admissions-2020"
        if "identifying semantic types" in sys:
            if "budget is exhausted" in last or any(getattr(m, "name", None) == "identify_semantic_types" for m in messages):
                return "SEMANTIC_ANALYSIS_COMPLETE name is person_name"
            return tool_call("identify_semantic_types", {"table_name": "patients"}, "s1")
        if "identify the KEY ACTORS" in sys:
            return "Actors: Patient (patients), Admission (admissions-2020)."
        if "quality assurance analyst" in sys:
            return "COMPLETE" if complete else "INCOMPLETE: missing ICD semantics"
        if "knowledge enrichment specialist" in sys:
            if tools_bound and not any(getattr(m, "name", None) == "search_web" for m in messages):
                return tool_call("search_web", {"query": "ICD-9 diagnosis codes", "search_engine": "wikipedia"}, "k1")
            return "ENRICHMENT_COMPLETE ICD-9 is a coding system."
        if "crafting and prioritizing questions" in sys:
            return json.dumps(QUESTIONS)
        if "answering metadata questions" in sys:
            if auto_reply is not None:
                return auto_reply
            return "AUTO_ANSWER: ICD9_CODE is a diagnosis code." if auto_ok else "CANNOT_AUTO_ANSWER"
        if "prioritizing questions based on new information" in sys:
            return json.dumps([{"id": 3, "new_priority": 1, "reasoning": "now more important"}, {"id": 2, "new_priority": 2, "reasoning": "x"}])
        raise AssertionError(f"unscripted prompt: {sys[:80]}")

    return respond


def run(db, responder, *, provider, config=None, recorder=None):
    llm = ScriptedChat(responder=responder)
    return run_agent_interactive(db, "toy", "unused", "unused", config=config, answer_provider=provider, recorder=recorder, llm=llm)


def test_happy_path_interrupt_resume_and_ranking(db):
    asked: list[dict] = []

    def provider(payload):
        asked.append(payload)
        return f"answer to {payload['id']}"

    rec = RunRecorder()
    result = run(db, make_responder(), provider=provider, recorder=rec)

    assert result.rephrased_description == "Toy hospital database."
    assert {t["name"] for t in result.database_info.tables} == {"patients", "admissions-2020"}
    assert result.database_info.semantic_types  # populated from the tool results
    assert result.pathway_actors.enrichment and "ICD-9" in result.pathway_actors.enrichment
    # q1 auto-answered, then re-ranking promotes q3 ahead of q2
    assert [aq.source for aq in result.answered_questions] == ["auto", "user", "user"]
    assert [aq.question.id for aq in result.answered_questions] == [1, 3, 2]
    assert [p["id"] for p in asked] == [3, 2]
    assert rec.search_queries == ["ICD-9 diagnosis codes"]
    assert any(c["tool"] == "list_tables" for c in rec.tool_calls)
    assert rec.to_dict()["llm_calls"] > 0


def test_skip_does_not_record_answer(db):
    result = run(db, make_responder(), provider=lambda p: "skip")
    assert [aq.source for aq in result.answered_questions] == ["auto"]


def test_failed_auto_answer_is_routed_to_human_without_recording_prompt(db):
    asked: list[int] = []

    def provider(payload):
        asked.append(payload["id"])
        return "human answer"

    result = run(db, make_responder(auto_ok=False), provider=provider)
    assert 1 in asked  # the auto-answer failure reached the human
    assert all(aq.source == "user" for aq in result.answered_questions)
    assert result.auto_answer_failures == [{"id": 1, "reason": "declined"}]


def test_auto_answer_format_error_is_classified(db):
    """A model that answers but ignores the AUTO_ANSWER format is a format error, not a refusal."""
    result = run(db, make_responder(auto_reply="ICD9_CODE is a diagnosis code, honest."), provider=lambda p: "human answer")
    assert result.auto_answer_failures == [{"id": 1, "reason": "format_error"}]
    assert all("Question to answer" not in aq.answer for aq in result.answered_questions)
    assert len(result.answered_questions) == 3


def test_complete_analysis_ends_without_questions(db):
    result = run(db, make_responder(complete=True), provider=lambda p: pytest.fail("no question expected"))
    assert result.answered_questions == []
    assert result.pathway_actors.validation.is_complete


def test_planner_is_bounded(db):
    cfg = ExplorerConfig(max_planning_rounds=3, enable_questions=False)
    result = run(db, make_responder(planner_never_finishes=True), provider=lambda p: None, config=cfg)
    assert "forced summary" in result.database_info.summary


def test_ablation_flags(db):
    cfg = ExplorerConfig(enable_semantic=False, enable_enrichment=False, enable_auto_answer=False)
    asked: list[int] = []

    def provider(payload):
        asked.append(payload["id"])
        return "a"

    result = run(db, make_responder(), provider=provider, config=cfg)
    assert not result.database_info.semantic_types
    assert result.pathway_actors.enrichment is None
    assert 1 in asked  # no auto-answer: even the metadata question goes to the human
    assert all(aq.source == "user" for aq in result.answered_questions)


def test_max_questions_caps_budget(db):
    cfg = ExplorerConfig(max_questions=1, enable_auto_answer=False)
    asked: list[int] = []
    result = run(db, make_responder(), provider=lambda p: asked.append(p["id"]) or "a", config=cfg)
    assert len(asked) == 1 and len(result.answered_questions) == 1
