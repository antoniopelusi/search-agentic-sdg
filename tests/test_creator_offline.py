"""Offline tests for the SDG Creator graph (scripted LLM, Docker mocked)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fake_llm import ScriptedChat, system_text

from search.creator import docker_utils
from search.creator.config import CreatorConfig
from search.creator.datamodel import AnsweredQuestion, DatabaseInfo, PathwayActors, RankedQuestion, SDGCreatorInput
from search.creator.instrumentation import RunRecorder
from search.creator.sdg_creator import run_sdg_creator

PLAN = {
    "description": "toy",
    "entities": [{"name": "Patient", "db_table": "patients", "role": "root", "depends_on": [], "fields": []}],
    "generation_order": ["Patient"],
}
SECRET_ANSWER = "ZEBRA-DOMAIN-FACT"


def explorer_input() -> SDGCreatorInput:
    return SDGCreatorInput(
        user_description="toy",
        rephrased_description="toy db",
        database_info=DatabaseInfo(summary="two tables"),
        pathway_actors=PathwayActors(analysis="Patient actor"),
        answered_questions=[
            AnsweredQuestion(question=RankedQuestion(id=1, priority=1, text="Q?", can_auto_answer=False, type="domain_expert"), answer=SECRET_ANSWER, source="user"),
        ],
    )


class Script:
    """Scripted responses; counts critic/fix invocations and records every prompt."""

    def __init__(self, *, plan_ok=True, critic_verdict="PASS", fenced=False):
        self.plan_ok, self.fenced = plan_ok, fenced
        self.critic_verdicts = list(critic_verdict) if isinstance(critic_verdict, (list, tuple)) else [critic_verdict] * 99
        self.count = {"critic": 0, "fix": 0, "plan": 0}
        self.prompts: list[str] = []

    def __call__(self, messages, tools_bound):
        sys = system_text(messages)
        self.prompts.append(sys + "\n" + "\n".join(str(m.content) for m in messages))
        code = "x = 1"
        wrap = (lambda c: f"```python\n{c}\n```") if self.fenced else (lambda c: c)
        if "data-modelling expert" in sys:
            self.count["plan"] += 1
            return json.dumps(PLAN) if self.plan_ok else "I cannot comply."
        if "Pydantic v2 models" in sys or "generating a LangGraph-based" in sys or "graph wiring" in sys or "specialising in FastAPI" in sys:
            return wrap(code)
        if "technical writer" in sys:
            return "# README"
        if "code reviewer" in sys:
            self.count["critic"] += 1
            verdict = self.critic_verdicts.pop(0) if self.critic_verdicts else "PASS"
            return json.dumps({"verdict": verdict, "summary": "s", "files": {"graph.py": "bad"}, "fix_instructions": "fix it"})
        if "fixing issues" in sys:
            self.count["fix"] += 1
            return "=== FILE: graph.py ===\n```python\ny = 2\n```\n=== END FILE ==="
        raise AssertionError(f"unscripted prompt: {sys[:80]}")


class FakeDocker:
    """Patches the docker helpers; ``import_errors`` is consumed one per import check (``None`` = success)."""

    def __init__(self, monkeypatch, import_errors):
        self.import_errors = list(import_errors)
        self.checks = 0
        monkeypatch.setattr(docker_utils, "get_client", lambda timeout=0: type("C", (), {"ping": lambda self: True})())
        monkeypatch.setattr(docker_utils, "build_image", lambda client, d, tag: None)
        monkeypatch.setattr(docker_utils, "remove_image", lambda client, tag: None)
        monkeypatch.setattr(docker_utils, "run_import_check", self._check)

    def _check(self, client, tag):
        self.checks += 1
        return self.import_errors.pop(0) if self.import_errors else None


def run(tmp_path, script, cfg, recorder=None):
    llm = ScriptedChat(responder=script)
    return run_sdg_creator(explorer_input(), "generate", tmp_path / "out", llm, llm, llm, config=cfg, recorder=recorder)


def test_happy_path_without_docker_writes_files(tmp_path):
    script = Script()
    rec = RunRecorder()
    result = run(tmp_path, script, CreatorConfig(enable_docker=False), rec)
    assert result.critique.verdict == "PASS"
    assert result.retry_count == 0 and not result.docker_validated
    assert {"models.py", "agents.py", "graph.py", "run.py", "README.md"} <= set(result.generated_files)
    assert (tmp_path / "out" / "graph.py").exists() and (tmp_path / "out" / "Dockerfile").exists()
    assert "ubi10" in (tmp_path / "out" / "Dockerfile").read_text()
    assert set(rec.to_dict()["calls_by_node"]) >= {"schema_planner", "critic"}


def test_fences_are_stripped(tmp_path):
    result = run(tmp_path, Script(fenced=True), CreatorConfig(enable_docker=False))
    assert result.generated_files["models.py"] == "x = 1"


def test_missing_plan_stops_cleanly(tmp_path):
    script = Script(plan_ok=False)
    result = run(tmp_path, script, CreatorConfig(enable_docker=False, max_plan_attempts=2))
    assert script.count["plan"] == 2
    assert result.generation_plan is None and not result.generated_files
    assert result.stages["plan"]["parsed"] is False


def test_critic_fail_triggers_bounded_fix_loop(tmp_path):
    script = Script(critic_verdict="FAIL")
    result = run(tmp_path, script, CreatorConfig(enable_docker=False, max_retries=2))
    assert result.retry_count == 2 and script.count["fix"] == 2
    assert script.count["critic"] == 3
    assert result.generated_files["graph.py"] == "y = 2"


def test_critic_pass_plus_persistent_docker_error_terminates(tmp_path, monkeypatch):
    script = Script(critic_verdict="PASS")
    fake = FakeDocker(monkeypatch, ["ImportError: boom"] * 10)
    result = run(tmp_path, script, CreatorConfig(max_retries=2))
    assert result.retry_count == 2
    assert fake.checks == 3
    assert not result.docker_validated and "boom" in (result.docker_error or "")
    assert result.critique.verdict == "FAIL"  # a Docker error overrides a PASS


def test_docker_error_fixed_on_second_attempt(tmp_path, monkeypatch):
    script = Script()
    FakeDocker(monkeypatch, ["ImportError: boom", None])
    result = run(tmp_path, script, CreatorConfig(max_retries=2))
    assert result.docker_validated and result.docker_error is None
    assert result.retry_count == 1
    # The critic re-reviews the fixed code after the successful validation, so the
    # final verdict refers to the code that actually passed Docker.
    assert result.critique.verdict == "PASS" and script.count["critic"] == 3


def test_critic_fail_then_pass_after_fix_reports_pass(tmp_path, monkeypatch):
    """Regression: a package that passes Docker after a fix must not keep a stale FAIL verdict."""
    script = Script(critic_verdict=["FAIL", "PASS"])
    FakeDocker(monkeypatch, [None])
    result = run(tmp_path, script, CreatorConfig(max_retries=2))
    assert result.docker_validated and result.retry_count == 1 and script.count["fix"] == 1
    assert result.critique.verdict == "PASS"
    assert script.count["critic"] == 2


def test_docker_error_without_critic_goes_straight_to_fix(tmp_path, monkeypatch):
    script = Script()
    FakeDocker(monkeypatch, ["ImportError: boom", None])
    result = run(tmp_path, script, CreatorConfig(enable_critic=False, max_retries=2))
    assert script.count["critic"] == 0 and script.count["fix"] == 1
    assert result.docker_validated


def test_docker_unavailable_is_reported_not_validated(tmp_path, monkeypatch):
    import docker.errors

    def boom(timeout=0):
        raise docker.errors.DockerException("no daemon")

    monkeypatch.setattr(docker_utils, "get_client", boom)
    result = run(tmp_path, Script(), CreatorConfig())
    assert not result.docker_validated and result.docker_error is None
    assert result.stages["docker"][0]["status"] == "unavailable"


def test_domain_knowledge_ablation_withholds_answers(tmp_path):
    with_k = Script()
    run(tmp_path, with_k, CreatorConfig(enable_docker=False))
    assert any(SECRET_ANSWER in p for p in with_k.prompts)
    without = Script()
    run(tmp_path, without, CreatorConfig(enable_docker=False, use_domain_knowledge=False))
    assert not any(SECRET_ANSWER in p for p in without.prompts)


def _real_import_check(tmp_path, run_py: str):
    """Build a tiny package with ``run_py`` and return ``run_import_check``'s result (skips without Docker)."""
    try:
        client = docker_utils.get_client(120)
        client.ping()
    except Exception:  # noqa: BLE001
        pytest.skip("Docker not available")
    out = Path(tmp_path) / "pkg"
    docker_utils.write_package(out, {"run.py": run_py})
    # Avoid the heavy pip install: only what the startup check itself needs.
    (out / "requirements.txt").write_text("fastapi\nuvicorn\n")
    tag = docker_utils.new_image_tag()
    try:
        err = docker_utils.build_image(client, out, tag)
        if err and ("pull" in err.lower() or "network" in err.lower()):
            pytest.skip("cannot build (offline?)")
        assert err is None
        return docker_utils.run_import_check(client, tag)
    finally:
        docker_utils.remove_image(client, tag)


@pytest.mark.docker
def test_real_docker_import_check(tmp_path):
    """A well-formed service passes the import + startup check in the hardened container."""
    assert _real_import_check(tmp_path, MINIMAL_RUN) is None


@pytest.mark.docker
def test_real_docker_startup_check_rejects_uvicorn_import_string(tmp_path):
    """Regression: ``uvicorn.run("run:app")`` imports fine but cannot start as ``python -m sdg_package.run``."""
    bad = MINIMAL_RUN.replace("uvicorn.run(app,", 'uvicorn.run("run:app",')
    assert bad != MINIMAL_RUN
    error = _real_import_check(tmp_path, bad)
    assert error is not None and "run" in error


def test_generator_prompts_forbid_uvicorn_import_string(tmp_path):
    """The run.py prompt tells the model to pass the app object (offline)."""
    script = Script()
    run(tmp_path, script, CreatorConfig(enable_docker=False))
    assert any("uvicorn.run(app" in p and "run:app" in p for p in script.prompts)
    assert any("graph.ainvoke" in p for p in script.prompts)  # async graph must be awaited
    assert any("build_tools(model)" in p for p in script.prompts)  # model is injected, not hard-coded


MINIMAL_RUN = '''
import os
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

app = FastAPI()

class Req(BaseModel):
    n_records: int = 10
    instructions: str = ""

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/generate")
def generate(req: Req):
    return {"records": [{"i": i, "model": os.environ.get("SDG_MODEL", "")} for i in range(req.n_records)]}

if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("SDG_HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8080)))
'''


@pytest.mark.docker
def test_real_docker_serve_and_generate(tmp_path):
    """The hardened container serves /health and /generate on a loopback-published port (skipped without Docker)."""
    try:
        client = docker_utils.get_client(300)
        client.ping()
    except Exception:  # noqa: BLE001
        pytest.skip("Docker not available")
    out = tmp_path / "pkg"
    docker_utils.write_package(out, {"run.py": MINIMAL_RUN})
    (out / "requirements.txt").write_text("fastapi\nuvicorn\n")
    tag = docker_utils.new_image_tag()
    try:
        err = docker_utils.build_image(client, out, tag)
        if err and ("pull" in err.lower() or "network" in err.lower()):
            pytest.skip("cannot build (offline?)")
        assert err is None
        result = docker_utils.serve_and_generate(client, tag, {"SDG_MODEL": "m", "SDG_API_BASE": "http://localhost"}, n_records=7)
        assert result["health_ok"] and result["generate_ok"], result["error"]
        assert len(result["records"]) == 7 and result["records"][0]["model"] == "m"
    finally:
        docker_utils.remove_image(client, tag)
