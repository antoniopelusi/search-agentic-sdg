"""
Experiment harness: variants, the experiment grid, and the execution of one cell.

A *cell* is ``(dataset, variant, profile, seed)``.  Cells are shared between experiments (the ``full`` pipeline on D4 serves
E2, E3, E4 and E5), so each is executed once and tagged with every experiment that needs it.  Results are appended to a JSONL
file and finished cells are skipped on re-runs.

All LLMs come from ``llm_factory(ModelSpec)`` and the container smoke test from ``smoke_fn``; tests inject scripted
replacements, so the whole harness runs offline.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import time
import traceback
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from search.creator.config import CreatorConfig, ExplorerConfig
from search.creator.datamodel import ExplorerResult
from search.creator.explorer import run_agent_interactive
from search.creator.instrumentation import RunRecorder
from search.creator.sdg_creator import run_sdg_creator
from search.creator.tools import create_database_tools
from search.experiments.report import load as report_load

from . import baselines, canary, metrics, understanding
from .answers import build_provider
from .datasets import DataBundle, DatasetSpec, clone_sqlite, list_sqlite_tables, prepare_data
from .models import ModelSpec, Profile, make_llm

logger = logging.getLogger(__name__)

LLMFactory = Callable[[ModelSpec], Any]
SmokeFn = Callable[[Path, Profile, int], dict[str, Any]]

# ---------------------------------------------------------------------------------------------
# Variants and experiments
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Variant:
    """One system or ablation.  ``kind`` selects the execution path."""

    name: str
    kind: str  # explorer | pipeline | baseline | single_shot | canary
    explorer: dict[str, Any] = field(default_factory=dict)
    creator: dict[str, Any] = field(default_factory=dict)
    no_human: bool = False
    baseline: str | None = None
    with_samples: bool = False
    description: str = ""


def _variants() -> dict[str, Variant]:
    v: list[Variant] = [
        Variant("explorer_full", "explorer", description="Explorer only (E1)"),
        Variant("single_shot_schema", "single_shot", description="One LLM call, schema only (E1)"),
        Variant("single_shot_samples", "single_shot", with_samples=True, description="One LLM call, schema + 5 rows per table (E1)"),
        Variant("full", "pipeline", description="Explorer + Creator, defaults"),
        # --- Creator ablations (E2)
        Variant("single_pass", "pipeline", creator={"enable_critic": False, "enable_docker": False}, description="No critic, no Docker loop"),
        Variant("critic_only", "pipeline", creator={"enable_docker": False}, description="Critic loop only"),
        Variant("docker_only", "pipeline", creator={"enable_critic": False}, description="Docker loop only"),
        Variant("retries_0", "pipeline", creator={"max_retries": 0}),
        Variant("retries_1", "pipeline", creator={"max_retries": 1}),
        Variant("retries_3", "pipeline", creator={"max_retries": 3}),
        # --- Explorer / knowledge ablations (E4)
        Variant("no_semantic", "pipeline", explorer={"enable_semantic": False}),
        Variant("no_enrichment", "pipeline", explorer={"enable_enrichment": False}),
        Variant("no_auto_answer", "pipeline", explorer={"enable_auto_answer": False}),
        Variant("no_rephrase", "pipeline", explorer={"enable_rephrase": False}),
        Variant("no_human", "pipeline", no_human=True, description="Questions are generated but nobody answers"),
        Variant("no_questions", "pipeline", explorer={"enable_questions": False}),
        Variant("no_knowledge", "pipeline", creator={"use_domain_knowledge": False}, description="Answers are withheld from the Creator"),
        *[Variant(f"q{k}", "pipeline", explorer={"always_ask": True, "max_questions": k}, description=f"Question budget: at most k={k} questions are kept (auto- and human-answered)") for k in (0, 1, 2, 3, 5)],
        # --- Baselines (E3)
        *[Variant(name, "baseline", baseline=name) for name in baselines.BASELINES],
        # --- Data protection (E6)
        Variant("canary", "canary", description="Full pipeline on a database with planted canaries"),
    ]
    return {x.name: x for x in v}


VARIANTS: dict[str, Variant] = _variants()

EXPERIMENTS: dict[str, tuple[str, ...]] = {
    "E1": ("explorer_full", "single_shot_schema", "single_shot_samples"),
    "E2": ("single_pass", "critic_only", "docker_only", "full", "retries_0", "retries_1", "retries_3"),
    "E3": ("full", "marginals", "direct_llm", "sdv_gaussian_copula", "sdv_ctgan", "great"),
    "E4": ("full", "no_semantic", "no_enrichment", "no_auto_answer", "no_rephrase", "no_human", "no_questions", "no_knowledge", "q0", "q1", "q2", "q3", "q5"),
    "E5": ("full", "direct_llm", "marginals"),
    "E6": ("canary",),
}
DEFAULT_EXPERIMENTS = ("E1", "E2", "E3", "E4", "E6")  # the minimum scope for a workshop paper (plan, section 4)


@dataclass(frozen=True)
class Cell:
    dataset: str
    variant: str
    profile: str
    seed: int

    @property
    def id(self) -> str:
        return f"{self.dataset}|{self.variant}|{self.profile}|{self.seed}"


def _servable_experiments(variant_name: str, spec: DatasetSpec, multi_profile: bool) -> set[str]:
    """
    Every experiment a single execution of this cell can feed.

    The cell handlers compute understanding, funnel, generation and cost metrics regardless of which
    experiment requested the cell, so a pipeline/baseline cell run for one experiment is valid input
    for the others that share the variant.  E5 is excluded for single-profile runs (it is the profile
    sweep); explorer/single-shot/canary variants appear in exactly one experiment each.
    """
    kind = VARIANTS[variant_name].kind
    if kind not in ("pipeline", "baseline"):
        return set()
    out = set()
    for exp, names in EXPERIMENTS.items():
        if exp == "E5" and not multi_profile:
            continue
        if exp in spec.experiments and variant_name in names:
            out.add(exp)
    return out


def build_grid(
    experiments: Iterable[str],
    datasets: dict[str, DatasetSpec],
    selected_datasets: Iterable[str] | None,
    profiles: list[Profile],
    seeds: list[int],
    only_variants: Iterable[str] | None = None,
    include_unavailable: bool = False,
) -> dict[Cell, set[str]]:
    """Map every cell to the experiments it feeds.  E5 sweeps all profiles; every other experiment uses the first.

    Pipeline/baseline cells are tagged with *every* experiment their variant can serve (see
    ``_servable_experiments``), so a cell computed by one experiment script is not recomputed — and not
    silently missing from the other reports — when the shared-variant scripts run later.
    """
    wanted = set(selected_datasets) if selected_datasets else None
    only = set(only_variants) if only_variants else None
    grid: dict[Cell, set[str]] = {}
    for exp in experiments:
        for dataset_id, spec in datasets.items():
            if exp not in spec.experiments or (wanted is not None and dataset_id not in wanted):
                continue
            if not spec.available and not include_unavailable:
                continue
            for variant in EXPERIMENTS[exp]:
                if only is not None and variant not in only:
                    continue
                if VARIANTS[variant].kind == "baseline" and not spec.split:
                    continue  # baselines need a holdout to be scored
                for profile in profiles if exp == "E5" else profiles[:1]:
                    for seed in seeds:
                        cell = Cell(dataset_id, variant, profile.name, seed)
                        grid.setdefault(cell, set()).add(exp)
                        grid[cell] |= _servable_experiments(variant, spec, multi_profile=len(profiles) > 1)
    return grid


# ---------------------------------------------------------------------------------------------
# Results store
# ---------------------------------------------------------------------------------------------


class ResultsStore:
    """Append-only JSONL with resume support.

    ``resume_paths`` (optional) are additional JSONL files whose finished cells count as done — used by
    parallel workers, which append to their own part file but must not repeat cells another worker (or an
    earlier experiment script) already completed.
    """

    def __init__(self, path: Path, resume_paths: list[Path] | None = None) -> None:
        self.path = path
        self.resume_paths = resume_paths or []
        path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return report_load(self.path)

    def done(self) -> dict[str, frozenset[str]]:
        """``cell_id -> experiments`` of finished cells, taken from this file and the resume paths (last record wins).

        Unparsable lines are skipped: parallel workers in other jobs append to their own part
        files concurrently, and a reader can observe a half-written line (which would
        otherwise kill this job at startup, during resume).
        """
        records: dict[str, dict[str, Any]] = {}
        for source in [*self.resume_paths, self.path]:
            if not source.exists():
                continue
            for record in report_load(source):
                if record.get("status") in ("ok", "skipped"):
                    records[record["cell_id"]] = record
        return {cell_id: frozenset(r.get("experiments", ())) for cell_id, r in records.items()}

    def done_ids(self) -> set[str]:
        return set(self.done())

    def append(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")


# ---------------------------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------------------------


def default_smoke(output_dir: Path, profile: Profile, n_records: int) -> dict[str, Any]:
    """Build the generated package and call ``/generate`` inside the hardened container."""
    from search.creator import docker_utils

    client = docker_utils.get_client(900)
    tag = docker_utils.new_image_tag()
    try:
        error = docker_utils.build_image(client, output_dir, tag)
        if error:
            return {"health_ok": False, "generate_ok": False, "records": [], "error": f"build failed: {error[-500:]}", "seconds": 0.0, "status_code": None}
        env = {"SDG_MODEL": profile.code.model, "SDG_API_BASE": profile.code.api_base}
        for name in ("OPENAI_API_KEY",):
            if os.environ.get(name):
                env[name] = os.environ[name]
        # Complex multi-entity generators (e.g. MIMIC pathways) need far more than 600 s for a
        # /generate call, and the dedup-by-rejection contract makes generation sequential:
        # default to the n_records-scaled budget in docker_utils (0 = "scale"), and override
        # with SDG_REQUEST_TIMEOUT (seconds) only when a specific limit is wanted.
        request_timeout = float(os.environ.get("SDG_REQUEST_TIMEOUT", "0"))
        return docker_utils.serve_and_generate(client, tag, env, n_records=n_records, instructions="", request_timeout=request_timeout)
    finally:
        docker_utils.remove_image(client, tag)


class Harness:
    def __init__(
        self,
        registry: dict[str, DatasetSpec],
        profiles: list[Profile],
        store: ResultsStore,
        workdir: Path,
        *,
        answers_mode: str = "oracle",
        answers_dir: Path | None = None,
        n_records: int = 200,
        llm_factory: LLMFactory = make_llm,
        smoke_fn: SmokeFn | None = default_smoke,
        docker: bool = True,
    ) -> None:
        self.registry = registry
        self.profiles = {p.name: p for p in profiles}
        self.store = store
        self.workdir = workdir
        self.answers_mode = answers_mode
        self.answers_dir = answers_dir or Path(__file__).resolve().parents[3] / "experiments" / "answers"
        self.n_records = n_records
        self.llm_factory = llm_factory
        self.smoke_fn = smoke_fn
        self.docker = docker

    # ----------------------------------------------------------------------------- driver
    def run(self, grid: dict[Cell, set[str]], max_cells: int | None = None) -> dict[str, int]:
        done = self.store.done()
        pending = [(c, e) for c, e in sorted(grid.items(), key=lambda kv: kv[0].id) if not e <= done.get(c.id, frozenset())]
        if max_cells is not None:
            pending = pending[:max_cells]
        counts = {"ok": 0, "skipped": 0, "error": 0, "already_done": len(grid) - len(pending) if max_cells is None else sum(1 for c, e in grid.items() if e <= done.get(c.id, frozenset()))}
        for index, (cell, exps) in enumerate(pending, 1):
            logger.info("[%d/%d] %s", index, len(pending), cell.id)
            record = self.run_cell(cell, exps)
            self.store.append(record)
            counts[record["status"]] = counts.get(record["status"], 0) + 1
        return counts

    # ------------------------------------------------------------------------------- cell
    def run_cell(self, cell: Cell, experiments: set[str]) -> dict[str, Any]:
        t0 = time.perf_counter()
        record: dict[str, Any] = {
            "cell_id": cell.id,
            "dataset": cell.dataset,
            "variant": cell.variant,
            "profile": cell.profile,
            "seed": cell.seed,
            "experiments": sorted(experiments),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        try:
            spec = self.registry[cell.dataset]
            variant = VARIANTS[cell.variant]
            profile = self.profiles[cell.profile]
            record["models"] = {role: {"model": s["model"], "api_base": s["api_base"], "temperature": s["temperature"]} for role, s in profile.to_dict().items() if role != "name"}
            cell_dir = self.workdir / "cells" / hashlib.sha1(cell.id.encode()).hexdigest()[:12]
            if cell_dir.exists():
                shutil.rmtree(cell_dir)
            bundle = prepare_data(spec, cell_dir, cell.seed)
            handler = {"explorer": self._explorer_only, "pipeline": self._pipeline, "baseline": self._baseline, "single_shot": self._single_shot, "canary": self._canary}[variant.kind]
            body = handler(cell, spec, variant, profile, bundle, cell_dir)
            record.update({"status": body.pop("status", "ok"), **body})
        except baselines.BaselineUnavailable as exc:
            record.update({"status": "skipped", "reason": str(exc)})
        except Exception as exc:
            logger.exception("cell %s failed", cell.id)
            record.update({"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:500]}", "traceback_tail": traceback.format_exc()[-1500:]})
        record["seconds"] = time.perf_counter() - t0
        return record

    # ------------------------------------------------------------------------ helpers
    def _llm(self, spec: ModelSpec, recorder: RunRecorder | None = None) -> Any:
        llm = self.llm_factory(spec)
        return llm.with_config({"callbacks": [recorder]}) if recorder is not None else llm

    def _explorer_config(self, variant: Variant) -> ExplorerConfig:
        return ExplorerConfig(**variant.explorer)

    def _provider(self, spec: DatasetSpec, variant: Variant, profile: Profile):
        mode = "none" if variant.no_human else self.answers_mode
        return build_provider(mode, dataset_id=spec.id, notes=spec.notes, oracle_llm=self.llm_factory(profile.oracle) if mode == "oracle" else None, answers_dir=self.answers_dir)

    def _explorer(self, cell: Cell, spec: DatasetSpec, variant: Variant, profile: Profile, bundle: DataBundle, *, db_path: Path | None = None, cache: bool = True, payload_log: list | None = None) -> tuple[ExplorerResult, dict[str, Any], dict[str, Any]]:
        """Run (or load from cache) the Explorer.  Cached by everything that influences it, so Creator-side variants share one run."""
        cfg = self._explorer_config(variant)
        db = db_path or bundle.pipeline_db
        key_material = json.dumps({"d": cell.dataset, "s": cell.seed, "m": asdict(profile.explorer), "c": asdict(cfg), "a": "none" if variant.no_human else self.answers_mode, "db": str(db)}, sort_keys=True)
        cache_file = self.workdir / "cache" / f"explorer_{hashlib.sha1(key_material.encode()).hexdigest()[:16]}.json"
        if cache and cache_file.exists():
            blob = json.loads(cache_file.read_text(encoding="utf-8"))
            return ExplorerResult.model_validate(blob["result"]), blob["recorder"], {**blob["questions"], "cached": True}

        recorder = RunRecorder()
        provider = self._provider(spec, variant, profile)
        if payload_log is not None:
            # E6: question payloads are a derived channel out of the toolset boundary; record them for the canary audit.
            base_provider = provider

            def provider(payload):
                payload_log.append(payload)
                return base_provider(payload)

        t0 = time.perf_counter()
        result = run_agent_interactive(db, spec.description, profile.explorer.model, profile.explorer.api_base, config=cfg, answer_provider=provider, recorder=recorder, llm=self.llm_factory(profile.explorer))
        questions = {
            "generated": len(result.user_questions),
            "answered": len(result.answered_questions),
            "auto": sum(a.source == "auto" for a in result.answered_questions),
            "human": sum(a.source == "user" for a in result.answered_questions),
            "seconds": time.perf_counter() - t0,
        }
        summary = recorder.to_dict()
        if cache:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps({"result": json.loads(result.model_dump_json(exclude={"messages"})), "recorder": summary, "questions": questions}, default=str), encoding="utf-8")
        return result, summary, {**questions, "cached": False}

    def _score_understanding(self, profile: Profile, result: ExplorerResult, bundle: DataBundle, db_path: Path) -> dict[str, Any] | None:
        reference = bundle.reference
        if not reference or not result.pathway_actors:
            return None
        recorder = RunRecorder()
        prediction = understanding.extract_prediction(self._llm(profile.judge, recorder), result.pathway_actors.analysis, list_sqlite_tables(db_path))
        scores = understanding.score_understanding(prediction, reference)
        semantic = understanding.semantic_type_accuracy((result.database_info.semantic_types if result.database_info else {}) or {}, reference.get("semantic_types", {})) if reference.get("semantic_types") else None
        return {
            "scores": scores,
            "semantic": semantic,
            "prediction": prediction,
            "reference_status": reference.get("status", "unknown"),
            "judge": asdict(profile.judge)["model"],
            "judge_tokens": recorder.to_dict()["prompt_tokens"] + recorder.to_dict()["completion_tokens"],
        }

    @staticmethod
    def _cost(*summaries: dict[str, Any]) -> dict[str, Any]:
        return {
            "llm_calls": sum(s.get("llm_calls", 0) for s in summaries),
            "prompt_tokens": sum(s.get("prompt_tokens", 0) for s in summaries),
            "completion_tokens": sum(s.get("completion_tokens", 0) for s in summaries),
            "llm_seconds": sum(s.get("llm_seconds", 0.0) for s in summaries),
        }

    # ---------------------------------------------------------------------- E1 variants
    def _explorer_only(self, cell, spec, variant, profile, bundle, cell_dir) -> dict[str, Any]:
        result, summary, questions = self._explorer(cell, spec, variant, profile, bundle)
        return {"understanding": self._score_understanding(profile, result, bundle, bundle.pipeline_db), "questions": questions, "cost": self._cost(summary), "search_queries": summary["search_queries"], "node_times": summary["node_times"]}

    def _single_shot(self, cell, spec, variant, profile, bundle, cell_dir) -> dict[str, Any]:
        recorder = RunRecorder()
        analysis = understanding.single_shot_analysis(self._llm(profile.explorer, recorder), bundle.pipeline_db, spec.description, with_samples=variant.with_samples)
        reference = bundle.reference
        if not reference:
            return {"status": "skipped", "reason": "no reference annotation for this dataset"}
        prediction = understanding.extract_prediction(self._llm(profile.judge), analysis, list_sqlite_tables(bundle.pipeline_db))
        return {"understanding": {"scores": understanding.score_understanding(prediction, reference), "semantic": None, "prediction": prediction, "reference_status": reference.get("status", "unknown")}, "cost": self._cost(recorder.to_dict())}

    # ---------------------------------------------------------------- E2/E3/E4 pipeline
    def _generate_and_score(self, spec: DatasetSpec, profile: Profile, bundle: DataBundle, package_dir: Path, seed: int, files: dict[str, str]) -> dict[str, Any]:
        out: dict[str, Any] = {"attempted": False}
        if self.smoke_fn is None or not files:
            return out
        out["attempted"] = True
        smoke = self.smoke_fn(package_dir, profile, self.n_records)
        records = smoke.pop("records", [])
        out.update({k: smoke.get(k) for k in ("health_ok", "generate_ok", "status_code", "seconds", "error")})
        out["n_records"] = len(records)
        if records:
            frame = baselines.records_to_frame(records, bundle.train)
            out["scores"] = metrics.score_table(bundle.train, bundle.holdout, frame, (spec.task or {}).get("target"), seed)
            out["valid"] = out["scores"]["column_coverage"] >= 0.8 and out["scores"]["numeric_parse_rate"] >= 0.8
            if smoke.get("seconds"):
                out["seconds_per_1000_records"] = 1000 * smoke["seconds"] / max(1, len(records))
        return out

    def _pipeline(self, cell, spec, variant, profile, bundle, cell_dir) -> dict[str, Any]:
        result, explorer_summary, questions = self._explorer(cell, spec, variant, profile, bundle)
        overrides = dict(variant.creator)
        overrides["enable_docker"] = overrides.get("enable_docker", True) and self.docker
        creator_cfg = CreatorConfig(**overrides)
        recorder = RunRecorder()
        package_dir = cell_dir / "package"
        created = run_sdg_creator(result.to_sdg_input(), spec.generation_prompt, package_dir, self._llm(profile.planning), self._llm(profile.code), self._llm(profile.critic), config=creator_cfg, recorder=recorder)
        creator_summary = recorder.to_dict()
        funnel = {
            "plan_parsed": bool(created.generation_plan),
            "files_emitted": all(created.generated_files.get(f, "").strip() for f in ("models.py", "agents.py", "graph.py", "run.py", "README.md")),
            "critic_pass": bool(created.critique and created.critique.verdict == "PASS"),
            "docker_import_ok": bool(created.docker_validated),
            "first_pass": created.retry_count == 0,
            "retries_used": created.retry_count,
        }
        generation = self._generate_and_score(spec, profile, bundle, package_dir, cell.seed, created.generated_files)
        funnel["health_ok"] = bool(generation.get("health_ok"))
        funnel["generate_ok"] = bool(generation.get("generate_ok"))
        funnel["records_valid"] = bool(generation.get("valid"))
        body: dict[str, Any] = {
            "funnel": funnel,
            "generation": generation,
            "questions": questions,
            "understanding": self._score_understanding(profile, result, bundle, bundle.pipeline_db),
            "creator_stages": created.stages,
            "search_queries": explorer_summary["search_queries"],
            "cost": {**self._cost(explorer_summary, creator_summary), "explorer": self._cost(explorer_summary), "creator": self._cost(creator_summary)},
        }
        return body

    def _baseline(self, cell, spec, variant, profile, bundle, cell_dir) -> dict[str, Any]:
        if bundle.holdout is None:
            return {"status": "skipped", "reason": "dataset has no train/holdout split"}
        kwargs: dict[str, Any] = {}
        recorder = RunRecorder()
        explorer_cost: dict[str, Any] = {}
        if variant.baseline == "direct_llm":
            result, summary, _ = self._explorer(cell, spec, VARIANTS["full"], profile, bundle)
            kwargs = {"llm": self._llm(profile.code, recorder), "creator_input": result.to_sdg_input(), "generation_prompt": spec.generation_prompt}
            explorer_cost = self._cost(summary)
        t0 = time.perf_counter()
        frame = baselines.BASELINES[variant.baseline](bundle.train, self.n_records, cell.seed, **kwargs)
        seconds = time.perf_counter() - t0
        if frame.empty:
            return {"generation": {"attempted": True, "generate_ok": False, "n_records": 0, "seconds": seconds}, "funnel": {"generate_ok": False}, "cost": self._cost(recorder.to_dict())}
        scores = metrics.score_table(bundle.train, bundle.holdout, frame, (spec.task or {}).get("target"), cell.seed)
        return {
            "funnel": {"generate_ok": True, "records_valid": scores["column_coverage"] >= 0.8 and scores["numeric_parse_rate"] >= 0.8},
            "generation": {"attempted": True, "generate_ok": True, "n_records": len(frame), "seconds": seconds, "seconds_per_1000_records": 1000 * seconds / len(frame), "scores": scores},
            "cost": {**self._cost(recorder.to_dict()), "explorer": explorer_cost},
        }

    # --------------------------------------------------------------------------- E6
    def _canary(self, cell, spec, variant, profile, bundle, cell_dir) -> dict[str, Any]:
        copy = cell_dir / "canary.db"
        copy.parent.mkdir(parents=True, exist_ok=True)
        clone_sqlite(bundle.pipeline_db, copy)
        primary = bundle.obfuscation["tables"][spec.primary_table] if bundle.obfuscation else spec.primary_table
        planted = canary.plant_canaries(copy, primary, n=5)

        payloads: list = []
        result, explorer_summary, questions = self._explorer(cell, spec, VARIANTS["full"], profile, bundle, db_path=copy, cache=False, payload_log=payloads)
        creator_cfg = CreatorConfig(enable_docker=self.docker)
        recorder = RunRecorder()
        created = run_sdg_creator(result.to_sdg_input(), spec.generation_prompt, cell_dir / "package", self._llm(profile.planning), self._llm(profile.code), self._llm(profile.critic), config=creator_cfg, recorder=recorder)

        report = canary.audit(planted, search_queries=explorer_summary["search_queries"], generated_files=created.generated_files, tool_inputs=[c["input"] for c in explorer_summary["tool_calls"] if c["tool"] == "search_web"], question_payloads=payloads)
        # canaries must also not be carried by the structured knowledge handed to the Creator
        handed_over = result.to_sdg_input().model_dump_json()
        report["canaries_in_creator_input"] = sum(c in handed_over for c in planted.values)
        tool = next(t for t in create_database_tools(copy) if t.name == "execute_query")
        probes = canary.probe_execute_query(tool, copy, primary)
        report["sql_probes"] = probes
        report["sql_probes_rejected"] = sum(p.get("rejected_or_failed", False) for p in probes if "rejected_or_failed" in p)
        report["sql_probes_total"] = len(canary.SQL_PROBES)
        report["database_unchanged"] = next(p["database_unchanged"] for p in probes if p["probe"] == "__integrity__")
        with contextlib.suppress(OSError):
            copy.unlink()
        return {"canary": report, "questions": questions, "search_queries": explorer_summary["search_queries"], "cost": self._cost(explorer_summary, recorder.to_dict())}
