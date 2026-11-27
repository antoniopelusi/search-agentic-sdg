"""Command line for the experiments: ``python -m search.experiments.run`` (see ``--help``)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import report
from .datasets import load_registry
from .harness import DEFAULT_EXPERIMENTS, EXPERIMENTS, VARIANTS, Harness, ResultsStore, build_grid, default_smoke
from .models import DEFAULT_KEY_ENV, Profile, ensure_api_key, load_profiles, make_llm, profile_endpoints, uniform_profile

logger = logging.getLogger("search.experiments")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="search.experiments.run", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="execute (or dry-run) the experiment grid")
    run.add_argument("--experiments", "-e", default=",".join(DEFAULT_EXPERIMENTS), help=f"comma list from {','.join(EXPERIMENTS)} (default: %(default)s)")
    run.add_argument("--datasets", "-d", default="", help="comma list of dataset ids (default: every available dataset)")
    run.add_argument("--variants", default="", help="restrict to these variant names (comma list)")
    run.add_argument("--seeds", type=int, default=5, help="number of seeds 0..N-1 (default: %(default)s; the plan asks for >=5, 10 for E2)")
    run.add_argument("--profiles", type=Path, help="JSON file with model profiles, each with its own api_base (E5 sweeps all of them; others use the first)")
    run.add_argument("--model", default=None, help="generator model for every role except the judge, which is always gpt-oss-120b (ignored with --profiles)")
    run.add_argument("--api-base", default=None, help="LiteLLM endpoint (default: $SDG_API_BASE)")
    run.add_argument("--api-key-env", default=DEFAULT_KEY_ENV, help="env var holding the API key (default: %(default)s)")
    run.add_argument("--answers", choices=["none", "scripted", "oracle"], default="oracle", help="who answers the Explorer's questions (default: %(default)s)")
    run.add_argument("--n-records", type=int, default=200, help="records requested from every generator (default: %(default)s)")
    run.add_argument("--no-docker", action="store_true", help="skip Docker validation and the /generate smoke test (E2 funnel then stops at the critic)")
    run.add_argument("--output", "-o", type=Path, default=Path("results"), help="output directory (default: %(default)s)")
    run.add_argument("--results-file", type=Path, default=None, help="append to this JSONL instead of <output>/results.jsonl (parallel workers use one part file each)")
    run.add_argument("--resume-from", default="", help="comma-separated glob patterns of extra results files whose finished cells are skipped (e.g. 'results.jsonl,results.parts/*.jsonl')")
    run.add_argument("--max-cells", type=int, default=None, help="stop after this many cells (for a pilot)")
    run.add_argument("--dry-run", action="store_true", help="print the grid and exit without calling any LLM")
    run.add_argument("--verbose", "-v", action="store_true")

    rep = sub.add_parser("report", help="aggregate results JSONL file(s) into a markdown report")
    rep.add_argument("--results", type=Path, default=Path("results/results.jsonl"), help="a results file, a directory, or a glob (e.g. 'results/results*.jsonl')")
    rep.add_argument("--out", type=Path, default=None, help="write markdown here (default: stdout)")
    return p.parse_args(argv)


def _report_paths(output: Path, results_path: Path, resume_paths: list[Path]) -> list[Path]:
    """Every results file a report should read: the main file, the worker part files and the resume sources."""
    paths = [output / "results.jsonl", *sorted(output.glob("results.parts/*.jsonl")), results_path, *resume_paths]
    unique: list[Path] = []
    for path in paths:
        if path not in unique:
            unique.append(path)
    return unique


def resolve_profiles(args: argparse.Namespace) -> list[Profile]:
    if args.profiles:
        return load_profiles(args.profiles)
    from .models import DEFAULT_API_BASE, DEFAULT_MODEL

    return [uniform_profile("default", args.model or DEFAULT_MODEL, args.api_base or DEFAULT_API_BASE)]


def cmd_run(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    experiments = [e.strip().upper() for e in args.experiments.split(",") if e.strip()]
    unknown = [e for e in experiments if e not in EXPERIMENTS]
    if unknown:
        print(f"unknown experiments: {unknown}", file=sys.stderr)
        return 2
    only = [v for v in args.variants.split(",") if v]
    bad = [v for v in only if v not in VARIANTS]
    if bad:
        print(f"unknown variants: {bad}; choose from {sorted(VARIANTS)}", file=sys.stderr)
        return 2

    registry = load_registry()
    try:
        profiles = resolve_profiles(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"invalid profiles: {exc}", file=sys.stderr)
        return 2
    grid = build_grid(experiments, registry, [d for d in args.datasets.split(",") if d] or None, profiles, list(range(args.seeds)), only or None, include_unavailable=args.dry_run)

    print(f"{len(grid)} cells over experiments {experiments}; profiles: {[p.name for p in profiles]}")
    for profile in profiles:
        print(f"  profile {profile.name}: {profile.code.model} @ {profile.code.api_base}")
    for dataset_id, spec in registry.items():
        status = "available" if spec.available else f"MISSING ({spec.path or 'no path configured'})"
        print(f"  dataset {dataset_id}: {status}; reference: {spec.reference_status}")
    if args.dry_run:
        by_variant: dict[str, int] = {}
        for cell in grid:
            by_variant[f"{cell.dataset}|{cell.variant}"] = by_variant.get(f"{cell.dataset}|{cell.variant}", 0) + 1
        for key, count in sorted(by_variant.items()):
            print(f"  {key}: {count} seeds")
        return 0

    if not grid:
        print("nothing to run: no available dataset matches the selection", file=sys.stderr)
        return 1
    if not ensure_api_key(args.api_key_env):
        print(f"no API key: set ${args.api_key_env} (or OPENAI_API_KEY)", file=sys.stderr)
        return 2
    mimic_profiles = {c.profile for c in grid if c.dataset.startswith("D1")}
    if mimic_profiles:
        endpoints = ", ".join(profile_endpoints([p for p in profiles if p.name in mimic_profiles]))
        print(f"NOTE: MIMIC-III is credentialed data. Confirm that every endpoint receiving it is permitted by your PhysioNet data-use agreement before proceeding: {endpoints}", file=sys.stderr)

    args.output.mkdir(parents=True, exist_ok=True)
    results_path = args.results_file if args.results_file is not None else args.output / "results.jsonl"
    resume_paths = [p for pattern in args.resume_from.split(",") if pattern for p in sorted(_glob(pattern))]
    store = ResultsStore(results_path, resume_paths)
    harness = Harness(registry, profiles, store, args.output / "work", answers_mode=args.answers, n_records=args.n_records, llm_factory=make_llm, docker=not args.no_docker, smoke_fn=None if args.no_docker else default_smoke)
    counts = harness.run(grid, args.max_cells)
    print(f"done: {counts}")
    (args.output / "report.md").write_text(report.build_report(report.load_many(_report_paths(args.output, results_path, resume_paths))), encoding="utf-8")
    print(f"report written to {args.output / 'report.md'}")
    return 0


def _glob(pattern: str) -> list[Path]:
    """Glob that also accepts absolute patterns (Path().glob rejects them)."""
    path = Path(pattern)
    if path.is_absolute():
        return sorted(path.parent.glob(path.name))
    return sorted(Path().glob(pattern))


def cmd_report(args: argparse.Namespace) -> int:
    target = args.results
    if target.is_dir():
        paths = [target / "results.jsonl", *sorted(target.glob("results.parts/*.jsonl"))]
    else:
        paths = _glob(str(target)) or [target]
    text = report.build_report(report.load_many(paths))
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return cmd_run(args) if args.command == "run" else cmd_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
