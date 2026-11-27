"""
Aggregation of the JSONL results into the tables the paper needs: mean +- std, bootstrap 95% CIs and paired Wilcoxon tests.

Every statistic is computed over *seeds* (runs of the same configuration); cells that errored or were skipped are counted
and reported, never silently dropped.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


def get_path(record: dict[str, Any], dotted: str) -> Any:
    """``get_path(r, "generation.scores.ks_mean")``; ``None`` if any segment is missing."""
    cur: Any = record
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isnan(value)


def bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    if len(arr) == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def summarise(values: list[Any]) -> dict[str, float]:
    clean = [float(v) for v in values if _is_number(v)]
    if not clean:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    lo, hi = bootstrap_ci(clean)
    return {"n": len(clean), "mean": float(np.mean(clean)), "std": float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0, "ci_low": lo, "ci_high": hi}


def paired_wilcoxon(a: dict[int, float], b: dict[int, float]) -> dict[str, float]:
    """Wilcoxon signed-rank on matching seeds.  Needs >= 6 pairs with some non-zero difference for a meaningful p-value."""
    seeds = sorted(set(a) & set(b))
    x, y = np.array([a[s] for s in seeds]), np.array([b[s] for s in seeds])
    out = {"pairs": float(len(seeds)), "mean_diff": float(np.mean(x - y)) if len(seeds) else float("nan"), "p": float("nan")}
    if len(seeds) >= 6 and np.any(x != y):
        out["p"] = float(stats.wilcoxon(x, y).pvalue)
    return out


def load(path: Path) -> list[dict[str, Any]]:
    """Parse one results JSONL file, tolerating a partially-written last line.

    Concurrent workers append to their own part files; a reader can observe a half-written
    line, which must be skipped (and warned about) rather than crash the report.
    """
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            logging.getLogger(__name__).warning("skipping unparsable line in %s (concurrent write?)", path)
    return records


def load_many(paths: list[Path]) -> list[dict[str, Any]]:
    """
    Load several results files (main + parallel-worker parts) as one record list.

    A cell can legitimately appear more than once — e.g. an old record with a narrower experiment tag
    followed by a re-run with the full tag — so duplicates are collapsed by ``cell_id``, last wins.
    """
    by_id: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        for record in load(path):
            by_id[record["cell_id"]] = record
    return list(by_id.values())


def status_table(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Number of ok/skipped/error cells per (dataset|variant), so missing data is visible."""
    table: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in records:
        table[f"{r['dataset']}|{r['variant']}"][r["status"]] += 1
    return {k: dict(v) for k, v in table.items()}


def group(records: list[dict[str, Any]], experiment: str | None = None) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Group *ok* records by (dataset, variant, profile) for one experiment."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("status") != "ok" or (experiment and experiment not in r.get("experiments", [])):
            continue
        groups[(r["dataset"], r["variant"], r["profile"])].append(r)
    return groups


# What each experiment reports: (column label, dotted path in the record).
E1_METRICS = [
    ("actor_f1", "understanding.scores.actor.f1"),
    ("actor_P", "understanding.scores.actor.precision"),
    ("actor_R", "understanding.scores.actor.recall"),
    ("table_acc", "understanding.scores.actor_table_accuracy"),
    ("rel_f1", "understanding.scores.relationship.f1"),
    ("sem_acc", "understanding.semantic.accuracy"),
    ("sem_cov", "understanding.semantic.coverage"),
]
E2_FUNNEL = ["plan_parsed", "files_emitted", "critic_pass", "docker_import_ok", "health_ok", "generate_ok", "records_valid", "first_pass"]
E3_METRICS = [
    ("ks", "generation.scores.ks_mean"),
    ("tvd", "generation.scores.tvd_mean"),
    ("corr_dist", "generation.scores.correlation_distance"),
    ("range_viol", "generation.scores.range_violation_rate"),
    ("tstr_ratio", "generation.scores.utility.ratio"),
    ("dcr_ratio", "generation.scores.privacy.dcr_ratio"),
    ("mia_auc", "generation.scores.privacy.mia_auc"),
    ("exact_copy", "generation.scores.exact_copy_rate"),
    ("dup", "generation.scores.duplicate_rate"),
    ("sec/1k", "generation.seconds_per_1000_records"),
    ("tokens", "cost.prompt_tokens"),
]


def metric_table(records: list[dict[str, Any]], experiment: str, metrics: list[tuple[str, str]]) -> list[dict[str, Any]]:
    rows = []
    for (dataset, variant, profile), items in sorted(group(records, experiment).items()):
        row: dict[str, Any] = {"dataset": dataset, "variant": variant, "profile": profile, "runs": len(items)}
        for label, path in metrics:
            row[label] = summarise([get_path(r, path) for r in items])
        rows.append(row)
    return rows


def funnel_table(records: list[dict[str, Any]], experiment: str = "E2") -> list[dict[str, Any]]:
    rows = []
    for (dataset, variant, profile), items in sorted(group(records, experiment).items()):
        row: dict[str, Any] = {"dataset": dataset, "variant": variant, "profile": profile, "runs": len(items)}
        for stage in E2_FUNNEL:
            row[stage] = sum(bool(get_path(r, f"funnel.{stage}")) for r in items) / len(items)
        row["retries"] = summarise([get_path(r, "funnel.retries_used") for r in items])
        row["tokens"] = summarise([(get_path(r, "cost.prompt_tokens") or 0) + (get_path(r, "cost.completion_tokens") or 0) for r in items if get_path(r, "cost.prompt_tokens") is not None])
        rows.append(row)
    return rows


def paired_against(records: list[dict[str, Any]], reference_variant: str, path: str, experiment: str) -> list[dict[str, Any]]:
    """Paired comparison of every variant against ``reference_variant`` on one metric (matched on dataset, profile and seed)."""
    by_key: dict[tuple[str, str, str], dict[int, float]] = defaultdict(dict)
    for (dataset, variant, profile), items in group(records, experiment).items():
        for r in items:
            value = get_path(r, path)
            if _is_number(value):
                by_key[(dataset, variant, profile)][r["seed"]] = float(value)
    rows = []
    for (dataset, variant, profile), values in sorted(by_key.items()):
        if variant == reference_variant:
            continue
        ref = by_key.get((dataset, reference_variant, profile))
        if ref:
            rows.append({"dataset": dataset, "variant": variant, "vs": reference_variant, "metric": path, **paired_wilcoxon(values, ref)})
    return rows


def canary_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for (dataset, _variant, _profile), items in sorted(group(records, "E6").items()):
        reports = [r["canary"] for r in items if "canary" in r]
        rows.append(
            {
                "dataset": dataset,
                "runs": len(reports),
                "search_queries_total": sum(c["search_queries"] for c in reports),
                "queries_with_canary": sum(c["queries_with_canary"] for c in reports),
                "files_with_canary": sum(len(c["files_with_canary"]) for c in reports),
                "canaries_in_creator_input": sum(c.get("canaries_in_creator_input", 0) for c in reports),
                "question_payloads_with_canary": sum(c.get("question_payloads_with_canary", 0) for c in reports),
                "sql_probes_rejected": f"{sum(c['sql_probes_rejected'] for c in reports)}/{sum(c['sql_probes_total'] for c in reports)}",
                "database_unchanged": all(c["database_unchanged"] for c in reports),
            }
        )
    return rows


def _fmt(cell: Any) -> str:
    if isinstance(cell, dict) and "mean" in cell:
        if cell["n"] == 0:
            return "n/a"
        return f"{cell['mean']:.3f} ± {cell['std']:.3f} [{cell['ci_low']:.3f}, {cell['ci_high']:.3f}] (n={cell['n']})"
    if isinstance(cell, float):
        return f"{cell:.3f}"
    return str(cell)


def to_markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_no data_\n"
    columns = list(rows[0])
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines += ["| " + " | ".join(_fmt(r.get(c)) for c in columns) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def build_report(records: list[dict[str, Any]]) -> str:
    """Markdown report with one section per experiment (only sections that have data)."""
    parts = ["# Experiment report\n", f"{len(records)} cell records.  Format: mean ± std [95% bootstrap CI] (n runs).\n", "## Run status (ok / skipped / error per dataset|variant)\n"]
    parts.append(to_markdown([{"cell": k, **v} for k, v in sorted(status_table(records).items())]))
    sections = [
        ("E1 — dataset understanding", metric_table(records, "E1", E1_METRICS)),
        ("E2 — creator funnel (share of runs reaching each stage)", funnel_table(records, "E2")),
        ("E3 — generated-data quality", metric_table(records, "E3", E3_METRICS)),
        ("E4 — ablations: understanding", metric_table(records, "E4", E1_METRICS)),
        ("E4 — ablations: generated-data quality", metric_table(records, "E4", E3_METRICS)),
        ("E5 — generalisation", metric_table(records, "E5", E3_METRICS)),
        ("E6 — data protection", canary_table(records)),
    ]
    for title, rows in sections:
        if rows:
            parts += [f"## {title}\n", to_markdown(rows)]
    paired = paired_against(records, "full", "generation.scores.ks_mean", "E4") + paired_against(records, "full", "understanding.scores.actor.f1", "E4")
    if paired:
        parts += ["## E4 — paired Wilcoxon vs `full` (p is NaN with fewer than 6 matched seeds)\n", to_markdown(paired)]
    return "\n".join(parts)
