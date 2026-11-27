"""
E1 metrics: how well does an analysis recover the reference actors, relationships and semantic types?

The Explorer reports its actors as free text.  :func:`extract_prediction` turns that text into a structured
prediction with an LLM (a model *different from the Explorer's* should be used, see the plan); the matching
and scoring below are deterministic so every number is reproducible from the stored prediction.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from search.creator.utils import extract_json, message_text


@dataclass(frozen=True)
class PRF:
    precision: float
    recall: float
    f1: float
    tp: int = 0
    predicted: int = 0
    reference: int = 0

    def to_dict(self) -> dict[str, float]:
        return {"precision": self.precision, "recall": self.recall, "f1": self.f1, "tp": self.tp, "predicted": self.predicted, "reference": self.reference}


def prf(tp: int, predicted: int, reference: int) -> PRF:
    precision = tp / predicted if predicted else 0.0
    recall = tp / reference if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return PRF(precision, recall, f1, tp, predicted, reference)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _norm_table(name: str) -> str:
    return _norm(name).replace(" ", "")


# ---------------------------------------------------------------------------
# Structured prediction from free text
# ---------------------------------------------------------------------------

_EXTRACT_SYSTEM = SystemMessage(
    content=(
        "You convert an analyst's free-text description of a dataset into JSON. Output ONLY a JSON object:\n"
        '{"actors": [{"name": str, "tables": [str]}], "relationships": [{"source": str, "target": str}]}\n'
        "Rules: use only table names from the provided list; an actor lists the tables that represent it; a relationship connects two "
        "actor names that appear in 'actors' and means the source actor references or depends on the target actor. "
        "Do not invent actors or relationships that the text does not state."
    )
)


def extract_prediction(llm: Any, analysis: str, table_names: list[str]) -> dict[str, Any]:
    """Structure ``analysis`` into ``{"actors": [...], "relationships": [...]}`` (empty prediction on unparsable output)."""
    user = HumanMessage(content=f"TABLES: {json.dumps(table_names)}\n\nANALYSIS:\n{analysis[:12000]}")
    try:
        data = extract_json(message_text(llm.invoke([_EXTRACT_SYSTEM, user])))
    except ValueError:
        return {"actors": [], "relationships": [], "parse_error": True}
    if not isinstance(data, dict):
        return {"actors": [], "relationships": [], "parse_error": True}
    actors = [a for a in data.get("actors", []) if isinstance(a, dict) and a.get("name")]
    rels = [r for r in data.get("relationships", []) if isinstance(r, dict) and r.get("source") and r.get("target")]
    return {"actors": actors, "relationships": rels}


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _actor_matches(pred: dict[str, Any], ref: dict[str, Any]) -> bool:
    """A predicted actor matches a reference actor on table overlap, or on a normalised name/alias match."""
    pred_tables = {_norm_table(t) for t in pred.get("tables", [])}
    ref_tables = {_norm_table(t) for t in ref.get("tables", [])}
    if pred_tables and ref_tables and pred_tables & ref_tables:
        return True
    names = {_norm(ref["name"]), *(_norm(a) for a in ref.get("aliases", []))}
    return _norm(pred["name"]) in names


def match_actors(pred_actors: list[dict[str, Any]], ref_actors: list[dict[str, Any]]) -> dict[int, int]:
    """
    One-to-one greedy assignment ``pred index -> ref index``.

    Pairs with the largest table overlap are assigned first so that a coarse predicted actor does not steal a
    reference actor from a more specific one.
    """
    scored: list[tuple[int, int, int]] = []
    for i, p in enumerate(pred_actors):
        p_tables = {_norm_table(t) for t in p.get("tables", [])}
        for j, r in enumerate(ref_actors):
            if _actor_matches(p, r):
                overlap = len(p_tables & {_norm_table(t) for t in r.get("tables", [])})
                scored.append((overlap, i, j))
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_p: set[int] = set()
    used_r: set[int] = set()
    assignment: dict[int, int] = {}
    for _overlap, i, j in scored:
        if i not in used_p and j not in used_r:
            assignment[i] = j
            used_p.add(i)
            used_r.add(j)
    return assignment


def score_understanding(prediction: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Actor P/R/F1, actor->table accuracy and (undirected) relationship P/R/F1."""
    pred_actors, ref_actors = prediction.get("actors", []), reference.get("actors", [])
    assignment = match_actors(pred_actors, ref_actors)
    actor = prf(len(assignment), len(pred_actors), len(ref_actors))

    # table mapping: of the matched actors, how many reference tables does the prediction cover?
    covered = total = 0
    for i, j in assignment.items():
        ref_tables = {_norm_table(t) for t in ref_actors[j].get("tables", [])}
        pred_tables = {_norm_table(t) for t in pred_actors[i].get("tables", [])}
        covered += len(ref_tables & pred_tables)
        total += len(ref_tables)
    table_accuracy = covered / total if total else 0.0

    pred_to_ref = {_norm(pred_actors[i]["name"]): j for i, j in assignment.items()}
    pred_edges: set[frozenset[int]] = set()
    for rel in prediction.get("relationships", []):
        a, b = pred_to_ref.get(_norm(str(rel["source"]))), pred_to_ref.get(_norm(str(rel["target"])))
        if a is not None and b is not None and a != b:
            pred_edges.add(frozenset((a, b)))
    name_to_idx = {_norm(a["name"]): k for k, a in enumerate(ref_actors)}
    ref_edges = {frozenset((name_to_idx[_norm(r["source"])], name_to_idx[_norm(r["target"])])) for r in reference.get("relationships", []) if _norm(r["source"]) in name_to_idx and _norm(r["target"]) in name_to_idx}
    # a predicted relationship between unmatched actors is a false positive, so count all predicted relationships
    n_pred_edges = len({frozenset((_norm(str(r["source"])), _norm(str(r["target"])))) for r in prediction.get("relationships", [])})
    relationship = prf(len(pred_edges & ref_edges), n_pred_edges, len(ref_edges))

    return {"actor": actor.to_dict(), "actor_table_accuracy": table_accuracy, "relationship": relationship.to_dict(), "parse_error": bool(prediction.get("parse_error"))}


def semantic_type_accuracy(predicted: dict[str, dict[str, str | None]], reference: dict[str, dict[str, str | None]]) -> dict[str, float | int]:
    """
    Column-level accuracy of the semantic-type labels over the reference columns.

    A reference value of ``None`` means "no semantic type applies"; a prediction of ``None`` or a missing column then counts as correct.
    ``coverage`` is the share of reference columns the prediction labelled at all (the tool may not have been run on every table).
    """
    pred_norm = {_norm_table(t): {_norm(c): v for c, v in cols.items()} for t, cols in (predicted or {}).items()}
    correct = total = covered = 0
    for table, columns in reference.items():
        pred_cols = pred_norm.get(_norm_table(table))
        for column, expected in columns.items():
            total += 1
            if pred_cols is not None and _norm(column) in pred_cols:
                covered += 1
                got = pred_cols[_norm(column)]
            else:
                got = None
            correct += int(got == expected)
    return {"accuracy": correct / total if total else 0.0, "coverage": covered / total if total else 0.0, "columns": total}


# ---------------------------------------------------------------------------
# Schema-only / schema+samples baselines for E1
# ---------------------------------------------------------------------------


def single_shot_analysis(llm: Any, db_path: Any, description: str, *, with_samples: bool, sample_rows: int = 5) -> str:
    """One LLM call that sees the schema (and optionally a few rows per table) but has no tools, search or questions."""
    from search.experiments.datasets import schema_text

    schema = schema_text(db_path, sample_rows if with_samples else 0)
    system = SystemMessage(
        content=(
            "You are a data analyst. Given a dataset description and its schema, identify the KEY ACTORS (entities) of the data model, "
            "the tables that represent each actor, and how actors connect to each other. Be specific and structured."
        )
    )
    return message_text(llm.invoke([system, HumanMessage(content=f"DESCRIPTION:\n{description}\n\nSCHEMA:\n{schema}")]))
