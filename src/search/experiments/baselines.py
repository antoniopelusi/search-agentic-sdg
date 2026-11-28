"""
E3 baselines.  Every baseline returns a ``pandas.DataFrame`` shaped like the real table, or raises ``BaselineUnavailable``.

* ``marginals``  – sample every column independently from the training data (a sanity floor, no dependencies).
* ``direct_llm`` – prompt an LLM with the same Explorer knowledge and ask for records directly (isolates the value of
  *generating a generator* versus *prompting for data*).
* ``sdv_gaussian_copula`` / ``sdv_ctgan`` / ``great`` – optional packages; skipped (never faked) when not installed.
"""

from __future__ import annotations

import importlib.util
import json
import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from search.creator.datamodel import SDGCreatorInput
from search.creator.utils import extract_json, message_text

logger = logging.getLogger(__name__)


class BaselineUnavailable(RuntimeError):
    """The baseline needs a package or resource that is not present."""


def records_to_frame(records: list[Any], like: pd.DataFrame) -> pd.DataFrame:
    """Build a frame from API/LLM records, keeping only dict records (flat) and the columns of ``like`` where names match."""
    rows = [r for r in records if isinstance(r, dict)]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    for column in frame.columns:
        if frame[column].map(lambda v: isinstance(v, (dict, list))).any():
            frame[column] = frame[column].map(lambda v: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
    return frame


# --------------------------------------------------------------------------------------- baselines


def marginals(train: pd.DataFrame, n: int, seed: int, **_: Any) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({c: train[c].sample(n=n, replace=True, random_state=int(rng.integers(0, 2**31 - 1))).to_numpy() for c in train.columns})


def direct_llm(train: pd.DataFrame, n: int, seed: int, *, llm: Any, creator_input: SDGCreatorInput, generation_prompt: str, batch: int = 25, max_calls: int | None = None, **_: Any) -> pd.DataFrame:
    """
    Ask ``llm`` for records in batches, giving it the *same knowledge* the Creator receives (descriptions, analysis, answers).

    It sees column names and nothing else about the data; no real rows.
    """
    knowledge = "\n".join(f"- Q: {a.question.text}\n  A: {a.answer}" for a in creator_input.answered_questions) or "(none)"
    system = SystemMessage(
        content=(
            "You generate realistic synthetic tabular records. Output ONLY a JSON array of flat objects, one per record, "
            f"using exactly these keys: {json.dumps(list(train.columns))}. Use realistic values and realistic variety; do not repeat records."
        )
    )
    context = (
        f"Dataset description:\n{creator_input.rephrased_description or creator_input.user_description}\n\n"
        f"Analysis:\n{creator_input.pathway_actors.analysis if creator_input.pathway_actors else ''}\n\n"
        f"Domain knowledge:\n{knowledge}\n\nTask: {generation_prompt}"
    )
    frames: list[pd.DataFrame] = []
    calls = 0
    limit = max_calls if max_calls is not None else (n // batch + 3)
    while sum(len(f) for f in frames) < n and calls < limit:
        calls += 1
        need = min(batch, n - sum(len(f) for f in frames))
        reply = message_text(llm.invoke([system, HumanMessage(content=f"{context}\n\nGenerate {need} records (batch {calls}, seed hint {seed}).")]))
        try:
            data = extract_json(reply)
        except ValueError:
            logger.warning("direct_llm: unparsable batch %d", calls)
            continue
        if isinstance(data, dict):
            data = data.get("records", [])
        frame = records_to_frame(data if isinstance(data, list) else [], train)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=list(train.columns))
    return pd.concat(frames, ignore_index=True).head(n)


def _require(module: str, extra: str) -> None:
    if importlib.util.find_spec(module) is None:
        raise BaselineUnavailable(f"{module} is not installed (pip install '{extra}')")


def _sdv(train: pd.DataFrame, n: int, seed: int, synthesizer: str) -> pd.DataFrame:
    _require("sdv", "search-agentic-sdg[baselines]")
    from sdv.metadata import Metadata
    from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer

    np.random.seed(seed)
    # SDV's metadata validation rejects empty strings in datetime columns (e.g. Olist's
    # nullable timestamps stored as ''), so normalise them to real nulls first.
    train = train.copy().replace(r"^\s*$", None, regex=True)
    if synthesizer == "ctgan":
        train = _drop_nonkey_ids(train)
    metadata = Metadata.detect_from_dataframe(train, table_name="table")
    # CTGAN's memory scales with batch size: at SDV's default (500) large tables need
    # tens of GiB of GPU.  Reduce the batch for large tables — a standard, disclosed knob
    # (multiple of CTGAN's pac (10): the fit asserts batch % pac == 0).
    batch = 120 if len(train) > 20_000 else 500
    model = CTGANSynthesizer(metadata, epochs=100, verbose=False, batch_size=batch) if synthesizer == "ctgan" else GaussianCopulaSynthesizer(metadata)
    model.fit(train)
    return model.sample(num_rows=n)


def _drop_nonkey_ids(train: pd.DataFrame) -> pd.DataFrame:
    """
    Drop sdtype-'id' columns other than the primary key before a CTGAN fit.

    SDV one-hots non-key identifier columns for modeling even though their metadata
    sdtype is 'id': measured on Olist's orders table, customer_id (~70k categories in
    the train split) makes the transformed data matrix alone ~18 GiB, which OOMs an
    *exclusive* 80 GB A100 at batch 120 — reducing the batch cannot fix it, because the
    width is column-driven.  Identifiers carry no distributional signal, so dropping
    them is SDV's own recommended remedy ("drop columns that are not necessary to
    model").  The primary key is kept for SDV's bookkeeping.  Tables without non-key id
    columns (Synthea, Wine — and every already-measured CTGAN cell) are unaffected:
    the returned frame is the input frame unchanged.
    """
    from sdv.metadata import Metadata

    md = Metadata.detect_from_dataframe(train, table_name="table")
    table = md.tables["table"]
    pk = table.primary_key
    id_cols = [c for c, info in table.columns.items() if info.get("sdtype") == "id" and c != pk]
    if not id_cols:
        return train
    logger.info("ctgan: dropping non-key identifier columns %s (one-hot width would exceed GPU memory)", id_cols)
    return train.drop(columns=id_cols)


def sdv_gaussian_copula(train: pd.DataFrame, n: int, seed: int, **_: Any) -> pd.DataFrame:
    return _sdv(train, n, seed, "gaussian_copula")


def sdv_ctgan(train: pd.DataFrame, n: int, seed: int, **_: Any) -> pd.DataFrame:
    return _sdv(train, n, seed, "ctgan")


def great(train: pd.DataFrame, n: int, seed: int, **_: Any) -> pd.DataFrame:
    _require("be_great", "be-great")
    from be_great import GReaT

    model = GReaT(llm="distilgpt2", batch_size=32, epochs=20, experiment_dir="/tmp/great", save_steps=10**9)
    model.fit(train)
    # be_great generates each record as text and parses it; with the default generation
    # length, records with many columns (e.g. long datetime strings) exceed the limit, every
    # sample fails to parse, and sample() silently returns an empty frame (observed on the
    # relational datasets).  max_length=2000 is be-great's own recommendation; guided
    # sampling is the slower but more reliable fallback.
    frame = model.sample(n, max_length=2000)
    if frame is None or frame.empty:
        frame = model.sample(n, max_length=2000, guided_sampling=True)
    return frame if frame is not None else pd.DataFrame(columns=list(train.columns))


BASELINES: dict[str, Callable[..., pd.DataFrame]] = {
    "marginals": marginals,
    "direct_llm": direct_llm,
    "sdv_gaussian_copula": sdv_gaussian_copula,
    "sdv_ctgan": sdv_ctgan,
    "great": great,
}
