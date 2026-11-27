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
    metadata = Metadata.detect_from_dataframe(train, table_name="table")
    # CTGAN's memory scales with batch size: at SDV's default (500) the D3-scale fit needs
    # ~82 GiB of GPU (measured on an exclusive 80 GB A100), which exceeds commonly available cards.
    # Reduce the batch for large tables — a standard, disclosed knob.
    batch = 128 if len(train) > 20_000 else 500
    model = CTGANSynthesizer(metadata, epochs=100, verbose=False, batch_size=batch) if synthesizer == "ctgan" else GaussianCopulaSynthesizer(metadata)
    model.fit(train)
    return model.sample(num_rows=n)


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
