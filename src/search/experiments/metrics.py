"""
E3 metrics: fidelity, utility and privacy-risk indicators for a synthetic table versus the real one.

Every function takes plain DataFrames, so the same code scores the Creator's output and every baseline.
Privacy numbers are *risk indicators*, not guarantees.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def align(real: pd.DataFrame, synth: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Restrict both frames to shared columns (case/space-insensitive) and coerce the synthetic dtypes to the real ones."""
    real_cols = {_key(c): c for c in real.columns}
    synth_cols = {_key(c): c for c in synth.columns}
    shared = [k for k in real_cols if k in synth_cols]
    r = real[[real_cols[k] for k in shared]].copy()
    s = synth[[synth_cols[k] for k in shared]].copy()
    s.columns = r.columns
    for column in r.columns:
        if pd.api.types.is_numeric_dtype(r[column]):
            s[column] = pd.to_numeric(s[column], errors="coerce")
        else:
            s[column] = s[column].astype("string")
            r[column] = r[column].astype("string")
    return r, s, list(r.columns)


def _key(name: Any) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


# ----------------------------------------------------------------------------- structure


def schema_coverage(real: pd.DataFrame, synth: pd.DataFrame) -> dict[str, float]:
    """Share of real columns that exist in the synthetic data, and the share of synthetic cells that parse to the real dtype."""
    r, s, shared = align(real, synth)
    coverage = len(shared) / max(1, len(real.columns))
    numeric = [c for c in shared if pd.api.types.is_numeric_dtype(r[c])]
    valid = float(np.mean([s[c].notna().mean() for c in numeric])) if numeric else 1.0
    return {"column_coverage": coverage, "numeric_parse_rate": valid}


def range_violation_rate(real: pd.DataFrame, synth: pd.DataFrame) -> float:
    """Share of synthetic numeric cells outside the real [min, max] (a crude plausibility check)."""
    r, s, shared = align(real, synth)
    rates = []
    for c in shared:
        if pd.api.types.is_numeric_dtype(r[c]) and s[c].notna().any():
            lo, hi = r[c].min(), r[c].max()
            span = (hi - lo) or 1.0
            rates.append(float(((s[c] < lo - 0.05 * span) | (s[c] > hi + 0.05 * span)).mean()))
    return float(np.mean(rates)) if rates else 0.0


def foreign_key_integrity(child: pd.DataFrame, child_col: str, parent: pd.DataFrame, parent_col: str) -> float:
    """Share of child rows whose foreign key exists in the parent (1.0 = perfect)."""
    if child_col not in child.columns or parent_col not in parent.columns or child.empty:
        return float("nan")
    return float(child[child_col].isin(set(parent[parent_col])).mean())


def primary_key_uniqueness(df: pd.DataFrame, column: str) -> float:
    if column not in df.columns or df.empty:
        return float("nan")
    return float(df[column].nunique() / len(df))


# ----------------------------------------------------------------------------- fidelity


def marginal_fidelity(real: pd.DataFrame, synth: pd.DataFrame) -> dict[str, float]:
    """Mean KS distance over numeric columns and mean total-variation distance over categorical ones (0 = identical, 1 = disjoint)."""
    r, s, shared = align(real, synth)
    ks_values, tvd_values = [], []
    for c in shared:
        if pd.api.types.is_numeric_dtype(r[c]):
            a, b = r[c].dropna().to_numpy(), s[c].dropna().to_numpy()
            ks_values.append(float(stats.ks_2samp(a, b).statistic) if len(a) and len(b) else 1.0)
        else:
            p = r[c].value_counts(normalize=True, dropna=True)
            q = s[c].value_counts(normalize=True, dropna=True)
            idx = p.index.union(q.index)
            tvd_values.append(0.5 * float(np.abs(p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).sum()))
    return {
        "ks_mean": float(np.mean(ks_values)) if ks_values else float("nan"),
        "tvd_mean": float(np.mean(tvd_values)) if tvd_values else float("nan"),
        "numeric_columns": len(ks_values),
        "categorical_columns": len(tvd_values),
    }


def correlation_distance(real: pd.DataFrame, synth: pd.DataFrame) -> float:
    """Mean absolute difference between the Spearman correlation matrices of the shared numeric columns (0 = identical)."""
    r, s, shared = align(real, synth)
    numeric = [c for c in shared if pd.api.types.is_numeric_dtype(r[c]) and r[c].nunique() > 1]
    if len(numeric) < 2 or len(s) < 3:
        return float("nan")
    cr = r[numeric].corr(method="spearman").to_numpy()
    cs = s[numeric].corr(method="spearman").fillna(0.0).to_numpy()
    mask = np.triu_indices_from(cr, k=1)
    return float(np.nanmean(np.abs(cr[mask] - cs[mask])))


def transition_jsd(real_sequences: list[list[str]], synth_sequences: list[list[str]]) -> float:
    """
    Mean row-wise Jensen-Shannon distance between first-order transition matrices of event sequences (0 = identical).

    Rows are weighted by their frequency in the real data.
    """

    def matrix(seqs: list[list[str]]) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for seq in seqs:
            for a, b in pairwise(seq):
                counts.setdefault(a, {}).setdefault(b, 0)
                counts[a][b] += 1
        return counts

    real_m, synth_m = matrix(real_sequences), matrix(synth_sequences)
    total = sum(sum(row.values()) for row in real_m.values())
    if not total:
        return float("nan")
    out = 0.0
    for state, row in real_m.items():
        targets = sorted(set(row) | set(synth_m.get(state, {})))
        p = np.array([row.get(t, 0) for t in targets], dtype=float)
        q = np.array([synth_m.get(state, {}).get(t, 0) for t in targets], dtype=float)
        weight = p.sum() / total
        if q.sum() == 0:
            out += weight * 1.0
            continue
        p, q = p / p.sum(), q / q.sum()
        m = 0.5 * (p + q)
        kl = lambda a, b: float(np.sum(a[a > 0] * np.log2(a[a > 0] / b[a > 0])))
        out += weight * math.sqrt(max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m)))
    return out


# ----------------------------------------------------------------------------- utility


def tstr(real_train: pd.DataFrame, real_holdout: pd.DataFrame, synth: pd.DataFrame, target: str, seed: int = 0) -> dict[str, float]:
    """
    Train-on-synthetic / test-on-real versus the train-on-real upper bound (random forest, macro-F1 for classification, R^2 otherwise).

    Returns ``nan`` entries when the target is missing or constant in the synthetic data.
    """
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import f1_score, r2_score

    r_train, s, shared = align(real_train, synth)
    r_hold, _, _ = align(real_holdout, synth)
    if target not in shared:
        return {"tstr": float("nan"), "trtr": float("nan"), "ratio": float("nan")}
    features = [c for c in shared if c != target and pd.api.types.is_numeric_dtype(r_train[c])]
    if not features:
        return {"tstr": float("nan"), "trtr": float("nan"), "ratio": float("nan")}

    classification = (not pd.api.types.is_float_dtype(r_train[target])) or r_train[target].nunique() <= 20

    def fit_score(train: pd.DataFrame) -> float:
        train = train.dropna(subset=[*features, target])
        test = r_hold.dropna(subset=[*features, target])
        if len(train) < 10 or len(test) < 5 or train[target].nunique() < 2:
            return float("nan")
        model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1) if classification else RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1)
        model.fit(train[features], train[target])
        pred = model.predict(test[features])
        return float(f1_score(test[target], pred, average="macro", zero_division=0)) if classification else float(r2_score(test[target], pred))

    upper, synthetic = fit_score(r_train), fit_score(s)
    ratio = synthetic / upper if upper and not math.isnan(upper) and upper != 0 else float("nan")
    return {"tstr": synthetic, "trtr": upper, "ratio": ratio, "metric": "macro_f1" if classification else "r2"}  # type: ignore[dict-item]


# ----------------------------------------------------------------------------- privacy / diversity


def duplicate_rate(synth: pd.DataFrame) -> float:
    """Share of synthetic rows that are exact duplicates of an earlier synthetic row."""
    return float(synth.duplicated().mean()) if len(synth) else float("nan")


def exact_copy_rate(real_train: pd.DataFrame, synth: pd.DataFrame, decimals: int = 6) -> float:
    """Share of synthetic rows that are exact copies of a real training row (numbers rounded to ``decimals``)."""
    r, s, shared = align(real_train, synth)
    if not shared or s.empty:
        return float("nan")

    def keys(df: pd.DataFrame) -> pd.Series:
        rounded = df.copy()
        for c in shared:
            if pd.api.types.is_numeric_dtype(rounded[c]):
                rounded[c] = rounded[c].round(decimals)
        # astype(str) leaves missing values as float nan under pandas' StringDtype, which
        # breaks "|".join — stringify explicitly, mapping missing values to a fixed token.
        return rounded.apply(lambda row: "|".join("<NA>" if pd.isna(v) else str(v) for v in row), axis=1)

    return float(keys(s).isin(set(keys(r))).mean())


def _encode(frames: list[pd.DataFrame], shared: list[str]) -> list[np.ndarray]:
    """Numeric columns standardised on the first frame, categoricals one-hot; shared encoding for all frames."""
    base = frames[0]
    parts: list[list[np.ndarray]] = [[] for _ in frames]
    for c in shared:
        if pd.api.types.is_numeric_dtype(base[c]):
            mu, sd = base[c].mean(), base[c].std() or 1.0
            for i, f in enumerate(frames):
                parts[i].append(((f[c].fillna(mu) - mu) / sd).to_numpy(dtype=float)[:, None])
        else:
            levels = sorted({str(v) for f in frames for v in f[c].dropna().unique()})[:50]
            for i, f in enumerate(frames):
                parts[i].append(np.stack([(f[c].astype(str) == lv).to_numpy(dtype=float) for lv in levels], axis=1) if levels else np.zeros((len(f), 0)))
    return [np.hstack(p) if p else np.zeros((len(f), 0)) for p, f in zip(parts, frames, strict=True)]


def _nearest(a: np.ndarray, b: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Euclidean distance from every row of ``a`` to its nearest row in ``b``."""
    out = np.empty(len(a))
    for i in range(0, len(a), chunk):
        block = a[i : i + chunk]
        d = np.sqrt(np.maximum(((block**2).sum(1)[:, None] - 2 * block @ b.T + (b**2).sum(1)[None, :]), 0))
        out[i : i + chunk] = d.min(axis=1)
    return out


def privacy_proxies(real_train: pd.DataFrame, real_holdout: pd.DataFrame, synth: pd.DataFrame, max_rows: int = 2000, seed: int = 0) -> dict[str, float]:
    """
    Distance-to-closest-record (DCR) and a distance-threshold membership-inference AUC.

    ``dcr_train`` / ``dcr_holdout`` are the median distances from synthetic rows to real training / holdout rows.  A synthetic set
    that is much closer to the training data than to the holdout leaks membership (``dcr_ratio`` < 1).  ``mia_auc`` is the AUC of
    scoring training-vs-holdout records by their distance to the synthetic data (0.5 = no signal).
    """
    from sklearn.metrics import roc_auc_score

    r_train, s, shared = align(real_train, synth)
    r_hold, _, _ = align(real_holdout, synth)
    if not shared or len(s) < 2 or len(r_hold) < 2:
        return {"dcr_train": float("nan"), "dcr_holdout": float("nan"), "dcr_ratio": float("nan"), "mia_auc": float("nan")}
    rng = np.random.default_rng(seed)
    pick = lambda df: df.iloc[rng.permutation(len(df))[:max_rows]].reset_index(drop=True)
    r_train, r_hold, s = pick(r_train), pick(r_hold), pick(s)
    n = min(len(r_train), len(r_hold))
    r_train, r_hold = r_train.iloc[:n], r_hold.iloc[:n]
    enc_train, enc_hold, enc_synth = _encode([r_train, r_hold, s], shared)
    d_syn_train, d_syn_hold = _nearest(enc_synth, enc_train), _nearest(enc_synth, enc_hold)
    d_train, d_hold = _nearest(enc_train, enc_synth), _nearest(enc_hold, enc_synth)
    scores = -np.concatenate([d_train, d_hold])  # smaller distance => more likely a member
    labels = np.concatenate([np.ones(n), np.zeros(n)])
    dcr_h = float(np.median(d_syn_hold))
    return {
        "dcr_train": float(np.median(d_syn_train)),
        "dcr_holdout": dcr_h,
        "dcr_ratio": float(np.median(d_syn_train)) / dcr_h if dcr_h else float("nan"),
        "mia_auc": float(roc_auc_score(labels, scores)),
    }


def score_table(real_train: pd.DataFrame, real_holdout: pd.DataFrame | None, synth: pd.DataFrame, target: str | None = None, seed: int = 0) -> dict[str, Any]:
    """All single-table metrics for one synthetic frame.  Holdout-dependent metrics are omitted when there is no holdout."""
    out: dict[str, Any] = {"n_rows": len(synth), **schema_coverage(real_train, synth), "range_violation_rate": range_violation_rate(real_train, synth)}
    out.update(marginal_fidelity(real_train, synth))
    out["correlation_distance"] = correlation_distance(real_train, synth)
    out["duplicate_rate"] = duplicate_rate(synth)
    out["exact_copy_rate"] = exact_copy_rate(real_train, synth)
    if real_holdout is not None:
        out["privacy"] = privacy_proxies(real_train, real_holdout, synth, seed=seed)
        if target:
            out["utility"] = tstr(real_train, real_holdout, synth, target, seed)
    return out
