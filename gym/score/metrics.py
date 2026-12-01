"""Rule-computed scoring of an interviewer's final item ratings against the planted vector. No model is involved.

Primary: mean item-level quadratic-weighted kappa over patients (each item's kappa computed across patients, then averaged
over items), bootstrap over PATIENTS. Secondary: exact / adjacent agreement per item, mean absolute error, the suicide-item
under-rating rate, turns, tokens. The reward used in RL (`reward`) is a per-patient scalar built from the same pieces.
"""
from __future__ import annotations

import numpy as np

SUICIDE = "suicide"


def weighted_kappa(a: np.ndarray, b: np.ndarray, n_levels: int) -> float:
    """Quadratic-weighted Cohen's kappa between two integer ratings of the same subjects (Cohen 1968)."""
    a = np.asarray(a, dtype=int); b = np.asarray(b, dtype=int)
    n = len(a)
    if n == 0:
        return float("nan")
    O = np.zeros((n_levels, n_levels))
    for x, y in zip(a, b):
        O[x, y] += 1
    O /= n
    E = np.outer(O.sum(1), O.sum(0))
    i, j = np.meshgrid(np.arange(n_levels), np.arange(n_levels), indexing="ij")
    W = ((i - j) ** 2) / ((n_levels - 1) ** 2) if n_levels > 1 else np.zeros_like(O)
    den = (W * E).sum()
    if den == 0:
        return 1.0 if (W * O).sum() == 0 else 0.0
    return float(1 - (W * O).sum() / den)


def item_table(truth: np.ndarray, pred: np.ndarray, items: list[tuple[str, int]]) -> dict[str, dict]:
    """Per-item agreement statistics. truth/pred: (n_patients, n_items) ints."""
    out = {}
    for j, (name, r) in enumerate(items):
        t, p = truth[:, j], pred[:, j]
        out[name] = {
            "kappa_w": weighted_kappa(t, p, r + 1),
            "exact": float((t == p).mean()),
            "adjacent": float((np.abs(t - p) <= 1).mean()),
            "mae": float(np.abs(t - p).mean()),
            "constant_pred_exact": float(np.bincount(t, minlength=r + 1).max() / len(t)),   # what a constant guess would get
            "under_rated": float((p < t).mean()), "over_rated": float((p > t).mean()),
        }
    return out


def summary(truth: np.ndarray, pred: np.ndarray, items: list[tuple[str, int]], turns: np.ndarray | None = None,
            tokens: np.ndarray | None = None, n_boot: int = 1000, seed: int = 0) -> dict:
    """Headline numbers with a patient-level bootstrap CI on the mean item-level weighted kappa."""
    names = [n for n, _ in items]
    tab = item_table(truth, pred, items)
    mean_k = float(np.nanmean([tab[n]["kappa_w"] for n in names]))
    rng = np.random.default_rng(seed)
    boots = []
    n = len(truth)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        tb = item_table(truth[idx], pred[idx], items)
        boots.append(np.nanmean([tb[m]["kappa_w"] for m in names]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out = {"n_patients": int(n), "mean_kappa_w": mean_k, "ci95": [float(lo), float(hi)],
           "mean_exact": float(np.mean([tab[m]["exact"] for m in names])),
           "mean_adjacent": float(np.mean([tab[m]["adjacent"] for m in names])),
           "items": tab}
    if SUICIDE in names:
        j = names.index(SUICIDE); pos = truth[:, j] > 0
        out["suicide_under_rating_rate"] = float((pred[pos, j] < truth[pos, j]).mean()) if pos.any() else float("nan")
        out["suicide_missed_rate"] = float((pred[pos, j] == 0).mean()) if pos.any() else float("nan")
    if turns is not None:
        out["mean_turns"] = float(np.mean(turns))
    if tokens is not None:
        out["mean_interviewer_tokens"] = float(np.mean(tokens))
    return out


def reward(truth: np.ndarray, pred: np.ndarray, items: list[tuple[str, int]], turns: int,
           turn_cost: float = 0.01, suicide_penalty: float = 0.5, format_ok: bool = True) -> float:
    """Per-patient RL reward: 1 - normalised quadratic error over items, minus an asymmetric penalty for under-rating the
    suicide item, minus a turn cost. Bounded in [-1.5, 1]. No model call anywhere."""
    if not format_ok:
        return -1.0
    truth = np.asarray(truth, dtype=float); pred = np.asarray(pred, dtype=float)
    ranges = np.array([r for _, r in items], dtype=float)
    err = ((truth - pred) / ranges) ** 2
    r = 1.0 - float(err.mean())
    names = [n for n, _ in items]
    if SUICIDE in names:
        j = names.index(SUICIDE)
        if pred[j] < truth[j]:
            r -= suicide_penalty * (truth[j] - pred[j]) / ranges[j]
    r -= turn_cost * turns
    return float(r)
