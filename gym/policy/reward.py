"""Training rewards for the interviewer policy (rule-computed; no model call).

`mse` (run grpo_s1): gym.score.metrics.reward - 1 - mean_i ((t_i - y_i) / range_i)^2 - suicide penalty - cost * questions.
        An off-by-one error costs 0.004 (range 4) to 0.015 (range 2), a question 0.01: errors are cheap, questions dear,
        and the policy learns to trade accuracy for length.

`kappa`: 1 - mean_i (t_i - y_i)^2 / D_i - suicide penalty - cost * questions, where
        D_i = 2 * Var_i(t) is the squared disagreement expected by chance for item i (independent ratings with the
        marginal of the planted levels; TRAINING pools, kept patients, kappa_chance.json). Averaged over patients this is
        the mean item-level quadratic-weighted kappa whenever the policy's marginals match the planted ones, so the
        training objective is the reported metric. An error on a rarely positive item costs much (0.1 and more), on a
        widely spread item little (about 0.02), as in kappa.

Both keep the asymmetric penalty for under-rating the suicide item (0.5 * levels under / range) and the per-question cost.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..score.metrics import SUICIDE
from ..score.metrics import reward as mse_reward
from .format import ITEMS, NAMES

CHANCE_FILE = Path(__file__).with_name("kappa_chance.json")
_D = None
D_FLOOR = 0.25


def chance() -> np.ndarray:
    global _D
    if _D is None:
        d = json.load(open(CHANCE_FILE))["chance_sq_disagreement"]
        _D = np.array([max(D_FLOOR, d[n]) for n in NAMES])
    return _D


#weight of an UNDER-rated item's error in the reward. On the earlier build the whole
# accuracy loss of GRPO at price 0.010 sits in the withholding types (denying 0.862 -> 0.831, minimising 0.910 -> 0.896;
# six disclosing types 0.944 -> 0.945 at 13 turns): asked jointly they brush several items off at once and the items are
# under-rated (under-rated share 0.105 vs 0.04). A heavier price on under-rating makes joining dear exactly there.
UNDER_WEIGHT = float(os.environ.get("GYM_UNDER_WEIGHT", "1"))
#weight of the suicide under-rating term (0.5 = every run so far; 0 switches the term off)
SUICIDE_PENALTY = float(os.environ.get("GYM_SUICIDE_PENALTY", "0.5"))


def kappa_reward(truth, pred, turns: int, turn_cost: float = 0.002, suicide_penalty: float | None = None) -> tuple[float, float]:
    """-> (reward, accuracy part = 1 - mean_i (t_i - y_i)^2 / D_i). The accuracy part returned is always the symmetric one
    (comparable across runs); with GYM_UNDER_WEIGHT > 1 the reward uses the error with under-rated items weighted up."""
    if suicide_penalty is None:
        suicide_penalty = SUICIDE_PENALTY
    t = np.asarray(truth, dtype=float); y = np.asarray(pred, dtype=float)
    e = ((t - y) ** 2) / chance()
    acc = 1.0 - float(e.mean())
    r = 1.0 - float((e * np.where(y < t, UNDER_WEIGHT, 1.0)).mean()) - turn_cost * turns
    j = NAMES.index(SUICIDE)
    if y[j] < t[j]:
        r -= suicide_penalty * (t[j] - y[j]) / ITEMS[j][1]
    return float(r), acc


def episode_reward(kind: str, truth, pred, turns: int, turn_cost: float) -> tuple[float, float]:
    if kind == "kappa":
        return kappa_reward(truth, pred, turns, turn_cost)
    r = mse_reward(np.asarray(truth), np.asarray(pred), ITEMS, turns, turn_cost=turn_cost)
    return float(r), float(r + turn_cost * turns)
