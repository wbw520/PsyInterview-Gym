"""Calibrated item model: the base marginals with a latent correlation calibrated to the item correlation of real patients.

Why: the kept training patients of the base model have a mean inter-item correlation of 0.083 (Cronbach alpha 0.63) against 0.144
(alpha 0.75) in the real item-level data the model was fitted to (PDCH + Brazil inpatients, stacked). Three things lower it:
the 0.2 shrinkage towards the identity (fit_item_model_v2.py), the attenuation of normal-score correlations on items with 3-5
levels, and the re-draws of the builder (style conflicts, implausible vectors).

Method: the latent correlation is re-estimated from the normal scores of the pooled raw data WITHOUT shrinkage, its off-diagonal
part is scaled by s (C_s = I + s (C - I), nearest positive semi-definite matrix), and s is found by bisection so that vectors
drawn THE WAY THE BUILDER DRAWS THEM (scripts/build_population.py: draw_vector, the balanced factor cycle, CONFLICTS and
IMPLAUSIBLE re-draws) have the observed mean inter-item correlation of the real data. Marginals are those of the base model
(item_models.json), so only the dependence between items changes.

    python3 scripts/fit_item_model_v12.py --brazil data/brazil_plos2017/S1_Data.xlsx [--n-sim 20000] [--out gym/population/item_models_v12.json]
"""
from __future__ import annotations
IG_ROOT = __import__("os").environ.get("IG_ROOT", ".")

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_population import CONFLICTS, IMPLAUSIBLE, draw_vector  # noqa: E402
from fit_item_model_v2 import load_brazil  # noqa: E402
from gym.population.factors import all_manipulations  # noqa: E402
from gym.population.vectors import HAMD17_ITEMS, ItemModel, _midranks, _nearest_psd, _norm_ppf, load_pdch_hamd17  # noqa: E402

ROOT = Path(IG_ROOT + "")
CODE = Path(__file__).resolve().parents[1]


def stats(X: np.ndarray) -> dict:
    X = np.asarray(X, float); C = np.corrcoef(X.T); off = C[~np.eye(X.shape[1], dtype=bool)]; k = X.shape[1]
    alpha = k / (k - 1) * (1 - X.var(0, ddof=1).sum() / X.sum(1).var(ddof=1))
    return {"mean_r": float(off.mean()), "median_r": float(np.median(off)), "max_r": float(off.max()), "alpha": float(alpha),
            "total_mean": float(X.sum(1).mean()), "total_sd": float(X.sum(1).std(ddof=1))}


def builder_draws(model: ItemModel, n: int, seed: int) -> np.ndarray:
    """Vectors as scripts/build_population.py draws them (no severity strata; balanced factor cycle; re-draws)."""
    names = [m for m, _ in model.items]; manips = all_manipulations(); out = []
    for pid in range(n):
        rng = np.random.default_rng(seed * 1_000_003 + pid)
        vec = draw_vector(model, rng, None)
        f = None if pid % (len(manips) + 1) == 0 else manips[pid % (len(manips) + 1) - 1]
        for _ in range(200):
            bad = CONFLICTS.get(f.manipulated) if f else None
            if (not bad or not bad(vec)) and not IMPLAUSIBLE(vec):
                break
            vec = draw_vector(model, rng, None)
        out.append([vec[m] for m in names])
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brazil", default=str(ROOT / "data/brazil_plos2017/S1_Data.xlsx"))
    ap.add_argument("--pdch", default=str(ROOT / "data/pdch/depression_instances/HAMD_annotation_en.xlsx"))
    ap.add_argument("--base", default=str(CODE / "gym/population/item_models.json"), help="base item model (its marginals are kept)")
    ap.add_argument("--out", default=str(CODE / "gym/population/item_models_v12.json"))
    ap.add_argument("--n-sim", type=int, default=20000); ap.add_argument("--seed", type=int, default=20261003)
    a = ap.parse_args()
    Xp, _ = load_pdch_hamd17(Path(a.pdch)); Xb = load_brazil(Path(a.brazil)); X = np.vstack([Xp, Xb]); n, k = X.shape
    target = stats(X)
    Z = np.zeros_like(X, dtype=float)
    for j in range(k):
        Z[:, j] = _norm_ppf(np.clip((_midranks(X[:, j]) - 0.5) / n, 1e-4, 1 - 1e-4))
    C0 = np.corrcoef(Z, rowvar=False)
    base_all = json.load(open(a.base)); base = ItemModel.from_json(base_all["hamd17"])

    def model_for(s: float) -> ItemModel:
        C = _nearest_psd(np.eye(k) + s * (C0 - np.eye(k))); np.fill_diagonal(C, 1.0)
        return ItemModel(scale="hamd17", items=base.items, marginals=base.marginals, corr=C, n_source=n, notes={})

    v11 = stats(builder_draws(base, a.n_sim, a.seed))
    lo, hi = 0.8, 2.0; trace = []
    for _ in range(12):
        mid = (lo + hi) / 2; st = stats(builder_draws(model_for(mid), a.n_sim, a.seed)); trace.append((round(mid, 4), round(st["mean_r"], 4)))
        if st["mean_r"] < target["mean_r"]:
            lo = mid
        else:
            hi = mid
    s = (lo + hi) / 2; m = model_for(s); got = stats(builder_draws(m, a.n_sim, a.seed + 1))
    m.notes = {"version": "v12", "env": "calibrated",
               "rule": "marginals of the base model (item_models.json, model C); latent correlation = normal scores of pooled PDCH + Brazil "
                       f"(n={n}) without shrinkage, off-diagonal scaled by s={s:.4f} so that vectors drawn as the builder draws them "
                       "(conflict and implausibility re-draws included) reach the observed mean inter-item correlation of the real data",
               "target_real_data": target, "v11_builder_draws": v11, "v12_builder_draws": got, "bisection": trace}
    out = dict(base_all); out["hamd17"] = m.to_json()
    json.dump(out, open(a.out, "w"), indent=1)
    lat = m.corr[~np.eye(k, dtype=bool)]
    print(json.dumps({"s": s, "latent_mean_r": float(lat.mean()), "real_data": target, "env_v11_draws": v11, "env_v12_draws": got}, indent=1))


if __name__ == "__main__":
    main()
