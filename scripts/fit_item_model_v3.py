"""HAMD-17 item model v3 (no separate healthy stratum; follow the proportions of the existing
databases; rare levels must have a minimum share).

Sources, EQUAL weight per source (so that one large source does not decide the population):
  PDCH clinician HAMD-17, ~100 Chinese patients (raw)
  Brazil Primo de Carvalho Alves et al. 2017 PLOS ONE S1, 282 inpatients at admission (raw)
  STAR*D entry, n = 3,960, level proportions only (Wayman et al., arXiv 2408.13143 Table 6) - marginals only
  COACH Chen et al. 2022 PLoS Med, Harvard Dataverse doi:10.7910/DVN/6RWH41 (CC0), rural Chinese adults 60+ in primary
            care, HDRS items at baseline and months 1-12 (all complete time points, raw)
  Nixon Nixon et al. 2020 PLOS ONE S1, UK persistent MDD, baseline / 6 / 12 months (raw)
Marginals = mean of the source marginals; then every non-zero level gets at least --floor (taken proportionally from the
other levels). Latent correlation = mean of the per-source normal-score correlations of the raw sources, shrunk by --shrink.
Only fitted parameters are written.
"""
from __future__ import annotations
IG_ROOT = __import__("os").environ.get("IG_ROOT", ".")

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gym.population.vectors import HAMD17_ITEMS, ItemModel, _midranks, _nearest_psd, _norm_ppf, load_pdch_hamd17  # noqa: E402
from fit_item_model_v2 import STARD, load_brazil  # noqa: E402

D = Path(IG_ROOT + "/data")
RANGES = [r for _, r in HAMD17_ITEMS]


def valid(v):
    return all(x is not None and 0 <= x <= r for x, r in zip(v, RANGES))


def load_coach() -> np.ndarray:
    import openpyxl
    ws = openpyxl.load_workbook(D / "coach_plosmed2022/COACH_raw_data.xlsx", read_only=True).worksheets[0]
    it = ws.iter_rows(values_only=True); head = list(next(it))
    tps = sorted({m.group(1) for h in head if h and (m := re.match(r"RA_(\w+?)_HDRS_Q1$", str(h)))})
    idx = {tp: [head.index(f"RA_{tp}_HDRS_Q{i}") for i in range(1, 18)] for tp in tps}
    X = []
    for row in it:
        for tp in tps:
            try:
                v = [int(row[c]) for c in idx[tp]]
            except (TypeError, ValueError):
                continue
            if valid(v):
                X.append(v)
    return np.array(X)


def load_nixon() -> np.ndarray:
    rows = list(csv.DictReader(open(D / "nixon_plosone2020/S1_Data.csv")))
    cols = list(rows[0].keys()); starts = [i for i, c in enumerate(cols) if c.startswith("depmood")]
    X = []
    for st in starts:
        for r in rows:
            try:
                v = [int(float(r[cols[st + k]])) for k in range(17)]
            except ValueError:
                continue
            if valid(v):
                X.append(v)
    return np.array(X)


def marginal(X: np.ndarray, j: int, r: int) -> np.ndarray:
    c = np.bincount(X[:, j], minlength=r + 1)[: r + 1].astype(float) + 0.5
    return c / c.sum()


def corr_normal_scores(X: np.ndarray) -> np.ndarray:
    n, k = X.shape; Z = np.zeros((n, k))
    for j in range(k):
        Z[:, j] = _norm_ppf(np.clip((_midranks(X[:, j]) - 0.5) / n, 1e-4, 1 - 1e-4))
    C = np.corrcoef(Z, rowvar=False)
    return np.nan_to_num(C, nan=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", type=float, default=0.02); ap.add_argument("--shrink", type=float, default=0.2)
    ap.add_argument("--v1", default=str(Path(__file__).resolve().parents[1] / "gym/population/item_models.json"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "gym/population/item_models.json"))
    a = ap.parse_args()
    raw = {"PDCH": load_pdch_hamd17(D / "pdch/depression_instances/HAMD_annotation_en.xlsx")[0],
           "Brazil": load_brazil(D / "brazil_plos2017/S1_Data.xlsx"), "COACH": load_coach(), "Nixon": load_nixon()}
    k = len(HAMD17_ITEMS); marg = np.zeros((k, 5)); per_source = {}
    for j, (name, r) in enumerate(HAMD17_ITEMS):
        ms = [marginal(X, j, r) for X in raw.values()] + [np.array(STARD[name][: r + 1]) / sum(STARD[name][: r + 1])]
        m = np.mean(ms, axis=0)
        low = m[1:] < a.floor
        if low.any():                                # lift rare non-zero levels to the floor, take it from the other levels
            need = (a.floor - m[1:][low]).sum()
            donors = np.r_[True, ~low]
            m[1:][low] = a.floor
            m[donors] -= need * m[donors] / m[donors].sum()
        marg[j, : r + 1] = m / m.sum()
        per_source[name] = {s: [round(x, 3) for x in mm] for s, mm in zip(list(raw) + ["STAR*D"], ms)}
    Cs = [corr_normal_scores(X) for X in raw.values()]
    C = np.mean(Cs, axis=0); C = (1 - a.shrink) * C + a.shrink * np.eye(k); np.fill_diagonal(C, 1.0); C = _nearest_psd(C)
    model = ItemModel(scale="hamd17", items=HAMD17_ITEMS, marginals=marg, corr=C, n_source=int(sum(len(X) for X in raw.values())),
                      notes={"version": 3, "sources": {s: int(len(X)) for s, X in raw.items()} | {"STAR*D (proportions)": 3960},
                             "rule": f"marginals = equal-weight mean over 5 sources; non-zero levels floored at {a.floor}; "
                                     f"correlation = mean of per-source normal-score correlations (4 raw sources), shrink {a.shrink}"})
    models = json.load(open(a.v1)); models["hamd17"] = model.to_json(); json.dump(models, open(a.out, "w"), indent=1)
    S = model.sample(40000, seed=1); t = S.sum(1)
    print("sources:", {s: len(X) for s, X in raw.items()}, "+ STAR*D proportions;", "written", a.out)
    print(f"total median {np.median(t):.0f} IQR {np.percentile(t, 25):.0f}-{np.percentile(t, 75):.0f}; bands 0-7 {np.mean(t <= 7):.0%}, "
          f"8-16 {np.mean((t >= 8) & (t <= 16)):.0%}, 17-23 {np.mean((t >= 17) & (t <= 23)):.0%}, >=24 {np.mean(t >= 24):.0%}")
    for j, (name, r) in enumerate(HAMD17_ITEMS):
        sim = np.bincount(S[:, j], minlength=r + 1)[: r + 1] / len(S)
        print(f"  {name:24s} " + " ".join(f"{x:.3f}" for x in sim) + "   | sources: " +
              " ".join(f"{s}:{v[0]:.2f}" for s, v in per_source[name].items()) + " (P0)")


if __name__ == "__main__":
    main()
