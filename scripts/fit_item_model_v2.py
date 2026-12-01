"""HAMD-17 item model v2.

  P(item = 0): pooled raw data - PDCH (clinician HAMD-17, ~100 inpatients) + the open Brazil inpatient data
                             (Primo de Carvalho Alves et al. 2017, PLOS ONE 12:e0170000, S1 Data, admission scores, n = 291).
                             Keeps our samples' severity mix.
  P(level | item > 0): mean of the pooled raw conditional and the STAR*D entry conditional (n = 3,960; Wayman et al.,
                             arXiv 2408.13143 v3, Table 6). Rare upper levels (e.g. insight 2) get large-sample support.
  latent correlation: normal scores of the pooled raw data (n ~ 390), shrunk towards the identity by --shrink.
Only fitted parameters are written; raw data never leave the machine. PHQ-8 is copied unchanged from the v1 file.

    python scripts/fit_item_model_v2.py --brazil <S1.xlsx> [--shrink 0.2]
"""
from __future__ import annotations
IG_ROOT = __import__("os").environ.get("IG_ROOT", ".")

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.population.vectors import HAMD17_ITEMS, ItemModel, _midranks, _nearest_psd, _norm_ppf, load_pdch_hamd17  # noqa: E402

ROOT = Path(IG_ROOT + "")
# STAR*D entry, proportions per level (Wayman et al. Table 6, n = 3,960), HAMD-17 order
STARD = {
    "depressed_mood": [.004, .053, .364, .464, .115], "guilt": [.086, .161, .385, .359, .009],
    "suicide": [.371, .383, .218, .025, .003], "insomnia_early": [.281, .136, .583], "insomnia_middle": [.174, .288, .538],
    "insomnia_late": [.437, .183, .380], "work_and_activities": [.022, .092, .299, .525, .062],
    "retardation": [.246, .468, .248, .038, .0], "agitation": [.292, .447, .218, .041, .002],
    "anxiety_psychic": [.035, .134, .474, .324, .033], "anxiety_somatic": [.080, .301, .413, .181, .026],
    "somatic_gastrointestinal": [.496, .273, .231], "somatic_general": [.037, .240, .723], "genital_symptoms": [.308, .271, .420],
    "hypochondriasis": [.411, .263, .232, .094, .0], "loss_of_weight": [.682, .206, .113], "insight": [.906, .062, .032],
}


def load_brazil(xlsx: Path) -> np.ndarray:
    import openpyxl
    ws = openpyxl.load_workbook(xlsx, read_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    head = rows[0]; cols = [head.index(f"HamD{i}Baixa") for i in range(1, 18)]
    X = []
    for r in rows[1:]:
        v = [r[c] for c in cols]
        if any(x is None for x in v):
            continue
        v = [int(x) for x in v]
        if any(x < 0 or x > rng for x, (_, rng) in zip(v, HAMD17_ITEMS)):   # out-of-range codes (e.g. 999): drop the row
            continue
        X.append(v)
    return np.array(X, dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdch", default=str(ROOT / "data/pdch/depression_instances/HAMD_annotation_en.xlsx"))
    ap.add_argument("--brazil", required=True); ap.add_argument("--shrink", type=float, default=0.2)
    ap.add_argument("--floor", type=float, default=0.0, help="minimum share of every non-zero level (0 = none)")
    ap.add_argument("--p0-source", choices=["pdch", "pooled"], default="pdch",
                    help="pdch: P(0) and the raw level shape from PDCH; the Brazil inpatients enter only the correlation")
    ap.add_argument("--v1", default=str(Path(__file__).resolve().parents[1] / "gym/population/item_models.json"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "gym/population/item_models.json"))
    a = ap.parse_args()
    Xp, _ = load_pdch_hamd17(Path(a.pdch)); Xb = load_brazil(Path(a.brazil)); X = np.vstack([Xp, Xb])
    n, k = X.shape; L = 5
    marg = np.zeros((k, L)); report = {}
    for j, (name, r) in enumerate(HAMD17_ITEMS):
        cnt = np.bincount(X[:, j], minlength=r + 1)[: r + 1].astype(float)
        cnt0 = np.bincount((Xp if a.p0_source == "pdch" else X)[:, j], minlength=r + 1)[: r + 1].astype(float)
        p0 = (cnt0[0] + 0.5) / (cnt0.sum() + 0.5 * (r + 1))
        src = np.bincount((Xp if a.p0_source == "pdch" else X)[:, j], minlength=r + 1)[: r + 1].astype(float)
        raw_pos = src[1:] + 0.5; raw_pos /= raw_pos.sum()
        st = np.array(STARD[name][: r + 1]); st_pos = st[1:] / st[1:].sum()
        pos = 0.5 * raw_pos + 0.5 * st_pos
        m = np.r_[p0, (1 - p0) * pos]
        low = m[1:] < a.floor                           # rare non-zero levels lifted to the floor 
        if a.floor > 0 and low.any():
            need = (a.floor - m[1:][low]).sum(); donors = np.r_[True, ~low]
            m[1:][low] = a.floor; m[donors] -= need * m[donors] / m[donors].sum()
        marg[j, : r + 1] = m / m.sum()
        report[name] = {"pooled_raw": [round(x, 3) for x in (cnt / cnt.sum())], "v2": [round(x, 3) for x in marg[j, : r + 1]]}
    Z = np.zeros_like(X, dtype=float)
    for j in range(k):
        Z[:, j] = _norm_ppf(np.clip((_midranks(X[:, j]) - 0.5) / n, 1e-4, 1 - 1e-4))
    C = np.corrcoef(Z, rowvar=False); C = (1 - a.shrink) * C + a.shrink * np.eye(k); C = _nearest_psd(C)
    m = ItemModel(scale="hamd17", items=HAMD17_ITEMS, marginals=marg, corr=C, n_source=n,
                  notes={"version": 2, "sources": {"pdch": int(len(Xp)), "brazil_plos_one_2017_s1": int(len(Xb)),
                                                   "stard_wayman_arxiv_2408_13143_table6": 3960},
                         "rule": f"P(0) and raw level shape from {a.p0_source}; P(level|>0) = mean(raw, STAR*D); corr from PDCH+Brazil normal scores shrunk {a.shrink}; non-zero levels floored at {a.floor}"})
    models = json.load(open(a.v1)); models["hamd17"] = m.to_json()
    json.dump(models, open(a.out, "w"), indent=1)
    S = m.sample(20000, seed=1)
    print(f"pooled n = {n} (PDCH {len(Xp)}, Brazil {len(Xb)}); written {a.out}")
    for j, (name, r) in enumerate(HAMD17_ITEMS):
        sim = np.bincount(S[:, j], minlength=r + 1)[: r + 1] / len(S)
        print(f"  {name:24s} raw {report[name]['pooled_raw']}  v2 {report[name]['v2']}  sampled {[round(x, 3) for x in sim]}")
    tot = S.sum(1); print(f"  total score: median {np.median(tot):.0f}, IQR {np.percentile(tot, 25):.0f}-{np.percentile(tot, 75):.0f}")


if __name__ == "__main__":
    main()
