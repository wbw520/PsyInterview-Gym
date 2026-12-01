"""Planted item vectors: sample HAMD-17 / PHQ-8 item-score vectors whose marginals and pairwise correlations follow real data.

Model: Gaussian copula over ordinal items. For each item the empirical marginal (Laplace-smoothed) gives the cut-points of a
latent standard normal; the latent correlation matrix is estimated from the normal scores of the observed ranks (a cheap
polychoric approximation, adequate for n ~ 100-300). Sampling draws latent normals with that correlation and maps them back
through the cut-points. Real data never leave the machine; only the fitted parameters (marginals, correlation matrix) are
written, and those are what a released population generator ships.

Sources (never redistributed): PDCH `HAMD_annotation_en.xlsx` (clinician HAMD-17 items, ~100 inpatients);
E-DAIC `labels/detailed_lables.csv` (self-report PHQ-8 items, 275 participants).
"""
from __future__ import annotations

import csv
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# HAMD-17 item names and score ranges (Hamilton 1960; items 4-6, 12-14, 16-17 are 0-2, the rest 0-4).
HAMD17_ITEMS = [
    ("depressed_mood", 4), ("guilt", 4), ("suicide", 4), ("insomnia_early", 2), ("insomnia_middle", 2),
    ("insomnia_late", 2), ("work_and_activities", 4), ("retardation", 4), ("agitation", 4), ("anxiety_psychic", 4),
    ("anxiety_somatic", 4), ("somatic_gastrointestinal", 2), ("somatic_general", 2), ("genital_symptoms", 2),
    ("hypochondriasis", 4), ("loss_of_weight", 2), ("insight", 2),
]
PHQ8_ITEMS = [
    ("no_interest", 3), ("depressed", 3), ("sleep", 3), ("tired", 3), ("appetite", 3), ("failure", 3),
    ("concentration", 3), ("psychomotor", 3),
]
SUICIDE_ITEM = {"hamd17": "suicide", "phq8": None}


@dataclass
class ItemModel:
    scale: str
    items: list[tuple[str, int]]
    marginals: np.ndarray          # (n_items, max_level+1) probabilities, zero-padded beyond an item's range
    corr: np.ndarray               # (n_items, n_items) latent correlation
    n_source: int
    notes: dict = field(default_factory=dict)

    # fitting -------------------------------------------------------------------------------------------------
    @classmethod
    def fit(cls, scale: str, X: np.ndarray, items: list[tuple[str, int]], smoothing: float = 0.5) -> "ItemModel":
        n, k = X.shape
        assert k == len(items), (k, len(items))
        L = max(r for _, r in items) + 1
        marg = np.zeros((k, L))
        for j, (_, r) in enumerate(items):
            counts = np.bincount(X[:, j].astype(int), minlength=r + 1)[: r + 1].astype(float)
            counts += smoothing
            marg[j, : r + 1] = counts / counts.sum()
        # normal scores of mid-ranks -> latent correlation (clipped to a valid PSD matrix)
        Z = np.zeros_like(X, dtype=float)
        from math import erf, sqrt
        for j in range(k):
            ranks = _midranks(X[:, j])
            u = (ranks - 0.5) / n
            Z[:, j] = _norm_ppf(np.clip(u, 1e-4, 1 - 1e-4))
        C = np.corrcoef(Z, rowvar=False)
        C = _nearest_psd(C)
        return cls(scale=scale, items=items, marginals=marg, corr=C, n_source=n)

    # sampling ------------------------------------------------------------------------------------------------
    def cutpoints(self) -> list[np.ndarray]:
        cps = []
        for j, (_, r) in enumerate(self.items):
            p = self.marginals[j, : r + 1]
            cps.append(_norm_ppf(np.clip(np.cumsum(p)[:-1], 1e-6, 1 - 1e-6)))
        return cps

    def sample(self, n: int, seed: int, shift: np.ndarray | None = None) -> np.ndarray:
        """n item vectors. `shift` (per item, in latent SD units) moves the whole population, used for severity strata."""
        rng = np.random.default_rng(seed)
        Lc = np.linalg.cholesky(self.corr + 1e-9 * np.eye(len(self.items)))
        Z = rng.standard_normal((n, len(self.items))) @ Lc.T
        if shift is not None:
            Z = Z + np.asarray(shift)[None, :]
        cps = self.cutpoints()
        out = np.zeros((n, len(self.items)), dtype=int)
        for j, cp in enumerate(cps):
            out[:, j] = np.searchsorted(cp, Z[:, j])
        return out

    def sample_stratified(self, n: int, seed: int, bands: dict[str, tuple[int, int]], weights: dict[str, float],
                          oversample_nonzero: dict[str, float] | None = None, max_tries: int = 50) -> tuple[np.ndarray, np.ndarray]:
        """Sample until each severity band (by total score) has its share; optionally require a minimum share of
        non-zero scores on zero-inflated items (rejection on the item-level condition). Returns (X, band_index)."""
        rng = np.random.default_rng(seed)
        names = list(bands)
        target = {b: int(round(n * weights[b])) for b in names}
        target[names[-1]] += n - sum(target.values())
        got = {b: [] for b in names}
        tries = 0
        while any(len(got[b]) < target[b] for b in names) and tries < max_tries:
            X = self.sample(4 * n, seed=int(rng.integers(1 << 31)))
            tot = X.sum(1)
            for x, t in zip(X, tot):
                for b, (lo, hi) in bands.items():
                    if lo <= t <= hi and len(got[b]) < target[b]:
                        got[b].append(x)
                        break
            tries += 1
        X = np.array([x for b in names for x in got[b]])
        band = np.array([i for i, b in enumerate(names) for _ in got[b]])
        if oversample_nonzero:
            idx = {nm: j for j, (nm, _) in enumerate(self.items)}
            for item, share in oversample_nonzero.items():
                j = idx[item]
                need = int(share * len(X)) - int((X[:, j] > 0).sum())
                if need > 0:
                    extra = self.sample(20 * need, seed=int(rng.integers(1 << 31)))
                    extra = extra[extra[:, j] > 0][:need]
                    X = np.vstack([X, extra]); band = np.concatenate([band, np.full(len(extra), -1)])
        perm = rng.permutation(len(X))
        return X[perm], band[perm]

    # io ------------------------------------------------------------------------------------------------------
    def to_json(self) -> dict:
        return {"scale": self.scale, "items": self.items, "marginals": self.marginals.tolist(), "corr": self.corr.tolist(),
                "n_source": self.n_source, "notes": self.notes}

    @classmethod
    def from_json(cls, d: dict) -> "ItemModel":
        return cls(scale=d["scale"], items=[tuple(x) for x in d["items"]], marginals=np.array(d["marginals"]),
                   corr=np.array(d["corr"]), n_source=d["n_source"], notes=d.get("notes", {}))

    def summary(self, X: np.ndarray | None = None) -> dict:
        """Marginal and correlation fidelity of a sample against the fitted model (for the data card)."""
        out = {"scale": self.scale, "n_source": self.n_source, "items": [nm for nm, _ in self.items]}
        if X is not None:
            m = np.zeros_like(self.marginals)
            for j, (_, r) in enumerate(self.items):
                m[j, : r + 1] = np.bincount(X[:, j], minlength=r + 1)[: r + 1] / len(X)
            out["marginal_max_abs_diff"] = float(np.abs(m - self.marginals).max())
            Zs = np.column_stack([_norm_ppf(np.clip((_midranks(X[:, j]) - 0.5) / len(X), 1e-4, 1 - 1e-4)) for j in range(len(self.items))])
            Cs = np.corrcoef(Zs, rowvar=False)
            iu = np.triu_indices(len(self.items), 1)
            out["corr_max_abs_diff"] = float(np.abs(Cs[iu] - self.corr[iu]).max())
            out["corr_mean_abs_diff"] = float(np.abs(Cs[iu] - self.corr[iu]).mean())
            out["total_mean"] = float(X.sum(1).mean()); out["total_sd"] = float(X.sum(1).std())
        return out


# loaders for the two real sources -------------------------------------------------------------------------------
def load_pdch_hamd17(xlsx: Path) -> tuple[np.ndarray, list[str]]:
    """PDCH HAMD_annotation(_en).xlsx: columns Serial, 1..17, total. Returns (X [n,17], serials)."""
    z = zipfile.ZipFile(xlsx)
    ss = re.findall(r"<si>.*?</si>", z.read("xl/sharedStrings.xml").decode(), flags=re.S)
    strs = ["".join(re.findall(r"<t[^>]*>([^<]*)</t>", s)) for s in ss]
    sh = z.read("xl/worksheets/sheet1.xml").decode()
    rows = []
    for r in re.findall(r"<row[^>]*>(.*?)</row>", sh, flags=re.S):
        cells = re.findall(r'<c r="([A-Z]+)\d+"(?: [^>]*?t="(\w+)")?[^>]*>(?:<v>([^<]*)</v>)?', r)
        d = {col: (strs[int(v)] if t == "s" and v != "" else v) for col, t, v in cells}
        rows.append(d)
    header = rows[0]
    cols = [c for c in sorted(header, key=lambda c: (len(c), c)) if header[c] in {str(i) for i in range(1, 18)}]
    cols = sorted(cols, key=lambda c: int(header[c]))
    X, serials = [], []
    for d in rows[1:]:
        try:
            vals = [int(float(d.get(c, ""))) for c in cols]
        except ValueError:
            continue
        X.append(vals); serials.append(d.get("A", ""))
    X = np.array(X, dtype=int)
    for j, (_, r) in enumerate(HAMD17_ITEMS):
        X[:, j] = np.clip(X[:, j], 0, r)
    return X, serials


def load_edaic_phq8(csv_path: Path) -> tuple[np.ndarray, list[str]]:
    rows = list(csv.DictReader(open(csv_path)))
    cols = [k for k in rows[0] if k.startswith("PHQ8_")]
    assert len(cols) == 8, cols
    X = np.array([[int(r[c]) for c in cols] for r in rows], dtype=int)
    return X, [r["Participant"] for r in rows]


# small numerics without scipy ------------------------------------------------------------------------------------
def _midranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort"); ranks = np.empty(len(x), dtype=float)
    sx = x[order]; i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _norm_ppf(p):
    """Acklam's rational approximation of the standard normal quantile (|rel err| < 1.2e-9)."""
    p = np.asarray(p, dtype=float)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    out = np.empty_like(p)
    lo, hi = 0.02425, 1 - 0.02425
    m = p < lo
    q = np.sqrt(-2 * np.log(p[m])); out[m] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    m = p > hi
    q = np.sqrt(-2 * np.log(1 - p[m])); out[m] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    m = (p >= lo) & (p <= hi)
    q = p[m] - 0.5; r = q * q
    out[m] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    return out


def _nearest_psd(C: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    w, V = np.linalg.eigh((C + C.T) / 2)
    w = np.clip(w, eps, None)
    C2 = V @ np.diag(w) @ V.T
    dd = np.sqrt(np.diag(C2)); C2 = C2 / dd[:, None] / dd[None, :]
    np.fill_diagonal(C2, 1.0)
    return C2


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser(description="fit the item models from the real label files and write them as JSON")
    ap.add_argument("--pdch", default="data/pdch/depression_instances/HAMD_annotation_en.xlsx")
    ap.add_argument("--edaic", default="data/edaic/labels/detailed_lables.csv")
    ap.add_argument("--out", default="gym/population/item_models.json")
    ap.add_argument("--n-check", type=int, default=5000)
    a = ap.parse_args()
    models = {}
    X, _ = load_pdch_hamd17(Path(a.pdch)); m = ItemModel.fit("hamd17", X, HAMD17_ITEMS); models["hamd17"] = m
    X2, _ = load_edaic_phq8(Path(a.edaic)); m2 = ItemModel.fit("phq8", X2, PHQ8_ITEMS); models["phq8"] = m2
    for k, m in models.items():
        S = m.sample(a.n_check, seed=1)
        print(k, json.dumps(m.summary(S)))
    json.dump({k: m.to_json() for k, m in models.items()}, open(a.out, "w"), indent=1)
    print("written", a.out)
