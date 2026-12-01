"""Prepare a pool: one 'typed' line per patient in <out>/patients.jsonl (vector, persona, family, sub-type, affect
background, and - for patients taken over from an existing pool - the narrative). build_population.py --redo-pids then renders the
prompt (gym/population/v13.py), writes a narrative where there is none, and runs the checker probe.

  take over an existing pool (planted vectors kept; personas drawn again under the current rule and narratives written anew; types
  re-assigned to the current shares, a patient keeps its previous type while that type's quota lasts; patients with an excluded
  vector are replaced by new ones):
      v13_prepare.py --src <v12 pool> --out <v13 pool> --seed <assignment seed>
  a new pool (validation: own patients per family):
      v13_prepare.py --out <v13 pool> --family qwen38-27b --n 512 --seed <pool seed> [--balanced]
  replacements for dropped patients (same sub-type, new vector and persona; appended with new pids):
      v13_prepare.py --out <v13 pool> --replace-dropped
Vectors: IG_ITEM_MODEL must point at the calibrated model (item_models_v12.json); excluded are the IMPLAUSIBLE rule
and the consistency rule (no depressed mood with suicidal ideation >= 2 or a total >= 20).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
os.environ["IG_VECTOR_RULES"] = "v13"
import build_population as bp  # noqa: E402
from gym.population import v13  # noqa: E402
from gym.population.vectors import ItemModel  # noqa: E402


def excluded(vec: dict) -> bool:
    return bp.implausible(vec) or bp.IMPLAUSIBLE(vec)


def latest(path: Path) -> dict[int, dict]:
    out = {}
    if path.exists():
        for l in open(path):
            r = json.loads(l); out[r["pid"]] = r
    return out


def new_patient(model, pid: int, seed: int, family: str, type_name: str, stratum_index: int) -> dict:
    """A fresh patient of a given sub-type: vector re-drawn until it is admissible and compatible with the type."""
    rng = np.random.default_rng([seed, pid, 13])
    # stratum_index None = the natural severity mix of the fitted model (equal strata would over-represent the 0-7 band)
    stratum = None if stratum_index is None else bp.STRATA[stratum_index % len(bp.STRATA)]
    for _ in range(2000):
        vec = bp.draw_vector(model, rng, stratum)
        if not excluded(vec) and v13.compatible(type_name, vec):
            break
    else:
        raise RuntimeError(f"no vector for {type_name} in {stratum}")
    demo = bp.sample_demographics(rng)
    return {"pid": pid, "scale": "hamd17", "vector": vec, "total": int(sum(vec.values())), "stratum": stratum[0] if stratum else None, "demographics": demo,
            "family": family, "type": type_name, "affect": v13.draw_affect(rng, vec, type_name), "seed": seed, "origin": {"new": True}}


def typed_line(p: dict) -> dict:
    f = v13.factors_for(p["type"], p["affect"])
    return {**p, "v13": True, "factors": f.as_dict(), "manipulated": v13.MANIPULATED[p["type"]], "status": "typed", "attempt": 0,
            "built": time.strftime("%Y-%m-%dT%H:%M:%S")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--src", default=None); ap.add_argument("--family", default=None)
    ap.add_argument("--n", type=int, default=None); ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--balanced", action="store_true", help="equal numbers per sub-type instead of the type shares")
    ap.add_argument("--pids-file", default=None, help="with --src: take over only these pids (JSON list or {'pids': [...]}; the GLM test pool: the 512 "
                    "patients of the earlier test evaluation)")
    ap.add_argument("--as-is", action="store_true", help="with --src: take over the KEPT patients of a pool exactly as they are (vector, "
                    "persona, narrative, sub-type; failed_pids excluded, no quota re-assignment)")
    ap.add_argument("--with-failed", action="store_true", help="with --as-is: take over the dropped patients too (every patient with a narrative)")
    ap.add_argument("--retype", action="store_true", help="with --as-is: re-assign the sub-types to the quotas of the current shares (IG_TYPE_SHARES=v14); "
                    "a patient keeps its type while the quota lasts, the surplus goes to the short types")
    ap.add_argument("--keep-personas", action="store_true", help="with --src: keep the previous persona and narrative of each patient")
    ap.add_argument("--replace-dropped", action="store_true", help="append a new patient of the same sub-type for every pid in failed_pids.json that has no replacement yet")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); fp = out / "patients.jsonl"
    model = ItemModel.from_json(json.load(open(os.environ["IG_ITEM_MODEL"]))["hamd17"])
    assert "v12" in os.environ["IG_ITEM_MODEL"], "calibrated item model expected"
    lines = []
    if a.replace_dropped:
        cur = latest(fp); failed = json.load(open(out / "failed_pids.json"))
        replaced = {r["origin"]["replaces"] for r in cur.values() if (r.get("origin") or {}).get("replaces") is not None}
        seed = next(iter(cur.values()))["seed"]; nxt = max(cur) + 1
        for pid in failed:
            if pid in replaced:
                continue
            old = cur[pid]
            p = new_patient(model, nxt, seed, old["family"], old["type"], None)
            p["origin"] = {"new": True, "replaces": pid}; lines.append(typed_line(p)); nxt += 1
        print(f"[prepare] {len(lines)} replacements for {len(failed)} dropped patients -> pids {[l['pid'] for l in lines][:3]}...")
    elif a.src and a.as_is:
        assert not fp.exists(), f"{fp} exists"
        srcp = Path(a.src); bad = set(json.load(open(srcp / "failed_pids.json"))) if (srcp / "failed_pids.json").exists() else set()
        if a.with_failed:
            bad = set()
        src = {k: r for k, r in latest(srcp / "patients.jsonl").items() if r.get("status") == "probed" and k not in bad and r.get("type") and r.get("narrative")}
        retyped = {}; affect = {k: r.get("affect", "mid") for k, r in src.items()}
        if a.retype:
      # the current build: re-assign the sub-types to the
      # quotas of the current shares (IG_TYPE_SHARES); a patient keeps its current sub-type while the quota lasts, the surplus
            # goes to the sub-types that are short, at random and compatible with the vector (v13.assign_types). The narrative
            # does not depend on the sub-type; the affect is kept unless it conflicts with the new sub-type; the probe is redone.
            seed0 = next(iter(src.values()))["seed"]
            types = v13.assign_types({k: r["vector"] for k, r in src.items()}, seed0 + 14, {k: r["type"] for k, r in src.items()}, weights=v13.TYPES)
            retyped = {k: src[k]["type"] for k in src if types[k] != src[k]["type"]}
            for k in retyped:
                if affect[k] != "mid" and v13.AFFECT_CONFLICTS[affect[k]](src[k]["vector"], types[k]):
                    affect[k] = "mid"
        for k in sorted(src):
            r = src[k]
            p = {"pid": k, "scale": r["scale"], "vector": r["vector"], "total": r["total"], "stratum": r.get("stratum"), "demographics": r["demographics"],
                 "family": r["family"], "type": types[k] if k in retyped else r["type"], "affect": affect[k], "seed": r["seed"],
                 "narrative": r["narrative"],
                 "origin": {"pop": srcp.name, "attempt": r.get("attempt"), "as_is": True, "replaces": (r.get("origin") or {}).get("replaces"),
                            **({"type_v13": retyped[k]} if k in retyped else {})}}
            assert not excluded(r["vector"]), k
            lines.append(typed_line(p))
        print(f"[prepare] {srcp.name}: {len(lines)} kept patients taken over as they are (vector, persona, narrative"
              f"{', sub-type' if not retyped else ''}); re-typed {len(retyped)}: "
              f"{dict(collections.Counter((v, types[k]) for k, v in retyped.items()))}")
    elif a.src:
        assert not fp.exists(), f"{fp} exists"
        src = {k: r for k, r in latest(Path(a.src) / "patients.jsonl").items() if r.get("status") == "probed"}
        if a.pids_file:
            sel = json.load(open(a.pids_file)); sel = set(sel["pids"] if isinstance(sel, dict) else sel)
            src = {k: r for k, r in src.items() if k in sel}; assert len(src) == len(sel), (len(src), len(sel))
        seed = a.seed if a.seed is not None else next(iter(src.values()))["seed"]
        gone = sorted(k for k, r in src.items() if excluded(r["vector"]))
        kept = {k: r for k, r in src.items() if k not in gone}
        fam = collections.Counter(r["family"] for r in src.values()).most_common(1)[0][0]
        keep_type = {k: v13.TYPE_OF.get(r["manipulated"]) for k, r in kept.items()}
        # the pool's size is fixed: quotas over all patients, the replaced ones take what the kept ones leave
        q = v13.quotas(len(src))
        types = v13.assign_types({k: r["vector"] for k, r in kept.items()}, seed, keep_type,
                                 weights={t: n / len(src) for t, n in q.items()})
        rng = np.random.default_rng([seed, 131])
    #one persona rule for every pool. The planted vector is what is taken over from the earlier build;
    # the persona is drawn again under the current rule (ages 18-65, students about 6%), so the narrative is written anew at
        # the first attempt. --keep-personas restores the earlier behaviour (persona and narrative kept).
        for k in sorted(kept):
            r = kept[k]
            p = {"pid": k, "scale": r["scale"], "vector": r["vector"], "total": r["total"], "stratum": r.get("stratum"),
                 "demographics": r["demographics"], "family": r["family"], "type": types[k],
                 "affect": v13.draw_affect(rng, r["vector"], types[k]), "seed": r["seed"], "narrative": r["narrative"],
                 "origin": {"pop": Path(a.src).name, "attempt": r.get("attempt"), "type_v12": r["manipulated"]}}
            if not a.keep_personas:
                p["origin"]["persona_v12"] = r["demographics"]
                p["demographics"] = bp.sample_demographics(np.random.default_rng([seed, k, 17])); del p["narrative"]
            lines.append(typed_line(p))
        have = collections.Counter(types.values()); short = [t for t in q for _ in range(q[t] - have[t])]
        assert len(short) == len(gone), (len(short), len(gone))
        nxt = max(src) + 1
        strat = {s[0]: i for i, s in enumerate(bp.STRATA)}
        for j, (pid_old, t) in enumerate(zip(gone, short)):
            p = new_patient(model, nxt + j, seed, fam, t, None)
            p["origin"] = {"new": True, "replaces": pid_old, "why": "excluded vector"}; lines.append(typed_line(p))
        print(f"[prepare] {Path(a.src).name}: {len(kept)} taken over ({sum(types[k] == keep_type[k] for k in kept)} keep their previous type), "
              f"{len(gone)} with an excluded vector replaced")
    else:
        assert not fp.exists(), f"{fp} exists"
        assert a.family and a.n and a.seed is not None
        # vectors and personas first, from the natural severity mix; then the sub-types, so that the 0-7 band is not lost
        # (a hard sub-type takes no patient of that band - drawing per pre-assigned type would reject them)
        people = {}
        for pid in range(a.n):
            rng = np.random.default_rng([a.seed, pid, 13])
            for _ in range(2000):
                vec = bp.draw_vector(model, rng, None)
                if not excluded(vec):
                    break
            people[pid] = (vec, bp.sample_demographics(rng), rng)
        w = {t: 1 / len(v13.TYPES) for t in v13.TYPES} if a.balanced else None
        types = v13.assign_types({p: x[0] for p, x in people.items()}, a.seed, None, weights=w)
        for pid, (vec, demo, rng) in people.items():
            lines.append(typed_line({"pid": pid, "scale": "hamd17", "vector": vec, "total": int(sum(vec.values())), "stratum": None,
                                     "demographics": demo, "family": a.family, "type": types[pid],
                                     "affect": v13.draw_affect(rng, vec, types[pid]), "seed": a.seed, "origin": {"new": True}}))
        print(f"[prepare] new pool {out.name}: {len(lines)} patients, family {a.family}, seed {a.seed}")
    with open(fp, "a") as fh:
        for l in lines:
            fh.write(json.dumps(l, ensure_ascii=False) + "\n")
    cur = latest(fp)
    c = collections.Counter(r["type"] for r in cur.values()); s = collections.Counter(r.get("stratum") for r in cur.values()); af = collections.Counter(r["affect"] for r in cur.values())
    print(f"[prepare] {fp}: {len(cur)} patients; types {dict(c)}; strata {dict(s)}; affect {dict(af)}; excluded vectors {sum(excluded(r['vector']) for r in cur.values())}; "
          f"incompatible {sum(not v13.compatible(r['type'], r['vector']) for r in cur.values())}")
    json.dump({"pids": [l["pid"] for l in lines]}, open(out / "prepared_pids.json", "w"))


if __name__ == "__main__":
    main()
