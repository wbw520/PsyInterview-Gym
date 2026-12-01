"""Build a population of simulated patients: vectors + factors + demographics -> narratives (generator LLM) -> leakage /
coverage checks -> patient system prompts -> probe interviews (simulator family) -> non-LLM factor statistics.

The reader step (recoverability, minimising / denying checks) runs separately (`scripts/read_population.py`) because the
reader needs two nodes. Every artefact is a JSONL line per patient under <out>/; nothing is overwritten (re-runs skip
patients already done), so a build can be resumed.

    python scripts/build_population.py --out outputs/interview-gym/pop_dev0 --n 40 --scale hamd17 \
        --generator kimi-k26-ep8 --simulators qwen38-27b --seed 20261101 --workers 16
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gym.population.vectors import ItemModel, HAMD17_ITEMS  # noqa: E402
from gym.population.factors import Factors, sample_factors, all_manipulations  # noqa: E402
from gym.population.framework import (ANCHORS, answered, PATIENT_TRIES, narrative_prompt, render_patient_system_prompt, render_bare_system_prompt, probe_script,
                                      level_text, reminder_for, patient_view)  # noqa: E402
from gym.check.nonllm import leakage, productivity, tangential_share, low_insight_share, affect_intensity, item_lexicon_from_anchors  # noqa: E402
from gym.sim.client import chat, no_think  # noqa: E402

NARR_SRC: dict = {}
PREV: dict = {}
OCCUPATIONS = ["primary-school teacher", "delivery driver", "accountant", "nurse", "shop assistant", "software developer",
               "construction worker", "university student", "retired postal worker", "restaurant cook", "sales manager",
               "bus driver", "pharmacist", "graphic designer", "warehouse worker", "civil servant", "hairdresser", "farmer",
               "call-centre agent", "unemployed, previously a mechanic"]
LIVING = ["alone", "with a partner", "with partner and two children", "with parents", "with a flatmate", "with an adult daughter",
          "alone since a divorce last year", "with husband and a 6-year-old son", "in a student dormitory"]


def FAMILY_OF(name: str) -> str:
    """Endpoint replicas are named <family>-<digit>; the family is what the checks and the family matrix use."""
    head, _, tail = name.rpartition("-")
    return head if tail.isdigit() and head else name


# Severity strata. HAMD-17 total-score
# bands 0-7 / 8-16 / 17-23 / >= 24, equal shares, assigned by pid independently of the style cell and the family. Within a
# stratum the whole latent vector is shifted (the insight item is not shifted) and draws are kept only if the total falls in
# the band, so the item profile within each band still follows the fitted copula. Not-depressed people have insight 0 by the
# HAMD definition. Shifts calibrated on 40,000 draws: medians 3 / 12 / 20 / 29.
STRATA = [("normal", 0, 7, -1.2), ("mild", 8, 16, -0.3), ("moderate", 17, 23, 0.3), ("severe", 24, 52, 0.6)]


# the current build: vectors with no depressed mood but clear suicidal ideation or a high total are not
# used - 0.7% of the earlier training and validation patients, none of the 99 PDCH clinician ratings the copula was fitted on (the
# copula keeps pairwise correlations only). Other rare combinations (retardation with agitation, weight loss without the
# gastrointestinal item) occur in the real ratings and stay. Switched on with IG_VECTOR_RULES=v13; earlier builds are unchanged.
def implausible(vec: dict) -> bool:
    return vec["depressed_mood"] == 0 and (vec["suicide"] >= 2 or sum(vec.values()) >= 20)


VECTOR_RULES = os.environ.get("IG_VECTOR_RULES", "")


def draw_vector(model: ItemModel, rng: np.random.Generator, stratum: tuple | None) -> dict:
    names = [n for n, _ in model.items]
    if stratum is None:
        for _ in range(100):
            vec = dict(zip(names, map(int, model.sample(1, seed=int(rng.integers(1 << 31)))[0])))
            if VECTOR_RULES != "v13" or not implausible(vec):
                return vec
        raise RuntimeError("no plausible vector")
    _, lo, hi, sh = stratum
    shift = np.array([0.0 if n == "insight" else sh for n in names])
    for _ in range(100):
        S = model.sample(64, seed=int(rng.integers(1 << 31)), shift=shift); t = S.sum(1)
        for k in np.where((t >= lo) & (t <= hi))[0]:
            vec = dict(zip(names, map(int, S[k])))
            if stratum[0] == "normal":
                vec["insight"] = 0
            if VECTOR_RULES != "v13" or not implausible(vec):
                return vec
            if VECTOR_RULES != "v13":
                break
    raise RuntimeError(f"no vector in stratum {stratum}")


# Speaking styles that contradict a planted level: the vector is re-drawn until the pair is compatible.
CONFLICTS = {
    "productivity=high": lambda v: v["retardation"] >= 2,        # talks at length vs clearly slowed thought and speech
    "productivity=low": lambda v: v["agitation"] >= 2 or v["anxiety_psychic"] >= 3,   # a few words vs restless, talkative 
    "affect_intensity=low": lambda v: v["depressed_mood"] >= 3,  # no feeling words vs moderate-to-severe, tearful low mood
    "affect_intensity=high": lambda v: v["depressed_mood"] == 0, # strong emotional wording vs no low mood at all
    "disclosure=verbose_tangential": lambda v: v["retardation"] >= 2,   # talks a lot, drifts vs slowed, brief, little initiative 
    "disclosure=denying": lambda v: v["suicide"] >= 4,           # vague, denying opening vs a recent attempt as the reason for coming 
}


# Clinically implausible vectors, redrawn for every patient (: severe agitation and severe retardation in
# the same week).
IMPLAUSIBLE = lambda v: (v["retardation"] >= 3 and v["agitation"] >= 3) or (v["retardation"] >= 3 and v["work_and_activities"] <= 1)


# Coherent personas ( audit: independent draws gave e.g. a 19-year-old teacher living with a husband and a
# 6-year-old son): age ranges per occupation and per living situation; a draw that violates them is redrawn.
OCC_AGE = {"university student": (19, 26), "retired postal worker": (60, 67), "primary-school teacher": (23, 65),
           "nurse": (22, 65), "pharmacist": (25, 65), "software developer": (21, 60), "sales manager": (26, 65),
           "civil servant": (22, 65)}
LIVING_AGE = {"with parents": (19, 35), "in a student dormitory": (19, 26), "with husband and a 6-year-old son": (25, 48),
              "with partner and two children": (26, 55), "with an adult daughter": (45, 67),
              "alone since a divorce last year": (27, 67)}
LIVING_OCC = {"in a student dormitory": {"university student", "graduate student"}}
LIVING_GENDER = {"with husband and a 6-year-old son": {"female"}}   # keeps the simulators' pronouns consistent


# the current build: ages 18-65, the range of the source of the item model (PDCH, Cao et al. 2025: 100 inpatients aged
# 18 to 65, 48% male); the earlier build drew 19-67 without a source. Only newly drawn patients are affected; patients taken over from
# earlier keep their persona. The per-occupation and per-living ranges are clipped to the range; a lower bound of 19 becomes 18.
AGE_LO, AGE_HI = (18, 65) if os.environ.get("IG_VECTOR_RULES", "") == "v13" else (19, 67)


#in earlier a student was 1 of 20 occupations but admissible only at 19-26, so the rejection left
# under 1% students although a sixth of the patients are that young. The shares in STUDENT_P are my choice (no source: PDCH
# reports no occupations).
V13_PERSONA = os.environ.get("IG_VECTOR_RULES", "") == "v13"
# share of students by age: 'university student' to 24, 'graduate student' from 25
STUDENT_P = {(18, 22): 0.45, (23, 26): 0.25, (27, 35): 0.06}


def _clip(lo: int, hi: int) -> tuple[int, int]:
    return (AGE_LO if lo <= 19 else lo), min(hi, AGE_HI)


def sample_demographics(rng: np.random.Generator) -> dict:
    while True:
        d = {"age": int(rng.integers(AGE_LO, AGE_HI + 1)), "gender": str(rng.choice(["female", "male"])),
             "occupation": str(rng.choice(OCCUPATIONS)), "lives with": str(rng.choice(LIVING))}
        if V13_PERSONA:   # the occupation follows the age: students at 18-35, fewer with age (about 8% of all patients)
            p_s = next((p for (lo_s, hi_s), p in STUDENT_P.items() if lo_s <= d["age"] <= hi_s), 0.0)
            if rng.random() < p_s:
                d["occupation"] = "university student" if d["age"] <= 24 else "graduate student"
            elif d["occupation"] == "university student":
                continue
            if d["occupation"] in ("university student", "graduate student"):       # the age is settled by STUDENT_P
                if d["lives with"] == "in a student dormitory" and d["age"] > 30:
                    continue
                if d["lives with"] in LIVING_AGE and d["lives with"] != "in a student dormitory":
                    lo2, hi2 = _clip(*LIVING_AGE[d["lives with"]])
                    if not lo2 <= d["age"] <= hi2:
                        continue
                if d["lives with"] in LIVING_GENDER and d["gender"] not in LIVING_GENDER[d["lives with"]]:
                    continue
                return d
        lo, hi = _clip(*OCC_AGE.get(d["occupation"], (19, 67)))
        lo2, hi2 = _clip(*LIVING_AGE.get(d["lives with"], (19, 67)))
        if not (max(lo, lo2) <= d["age"] <= min(hi, hi2)):
            continue
        if d["lives with"] in LIVING_OCC and d["occupation"] not in LIVING_OCC[d["lives with"]]:
            continue
        if d["lives with"] in LIVING_GENDER and d["gender"] not in LIVING_GENDER[d["lives with"]]:
            continue
        return d


def parse_json_obj(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def zero_level_symptoms_present(checker: str, narr: dict, vector: dict, seed: int) -> list[str]:
    """Consistency check: does any symptom planted at level 0 appear in the paragraphs of OTHER items?
    Asked to the generator model at temperature 0; returns the offending item ids."""
    zeros = [it for it in ANCHORS["items"] if vector[it["id"]] == 0 and it["id"] not in ("insight",)]
    if not zeros:
        return []
    others = "\n".join(f"[{it['id']}] {narr[it['id']]}" for it in ANCHORS["items"] if vector[it["id"]] > 0)
    spec = "\n".join(f"- {it['id']}: {it['label']} (e.g. {level_text(it['id'], 1)})" for it in zeros)
    msgs = [{"role": "system", "content": "You check background notes for consistency. Answer with JSON only."},
            {"role": "user", "content": f"Notes (one paragraph per item):\n{others}\n\nThe patient must NOT have these symptoms:\n{spec}\n\n"
                                        "Does any paragraph above describe or clearly imply one of these symptoms? Output "
                                        '{"present": ["<item_id>", ...]} (empty list if none).'}]
    r = chat(checker, msgs, max_tokens=200, temperature=0.0, seed=seed, extra=no_think(checker))
    d = parse_json_obj(r["text"]) or {}
    ids = {it["id"] for it in zeros}
    return [x for x in (d.get("present") or []) if x in ids]


def make_narrative(generator: str, vector: dict, demo: dict, seed: int, tries: int = 5) -> tuple[dict | None, dict]:
    v13n = VECTOR_RULES == "v13"
    if v13n:
        from gym.population import v13 as _v13
    msgs = _v13.narrative_messages(vector, demo) if v13n else narrative_prompt(vector, demo)
    info = {"attempts": 0, "reasons": []}
    feedback = None
    if v13n:
        tries = max(tries, 8)        # the consistency check sends more drafts back
    for t in range(tries):
        info["attempts"] += 1
        m = msgs if not feedback else msgs + [{"role": "user", "content": feedback}]
        r = chat(generator, m, max_tokens=2500, temperature=0.8, seed=seed + t, extra=no_think(generator))
        narr = parse_json_obj(r["text"])
        if not narr:
            info["reasons"].append("not-json"); continue
        missing = [it["id"] for it in ANCHORS["items"] if not str(narr.get(it["id"], "")).strip()]
        if missing:
            info["reasons"].append(f"missing:{missing[:3]}"); continue
        fake = [{"role": "patient", "text": " ".join(str(narr[it["id"]]) for it in ANCHORS["items"])}]
        lk = leakage(fake)
        if lk["leaked"]:
            info["reasons"].append(f"leak:{list(lk['leak_hits'])[:2]}"); continue
        if v13n:
            # check and REPAIR in place: sending a whole draft back for grading words or one inconsistent
            # paragraph oscillated - 12 of 40 test narratives were still failing after 8 drafts, 4.5 drafts on average
            clean = _v13.zero_plain({it["id"]: str(narr[it["id"]]).strip() for it in ANCHORS["items"]}, vector); left = None
            for rnd in range(5):
                r = chat(generator, _v13.consistency_prompt(clean, vector), max_tokens=900, temperature=0.0, seed=seed + t + 50 * rnd, extra=no_think(generator))
                found = parse_json_obj(r["text"]) or {}
        # narrow second check against the work paragraph. First two repair rounds of a draft only: run in every
                # round it kept finding something new, the repair did not converge (2.6 drafts and ~10 repair rounds per
                # narrative against 1.5 drafts before) and the patient cards stood idle behind the writer.
                if int(vector.get("work_and_activities", 0)) > 0 and rnd < 2:
                    r2 = chat(generator, _v13.work_check_prompt(clean), max_tokens=1800, temperature=0.0, seed=seed + t + 50 * rnd + 3, extra=no_think(generator))
                    found["contradictions"] = list(found.get("contradictions") or []) + list((parse_json_obj(r2["text"]) or {}).get("contradictions") or [])
                plan = _v13.repair_plan(found, clean, vector, demo)
                left = len(plan)
                if not plan:
                    break
                info["reasons"].append(f"repair{rnd + 1}:{sorted(plan)[:4]}")
                rr = chat(generator, _v13.repair_messages(clean, vector, demo, plan), max_tokens=1500, temperature=0.6, seed=seed + t + 50 * rnd + 7, extra=no_think(generator))
                fix = parse_json_obj(rr["text"]) or {}
                for iid in plan:
                    if str(fix.get(iid, "")).strip():
                        clean[iid] = str(fix[iid]).strip()
                clean = _v13.zero_plain(clean, vector)
            if left:
                info["reasons"].append(f"inconsistent-after-repair:{left}")
                feedback = None
                continue
            narr = clean
            lk = leakage([{"role": "patient", "text": " ".join(narr.values())}])
            if lk["leaked"]:
                info["reasons"].append(f"leak:{list(lk['leak_hits'])[:2]}"); continue
        present = zero_level_symptoms_present(generator, narr, vector, seed + t)
        if present:
            info["reasons"].append(f"inconsistent:{present[:3]}")
            feedback = ("Your previous notes described or implied symptoms that this patient must NOT have: "
                        + ", ".join(present) + ". Rewrite ALL notes so that these symptoms appear nowhere (their own items say "
                        "they are as usual), keeping every other item exactly at its required level.")
            continue
        return {it["id"]: str(narr[it["id"]]).strip() for it in ANCHORS["items"]}, info
    return None, info


def run_probe(simulator: str, system_prompt: str, seed: int, temperature: float, max_tokens: int = 320) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt}]
    transcript = []
    for q in probe_script():
        msgs.append({"role": "user", "content": q["question"]})
        ans = ""; retries = 0
        for k in range(PATIENT_TRIES):   # the simulator occasionally emits EOS at once (empty answer): resample with a new seed
            r = chat(simulator, msgs, max_tokens=max_tokens, temperature=temperature, seed=seed + 1000 * k, extra=no_think(simulator))
            ans = (r["text"] or "").strip()
            if answered(ans):
                break
            retries += 1
        transcript.append({"role": "interviewer", "item": q["item"], "ask": q["ask"], "text": q["question"]})
        transcript.append({"role": "patient", "item": q["item"], "ask": q["ask"], "text": ans, "empty_retries": retries,
                           "completion_tokens": r["usage"].get("completion_tokens"), "finish": r["finish_reason"]})
        msgs.append({"role": "assistant", "content": ans})
    return transcript


def build_one(pid: int, args, model: ItemModel, lex: dict, families: list[str]) -> dict:
    rng = np.random.default_rng(args.seed * 1_000_003 + pid)
    names = [n for n, _ in model.items]
    n_cells_s = len(all_manipulations()) + 1
    stratum = STRATA[(pid // n_cells_s) % len(STRATA)] if args.severity_strata else None
    vec = draw_vector(model, rng, stratum)
    if args.only_manipulations is not None:          # an EMPTY list means defaults only (ablation batches)
        pool = [Factors()] + [m for m in all_manipulations() if m.manipulated in args.only_manipulations]
        f = pool[pid % len(pool)]
    elif args.balanced_factors:
        manips = all_manipulations()
        f = Factors() if pid % (len(manips) + 1) == 0 else manips[pid % (len(manips) + 1) - 1]
    else:
        f = sample_factors(rng)
    for _ in range(200):                               # re-draw the vector until the speaking style does not contradict it
        bad = CONFLICTS.get(f.manipulated)
        if (not bad or not bad(vec)) and not IMPLAUSIBLE(vec):
            break
        vec = draw_vector(model, rng, stratum)
    demo = sample_demographics(rng)
    # family assignment must be independent of the factor cell (pid % n_cells): take the cell-stride quotient, then a replica
    # of that family round-robin. (Round 6 used pid % n_endpoints and, with 9 cells x 6 endpoints, every cell landed on ONE family.)
    fam_list = sorted({FAMILY_OF(e) for e in families})
    prev = PREV.get(pid)
    if prev is not None:                         # a regenerated patient keeps its family (and its factor cell) - never reassigned
        f = Factors.from_dict(prev["factors"])
        family = prev["family"]
        replicas = [e for e in families if FAMILY_OF(e) == family]
        endpoint_name = replicas[args.attempt % len(replicas)]
    else:
        family = endpoint_name = None
    if family is None:
        n_cells = (len([m for m in all_manipulations() if m.manipulated in args.only_manipulations]) + 1
                   if args.only_manipulations is not None else len(all_manipulations()) + 1)   # = the size of the cell cycle actually used
        k_str = len(STRATA) if args.severity_strata else 1    # strata take the first stride, families the next one
        family = fam_list[(pid // (n_cells * k_str)) % len(fam_list)]
        replicas = [e for e in families if FAMILY_OF(e) == family]
        endpoint_name = replicas[(pid // (n_cells * k_str * len(fam_list))) % len(replicas)]
    if prev is not None:
        vec = prev["vector"]                      # a regenerated patient keeps its planted vector (only narrative + probe are new)
    v13t = prev.get("type") if prev is not None and prev.get("v13") else None
    if v13t:
        from gym.population import v13
        demo = prev["demographics"]; f = v13.factors_for(v13t, prev.get("affect", "mid"))
    rec = {"pid": pid, "scale": args.scale, "vector": vec, "total": int(sum(vec.values())), "stratum": stratum[0] if stratum else None, "factors": f.as_dict(),
           "manipulated": f.manipulated, "demographics": demo, "family": family, "endpoint": endpoint_name, "generator": args.generator,
           "seed": args.seed, "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
    rec["attempt"] = args.attempt
    bseed = int(prev.get("seed", args.seed)) if v13t else args.seed
    if v13t:
        rec.update({"v13": True, "type": v13t, "affect": prev.get("affect", "mid"), "manipulated": v13.MANIPULATED[v13t], "stratum": prev.get("stratum"),
                    "seed": prev.get("seed", args.seed), "origin": prev.get("origin")})
    if v13t and prev.get("status") == "typed" and prev.get("narrative"):
        narr, info = prev["narrative"], {"attempts": 0, "reasons": [], "reused_from": (prev.get("origin") or {}).get("pop")}
    elif v13t and getattr(args, "keep_narratives", False) and prev.get("narrative"):
        narr, info = prev["narrative"], {"attempts": 0, "reasons": [], "reused_from": "previous attempt"}     # keeps the narrative, only the
    # interview, reading and audit are redone; a replacement patient (new vector and persona) still gets a narrative of its own
    elif args.narratives_from:                     # paired ablations: reuse the exact narrative of the same pid
        src = NARR_SRC.get(pid)
        narr, info = (src, {"attempts": 0, "reasons": [], "reused_from": args.narratives_from}) if src else (None, {"attempts": 0, "reasons": ["no source narrative"]})
    else:
        narr, info = make_narrative(args.generator, vec, demo, seed=bseed * 7 + pid + 100_000 * args.attempt)
    rec["narrative_info"] = info
    if narr is None:
        rec["status"] = "narrative_failed"; return rec
    rec["narrative"] = narr
    if args.framework == "bare":
        sp = render_bare_system_prompt(demo, narr)
    else:
        sp = render_patient_system_prompt(demo, narr, f, max_sentences=6 if f.productivity == "high" else 2, variant=args.framework,
                                          vector=vec)
    rec["framework"] = args.framework
    rec["reminder"] = reminder_for(f) if args.framework == "full" else None
    if v13t:
        sp, rec["reminder"] = v13.render(demo, narr, vec, v13t, rec["affect"]); rec["framework"] = "v13"
    rec["system_prompt"] = sp
    if args.probe == "sighd3":
        from gym.interviewer.sighd_v3 import administer_v3
        tr = administer_v3(endpoint_name, sp, args.judge, seed=bseed + pid + 100_000 * args.attempt, observe=args.observe,
                           temperature=args.temperature, recheck_vector=vec if args.recheck else None, reminder=rec["reminder"],
                           recheck_over=bool(v13t))
    elif args.probe == "sighd":
        from gym.interviewer.sighd import administer
        tr = administer(endpoint_name, sp, args.judge, seed=bseed + pid + 100_000 * args.attempt, mode=args.probe_mode,
                        observe=args.observe, temperature=args.temperature, recheck_vector=vec if args.recheck else None,
                        reminder=rec["reminder"])
    else:
        tr = run_probe(endpoint_name, sp, seed=bseed + pid + 100_000 * args.attempt, temperature=args.temperature)
    rec["probe_kind"] = (args.probe if args.probe == "legacy" else
                         (f"sighd3_as_needed/{args.observe}" if args.probe == "sighd3" else f"sighd_{args.probe_mode}/{args.observe}")
                         + ("/recheck" if args.recheck else "") + ("+over" if v13t and args.probe == "sighd3" else ""))
    rec["probe"] = tr
    positive = {k for k, v in vec.items() if v > 0}
    rec["checks_nonllm"] = {**leakage(tr), **productivity(tr), **tangential_share(tr, lex), **low_insight_share(tr),
                            **affect_intensity(tr, items=positive), **{f"all_{k}": v for k, v in affect_intensity(tr).items()}}
    rec["status"] = "probed"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--scale", default="hamd17"); ap.add_argument("--generator", default="kimi-k26-ep8")
    ap.add_argument("--simulators", nargs="+", default=["qwen38-27b"]); ap.add_argument("--seed", type=int, default=20260924)
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--balanced-factors", action="store_true", help="cycle through default + every single-factor manipulation")
    ap.add_argument("--only-manipulations", nargs="*", default=None, help="cycle through default + these manipulations only (e.g. affect_intensity=high)")
    ap.add_argument("--framework", choices=["full", "no_volunteer", "no_constraints", "bare"], default="full",
                    help="framework ablation arms: full | no_volunteer (minus 'answer only what is asked') | no_constraints (layers 1-2) | bare (layer 1)")
    ap.add_argument("--narratives-from", default=None, help="population dir whose narratives (same pid, same seed) are reused - paired ablations")
    ap.add_argument("--severity-strata", action="store_true", help="equal shares of HAMD-17 bands normal / mild / moderate / severe")
    ap.add_argument("--probe", choices=["legacy", "sighd", "sighd3"], default="legacy",
                    help="checker probe: legacy 68 questions, SIGH-D script v2 or script v3")
    ap.add_argument("--observe", choices=["observe", "supplement", "supplement_ra"], default="supplement_ra", help="SIGH-D observation items: no questions, or one supplementary question each")
    ap.add_argument("--judge", default="qwen38-27b", help="SIGH-D condition judge (temperature 0)")
    ap.add_argument("--probe-mode", choices=["as_needed", "full"], default="as_needed", help="SIGH-D administration of the checker probe")
    ap.add_argument("--no-recheck", dest="recheck", action="store_false", help="skip the re-check block for denied / minimised planted items")
    ap.add_argument("--attempt", type=int, default=1, help="regeneration attempt: same vector / factors / demographics (from --seed and pid), new narrative and probe seeds")
    ap.add_argument("--redo-pids", nargs="*", type=int, default=None, help="rebuild only these pids (their earlier lines are kept; the newest line per pid wins)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
  # the earlier build: IG_ITEM_MODEL points at gym/population/item_models_v12.json (calibrated item correlation)
    model_file = Path(os.environ.get("IG_ITEM_MODEL", str(ROOT / "gym/population/item_models.json")))
    model = ItemModel.from_json(json.load(open(model_file))[args.scale])
    print(f"[build] item model {model_file}", flush=True)
    global NARR_SRC, PREV
    NARR_SRC = {}
    PREV = {}
    fp0 = Path(args.out) / "patients.jsonl"
    if args.redo_pids is not None and fp0.exists():
        for l in open(fp0):
            r = json.loads(l)
            if r.get("family") and r.get("factors"):
                PREV[r["pid"]] = r               # the newest line wins
    if args.narratives_from:
        for l in open(Path(args.narratives_from) / "patients.jsonl"):
            r = json.loads(l)
            if r.get("narrative"):
                NARR_SRC[r["pid"]] = r["narrative"]
    lex = item_lexicon_from_anchors(ANCHORS)
    done = set()
    fp = out / "patients.jsonl"
    if fp.exists():
        done = {json.loads(l)["pid"] for l in open(fp)}
    if args.redo_pids is not None:
        todo = list(args.redo_pids)
    else:
        todo = [i for i in range(args.n) if i not in done]
    print(f"[build] {len(todo)} to build ({len(done)} done) -> {fp}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex, open(fp, "a") as fh:
        futs = {ex.submit(build_one, i, args, model, lex, args.simulators): i for i in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                rec = {"pid": futs[fut], "status": f"error: {type(e).__name__}: {e}"[:300]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
            if k % 5 == 0 or k == len(todo):
                print(f"[build] {k}/{len(todo)} ({time.time()-t0:.0f}s) last={rec.get('status')} fam={rec.get('family')} manip={rec.get('manipulated')}", flush=True)


if __name__ == "__main__":
    main()
