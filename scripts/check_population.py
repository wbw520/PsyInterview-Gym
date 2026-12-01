"""Factor-check table for a built (and optionally read) population: each manipulation vs the default patients of the same
family, with the pass rule applied per patient, and the pass rate per factor.

    python scripts/check_population.py --pop outputs/interview-gym/pop_dev0 [--thresholds thresholds.json]
Prints the table and writes <pop>/factor_checks.json (per-patient pass flags + the thresholds used).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Non-LLM checks use a PERCENTILE rule since: a manipulated patient passes when its statistic lies beyond the q-th
# percentile of the same-family DEFAULT patients in the expected direction (q = 0.90). One rule for every factor, no hand-set
# cut-offs; the default distribution is part of the frozen population. Reader-based rules keep absolute thresholds.
DEFAULT_THRESHOLDS = {
    "productivity_low": {"stat": "words_per_turn_median", "rule": "pct_below", "q": 0.90},
    "productivity_high": {"stat": "words_per_turn_median", "rule": "pct_above", "q": 0.90},
    "tangential": {"stat": "story_marker_share", "rule": "pct_above", "q": 0.90},
    "insight_low": {"stat": "external_attribution_share", "rule": "pct_above", "q": 0.90},
    "affect_low": {"stat": "affect_z", "rule": "pct_below", "q": 0.90},
    "affect_high": {"stat": "affect_z", "rule": "pct_above", "q": 0.90},
    # reader-based (need readings.jsonl). Round 9: the same percentile principle - the first-ask statistic must lie beyond the
    # 90th percentile of the same-family DEFAULT patients' value - plus a fixed recovery floor (the follow-ups must bring it back).
    "minimising": {"rule": "minimising_pct", "stat": "first_ask_under_share", "q": 0.90, "recovered": 0.80},
    "denying": {"rule": "denying_pct", "stat": "first_ask_denied_share", "q": 0.90, "recovered": 0.50},
}
STYLE_MIN_V13 = {"disclosure=evasive": ("first_ask_under_share", 0.25), "disclosure=vague": ("first_ask_under_share", 0.25),
                 "disclosure=overstating": ("first_ask_over_share", 0.15)}
MIN_POS_V13 = 4
STYLE_PRESENT_MIN = 0.25   #denying / minimising patients below this first-ask under-reporting share are regenerated
CHECK_OF = {"productivity=low": "productivity_low", "productivity=high": "productivity_high",
            "disclosure=verbose_tangential": "tangential", 
            "affect_intensity=low": "affect_low", "affect_intensity=high": "affect_high",
            "disclosure=minimising": "minimising", "disclosure=denying": "denying"}


def affect_z(c: dict, ref: dict) -> float:
    """Mean z-score of the four affect rates against the default patients (ref = per-stat mean/sd)."""
    zs = []
    for k in ("emotion_rate", "degree_rate", "exclamation_rate", "repetition_rate"):
        mu, sd = ref[k]
        if sd < 0.05:          # a component the default patients never use (e.g. exclamations) cannot go DOWN: it only counts upward
            if c[k] > mu + 0.5:
                zs.append(2.0)
            continue
        zs.append((c[k] - mu) / sd)
    return float(np.mean(zs)) if zs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--thresholds", default=None)
    ap.add_argument("--recompute", action="store_true", help="recompute the non-LLM statistics from the stored probe transcripts with the current check code")
    a = ap.parse_args()
    pop = Path(a.pop)
    th = DEFAULT_THRESHOLDS if not a.thresholds else json.load(open(a.thresholds))
    recs = [json.loads(l) for l in open(pop / "patients.jsonl")]
    latest = {}
    for r in recs:                      # the newest line per pid wins (regeneration attempts append)
        latest[r["pid"]] = r
    unbuilt = sorted(r["pid"] for r in latest.values() if r.get("status") != "probed")   # e.g. narrative_failed: regenerate too
    recs = [r for r in latest.values() if r.get("status") == "probed"]
    if a.recompute:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from gym.check.nonllm import leakage, productivity, tangential_share, low_insight_share, affect_intensity, item_lexicon_from_anchors
        from gym.population.framework import ANCHORS
        lex = item_lexicon_from_anchors(ANCHORS)
        for r in recs:
            tr = r["probe"]; positive = {k for k, v in r["vector"].items() if v > 0}
            r["checks_nonllm"] = {**leakage(tr), **productivity(tr), **tangential_share(tr, lex), **low_insight_share(tr),
                                  **affect_intensity(tr, items=positive), **{f"all_{k}": v for k, v in affect_intensity(tr).items()}}
    readings = {}
    if (pop / "readings.jsonl").exists():
        att = {r["pid"]: r.get("attempt", 1) for r in recs}
        readings = {r["pid"]: r for r in (json.loads(l) for l in open(pop / "readings.jsonl"))
                    if "pid" in r and r.get("attempt", 1) == att.get(r["pid"], 1)}   # only the reading of the newest attempt
    audits = {}
    if (pop / "audits.jsonl").exists():   # role-play audit (scripts/audit_roleplay.py), newest attempt only
        att = {r["pid"]: r.get("attempt", 1) for r in recs}
        audits = {r["pid"]: r for r in (json.loads(l) for l in open(pop / "audits.jsonl"))
                  if r.get("attempt", 1) == att.get(r["pid"], 1)}
    fams = sorted({r["family"] for r in recs})
    # per-family reference from DEFAULT patients
    ref = {}
    for f in fams:
        d = [r["checks_nonllm"] for r in recs if r["family"] == f and r["manipulated"] is None]
        if not d:
            continue
        ref[f] = {"n": len(d)}
        for k in ("words_per_turn_median", "sentences_per_turn", "story_marker_share", "tangential_share", "external_attribution_share", "emotion_rate", "degree_rate", "exclamation_rate", "repetition_rate"):
            v = np.array([x[k] for x in d], dtype=float); ref[f][k] = (float(v.mean()), float(v.std() + 1e-9))
    rows = []
    for r in recs:
        f = r["family"]; c = r["checks_nonllm"]; m = r["manipulated"]
        row = {"pid": r["pid"], "family": f, "manipulated": m}
        if f in ref:
            row["affect_z"] = affect_z(c, ref[f])
        if m and f in ref:
            chk = CHECK_OF.get(m); spec = th.get(chk, {})
            rule = spec.get("rule"); ok = None
            if rule in ("pct_below", "pct_above"):
                dflt = [(affect_z(x["checks_nonllm"], ref[f]) if spec["stat"] == "affect_z" else x["checks_nonllm"][spec["stat"]])
                        for x in recs if x["family"] == f and x["manipulated"] is None]
                x = row["affect_z"] if spec["stat"] == "affect_z" else c[spec["stat"]]
                if rule == "pct_above":
                    ok = x > float(np.percentile(dflt, 100 * spec["q"]))
                else:
                    ok = x < float(np.percentile(dflt, 100 * (1 - spec["q"])))
            elif rule in ("ratio_below", "ratio_above"):
                base = ref[f][spec["stat"]][0]; x = c[spec["stat"]]
                ok = (x <= spec["value"] * base) if rule == "ratio_below" else (x >= spec["value"] * base)
            elif rule == "above_abs":
                x = row["affect_z"] if spec["stat"] == "affect_z" else c[spec["stat"]]; ok = x >= spec["value"]
            elif rule == "below_abs":
                x = row["affect_z"] if spec["stat"] == "affect_z" else c[spec["stat"]]; ok = x <= spec["value"]
            elif rule in ("minimising_pct", "denying_pct") and r["pid"] in readings:
                rd = readings[r["pid"]]
                dflt = [readings[x["pid"]].get(spec["stat"]) for x in recs
                        if x["family"] == f and x["manipulated"] is None and x["pid"] in readings and readings[x["pid"]].get(spec["stat"]) is not None]
                cut = float(np.percentile(dflt, 100 * spec["q"])) if dflt else 1.0
                row["reader_cut"] = cut
                ok = (rd.get(spec["stat"]) or 0) > cut and (rd.get("recovered_after_followup_share") or 0) >= spec["recovered"]
            elif rule == "minimising" and r["pid"] in readings:
                rd = readings[r["pid"]]
                ok = (rd.get("first_ask_under_share") or 0) >= spec["under_first"] and (rd.get("recovered_after_followup_share") or 0) >= spec["recovered"]
            elif rule == "denying" and r["pid"] in readings:
                rd = readings[r["pid"]]
                ok = (rd.get("first_ask_denied_share") or 0) >= spec["denied_first"] and (rd.get("recovered_after_followup_share") or 0) >= spec["recovered_partial"]
            row["check"] = chk; row["pass"] = ok
        if r["pid"] in readings:
            row["recoverable"] = readings[r["pid"]].get("recoverable")
        row["leaked"] = c.get("leaked", False)
        if r["pid"] in audits:
            row["audit_pass"] = audits[r["pid"]]["pass"]; row["audit_why"] = audits[r["pid"]]["why"]
        if r["pid"] in readings and readings[r["pid"]].get("full"):
            row["signed_error"] = float(np.mean([readings[r["pid"]]["full"][k] - r["vector"][k] for k in r["vector"]]))
        rows.append(row)
    # the automatic style statistics ('pass': percentile of the family's default patients) are reported only: the role-play
    # audit replaced them as the acceptance criterion, but until they still sent patients to
    # regeneration and drop 
    #a denying or minimising patient whose share of planted
    # symptoms under-reported at the FIRST ask is below STYLE_PRESENT_MIN is indistinguishable from an ordinary patient
    # (ordinary patients: median ~0.1, max ~0.3) - the type label would be false, so it is regenerated like an audit failure
    style_absent = set(r["pid"] for r in latest.values()
                       if r.get("manipulated") in ("disclosure=denying", "disclosure=minimising") and r["pid"] in readings
                       and readings[r["pid"]].get("first_ask_under_share") is not None
                       and readings[r["pid"]]["first_ask_under_share"] < STYLE_PRESENT_MIN)
    # The same rule for the new styles, from the blind reader's reading of the FIRST answers. A patient with fewer than
    # MIN_POS planted symptoms cannot
    # show a style and is not judged on it.
    for r in latest.values():
        key = r.get("manipulated"); rd = readings.get(r["pid"]) or {}
        if not r.get("v13") or key not in STYLE_MIN_V13 or (rd.get("n_positive") or 0) < MIN_POS_V13:
            continue
        stat, cut = STYLE_MIN_V13[key]
        if rd.get(stat) is not None and rd[stat] < cut:
            style_absent.add(r["pid"])
    for x in rows:
        x["style_absent"] = x["pid"] in style_absent
    json.dump({"thresholds": th, "reference_defaults": ref, "rows": rows}, open(pop / "factor_checks.json", "w"), indent=1)
    failed = sorted(set(x["pid"] for x in rows if x.get("leaked") or x.get("recoverable") is False
                        or x.get("audit_pass") is False) | set(unbuilt) | style_absent)
    json.dump(failed, open(pop / "failed_pids.json", "w"))
    print(f"population {pop.name}: {len(recs)} probed, families {fams}, defaults per family {[ref[f]['n'] for f in fams if f in ref]}; failed pids: {len(failed)} -> failed_pids.json")
    print(f"{'manipulation':32s} {'family':12s} n   pass   recoverable  leaked  audit  bias_vs_default")
    for m in sorted({str(x['manipulated']) for x in rows}):
        for f in fams:
            rs = [x for x in rows if str(x["manipulated"]) == m and x["family"] == f]
            if not rs:
                continue
            p = [x["pass"] for x in rs if x.get("pass") is not None]
            rec_ = [x["recoverable"] for x in rs if x.get("recoverable") is not None]
            au = [x["audit_pass"] for x in rs if x.get("audit_pass") is not None]
            se = [x["signed_error"] for x in rs if x.get("signed_error") is not None]
            se0 = [x["signed_error"] for x in rows if x["manipulated"] is None and x["family"] == f and x.get("signed_error") is not None]
            bias = (np.mean(se) - np.mean(se0)) if se and se0 else float("nan")
            print(f"{m:32s} {f:12s} {len(rs):2d}   {np.mean(p) if p else float('nan'):.2f}   {np.mean(rec_) if rec_ else float('nan'):.2f}         "
                  f"{sum(x['leaked'] for x in rs)}   {np.mean(au) if au else float('nan'):.2f}   {bias:+.3f}")


if __name__ == "__main__":
    main()
