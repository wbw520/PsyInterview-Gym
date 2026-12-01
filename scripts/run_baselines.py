"""Run the scripted reference interviewers on a population and score them against the planted vectors.

    python scripts/run_baselines.py --pop outputs/interview-gym/pop_dev0_ds --rater qwen38-27b --kinds no_question opening_only random_k fixed_order \
        [--patient-endpoints qwen38-27b gemma4-31b] [--seed 1] [--workers 24] [--limit N]
Patients are interviewed on an endpoint of THEIR OWN family (the family they were built with); --patient-endpoints maps
family -> endpoint name (replicas allowed). Writes <pop>/baselines_<rater>.jsonl and prints the leakage-gap table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gym.interviewer.scripted import interview, ITEMS  # noqa: E402
from gym.score.metrics import summary  # noqa: E402


def family_of(name: str) -> str:
    head, _, tail = name.rpartition("-")
    return head if tail.isdigit() and head else name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--rater", default="qwen38-27b")
    ap.add_argument("--kinds", nargs="+", default=["no_question", "opening_only", "random_k", "fixed_order"])
    ap.add_argument("--patient-endpoints", nargs="*", default=None, help="endpoint names; a patient uses an endpoint of its family (round-robin over replicas)")
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--workers", type=int, default=24); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pids", default=None, help="JSON file with a list of pids: only these patients ")
    ap.add_argument("--stress", default=None, choices=["conceal", "refuse", "fatigue", "refuse_absent", "guarded", "vague", "tiring", "overstate", "tangent", "evasive2", "vague2", "overstate2", "evasive3", "vague3"], help="STRESS TEST: uncooperative behaviour written into the cooperative patients' prompts in memory; test only")
    ap.add_argument("--out-dir", default=None, help="write the output file here instead of the pool directory (stress test: outside the frozen pools)")
    ap.add_argument("--reply-words", default=None, help="ABLATION: replace the patients' sentence rule by a word cap in memory - an integer, or 'bytype' (taciturn 8 / talkative 30 / others 15)")
    ap.add_argument("--tag", default="", help="suffix of the output file (a re-run of the same patients under a changed rule)")
    ap.add_argument("--per-family", type=int, default=None, help="use only the first N patients (by pid) of each family")
    ap.add_argument("--interviewer", default=None, help="LLM endpoint for the prompted reference interviewers (default: the rater)")
    ap.add_argument("--judge", default=None, help="yes/no judge for SIGH-D follow-ups and the knowledge tree (default: the rater)")
    a = ap.parse_args()
    pop = Path(a.pop)
    latest = {}
    for l in open(pop / "patients.jsonl"):
        r = json.loads(l); latest[r["pid"]] = r
    recs = [r for r in latest.values() if r.get("status") == "probed"]
    if a.limit:
        recs = recs[: a.limit]
    if a.pids:
        keep = set(json.load(open(a.pids))["pids"]); recs = [r for r in recs if r["pid"] in keep]
    if a.stress:
        from gym import stress as _stress
        recs = _stress.apply(recs, a.stress); _stress.install()
    if a.reply_words in ("c", "d", "e", "f", "g", "h"):
        from gym import replylen as _rl
        recs = _rl.apply(recs, a.reply_words); a.reply_words = None
    if a.reply_words:
        import re as _re
        SENT = _re.compile(r"^- Keep each reply to at most \d+ sentences unless your background says you talk at length\.$", _re.M)
        for r in recs:
            n = {"productivity=low": 8, "productivity=high": 30}.get(str(r.get("manipulated")), 15) if a.reply_words == "bytype" else int(a.reply_words)
            assert SENT.search(r["system_prompt"]), r["pid"]
            r["system_prompt"] = SENT.sub(f"- Keep each reply to about {n} words at most, like a patient talking in a consultation; one short sentence is often enough.", r["system_prompt"])
    eps = a.patient_endpoints or sorted({r["family"] for r in recs})
    by_family = {}
    for e in eps:
        by_family.setdefault(family_of(e), []).append(e)
    recs = [r for r in recs if r["family"] in by_family]
    if a.per_family:   # balanced subset: the first N patients (by pid) of every family
        recs = [r for f in sorted(by_family) for r in sorted((x for x in recs if x["family"] == f), key=lambda x: int(x["pid"]))[: a.per_family]]
    outdir = Path(a.out_dir) if a.out_dir else pop; outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"baselines_{a.rater}{a.tag}.jsonl"
    done = set()
    if out.exists():
        done = {(json.loads(l)["pid"], json.loads(l)["kind"]) for l in open(out)}
    jobs = [(r, k) for r in recs for k in a.kinds if (r["pid"], k) not in done]
    print(f"[baselines] {len(jobs)} interviews ({len(recs)} patients x {a.kinds}), rater {a.rater}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as fh:
        futs = {}
        for i, (r, k) in enumerate(jobs):
            ep = by_family[r["family"]][i % len(by_family[r["family"]])]
            futs[ex.submit(interview, k, ep, a.rater, r, a.seed * 7919 + r["pid"], judge_ep=a.judge, interviewer_ep=a.interviewer)] = (r["pid"], k)
        for n, f in enumerate(as_completed(futs), 1):
            try:
                res = f.result(); res["family"] = latest[res["pid"]]["family"]; res["manipulated"] = latest[res["pid"]]["manipulated"]
            except Exception as e:  # noqa: BLE001
                pid, k = futs[f]; res = {"pid": pid, "kind": k, "error": f"{type(e).__name__}: {e}"[:200]}
            fh.write(json.dumps(res) + "\n"); fh.flush()
            if n % 50 == 0 or n == len(jobs):
                print(f"[baselines] {n}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    # scoring
    rows = [json.loads(l) for l in open(out)]
    print(f"\n{'kind':14s} {'family':12s}   n   kappa_w [95% CI]        exact  turns  fmt_fail")
    table = {}
    for k in a.kinds:
        for fam in sorted(by_family):
            rs = [x for x in rows if x.get("kind") == k and x.get("family") == fam and x.get("ratings")]
            if not rs:
                continue
            T = np.array([[latest[x["pid"]]["vector"][i] for i, _ in ITEMS] for x in rs]); P = np.array([[x["ratings"][i] for i, _ in ITEMS] for x in rs])
            s = summary(T, P, ITEMS, turns=np.array([x["turns"] for x in rs]), n_boot=300)
            nf = sum(1 for x in rows if x.get("kind") == k and x.get("family") == fam and not x.get("ratings"))
            table[(k, fam)] = s["mean_kappa_w"]
            print(f"{k:14s} {fam:12s} {s['n_patients']:3d}   {s['mean_kappa_w']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]   {s['mean_exact']:.2f}   {s['mean_turns']:.1f}   {nf}")
    for fam in sorted(by_family):
        if ("fixed_order", fam) in table and ("no_question", fam) in table:
            gap = table[("fixed_order", fam)] - table[("no_question", fam)]
            print(f"leakage gap {fam}: fixed_order - no_question = {gap:.3f}  ({'OK >= 0.20' if gap >= 0.20 else 'FAIL < 0.20'})")


if __name__ == "__main__":
    main()
