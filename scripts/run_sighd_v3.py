"""SIGH-D as-needed interviews with script version 3 (gym/interviewer/sighd_v3.py) over a patient population.

    PYTHONPATH=<code> python3 scripts/run_sighd_v3.py --pop outputs/interview-gym/pop_train_qwen \
        --patient-endpoints qwen38-27b qwen38-27b-2 --judge kimi-k26-ep8 --rater kimi-k26-ep8 [--tag _s1] [--seed 1]

Writes <pop>/sighd3_<judge><tag>.jsonl, one record per probed patient in the format of run_baselines.py
(kind 'sighd_v3_as_needed_sup2'): the transcript and the rater's 17 item ratings. Resume skips patients already written
(error records included - delete them before a re-run). Used for (a) the SFT teacher data on the training pools and
(b) the SIGH-D reference on the validation and test pools under the same script as the policy.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.interviewer.scripted import ITEMS, rate  # noqa: E402
from gym.interviewer.sighd_v3 import administer_v3  # noqa: E402
from gym.score.metrics import summary  # noqa: E402

KIND = "sighd_v3_as_needed_sup2"


def one(r: dict, patient_ep: str, judge: str, rater: str, seed: int) -> dict:
    tr = administer_v3(patient_ep, r["system_prompt"], judge, seed, reminder=r.get("reminder"))
    ratings = rate(rater, tr, r["demographics"])
    return {"pid": r["pid"], "kind": KIND, "turns": sum(1 for t in tr if t["role"] == "interviewer"), "transcript": tr,
            "ratings": ratings, "format_ok": ratings is not None, "family": r["family"], "manipulated": r["manipulated"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--patient-endpoints", nargs="+", required=True)
    ap.add_argument("--judge", default="kimi-k26-ep8"); ap.add_argument("--rater", default="kimi-k26-ep8")
    ap.add_argument("--tag", default="_s1"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=24); ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    pop = Path(a.pop); latest = {}
    for l in open(pop / "patients.jsonl"):
        r = json.loads(l); latest[r["pid"]] = r
    by_family = {}
    for e in a.patient_endpoints:
        by_family.setdefault(re.sub(r"-\d+$", "", e), []).append(e)
    recs = sorted((r for r in latest.values() if r.get("status") == "probed" and r["family"] in by_family), key=lambda r: r["pid"])
    if a.limit:
        recs = recs[: a.limit]
    out = pop / f"sighd3_{a.judge}{a.tag}.jsonl"
    done = {json.loads(l)["pid"] for l in open(out)} if out.exists() else set()
    jobs = [r for r in recs if r["pid"] not in done]
    print(f"[sighd3] {len(jobs)} interviews ({len(recs)} patients), judge {a.judge}, rater {a.rater}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as fh:
        futs = {}
        for i, r in enumerate(jobs):
            ep = by_family[r["family"]][i % len(by_family[r["family"]])]
            futs[ex.submit(one, r, ep, a.judge, a.rater, a.seed * 7919 + r["pid"])] = r["pid"]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                res = f.result()
            except Exception as e:  # noqa: BLE001
                res = {"pid": futs[f], "kind": KIND, "error": f"{type(e).__name__}: {e}"[:300]}
            fh.write(json.dumps(res) + "\n"); fh.flush()
            if n % 50 == 0 or n == len(jobs):
                print(f"[sighd3] {n}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    rows = [json.loads(l) for l in open(out)]
    rs = [x for x in rows if x.get("ratings")]
    if rs:
        T = np.array([[latest[x["pid"]]["vector"][i] for i, _ in ITEMS] for x in rs]); P = np.array([[x["ratings"][i] for i, _ in ITEMS] for x in rs])
        s = summary(T, P, ITEMS, turns=np.array([x["turns"] for x in rs]), n_boot=300)
        prompts = np.mean([sum(1 for t in x["transcript"] if t["role"] == "interviewer" and t.get("prompt")) for x in rs])
        print(f"\n{pop.name} {KIND}: n={len(rs)} kappa_w {s['mean_kappa_w']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] exact {s['mean_exact']:.2f} "
              f"turns {s['mean_turns']:.1f} (prompts asked on their own {prompts:.1f}) errors {sum('error' in x for x in rows)}")


if __name__ == "__main__":
    main()
