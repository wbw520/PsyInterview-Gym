"""Re-rate stored interviews with another rater (no interview is repeated).

    PYTHONPATH=<code> python3 scripts/rerate_baselines.py --pop outputs/interview-gym/pop_test_glm --rater qwen35-9b \
        --src baselines_kimi-k26-ep8_magi_q9b_s1.jsonl [--kinds magi_tree] [--workers 32]

Reads <pop>/<src> (records with a transcript), asks --rater for the 17 item ratings with exactly the reader prompt and
settings of the common rater (gym.interviewer.scripted.rate: temperature 0, thinking off, 3 tries), and appends
{pid, kind, ratings, format_ok} to <pop>/rerate_<rater>__<src>. Resume skips (pid, kind) already written.
Purpose: 'same-backbone rating' of the reference interviewers - the matched-compute comparison
for a policy that asks and rates with one model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.interviewer.scripted import ITEMS, rate  # noqa: E402
from gym.score.metrics import summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--rater", required=True, nargs="+", help="rater endpoint(s), replicas used round-robin; the first names the output")
    ap.add_argument("--src", required=True, nargs="+"); ap.add_argument("--kinds", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    pop = Path(a.pop); latest = {}
    for l in open(pop / "patients.jsonl"):
        r = json.loads(l); latest[r["pid"]] = r
    for src in a.src:
        rows = {}
        for l in open(pop / src):
            r = json.loads(l)
            if "error" in r or "transcript" not in r or (a.kinds and r["kind"] not in a.kinds):
                continue
            rows[(r["pid"], r["kind"])] = r
        out = pop / f"rerate_{a.rater[0]}__{src}"
        done = {(json.loads(l)["pid"], json.loads(l)["kind"]) for l in open(out)} if out.exists() else set()
        jobs = [k for k in rows if k not in done]
        print(f"[rerate] {pop.name}/{src}: {len(jobs)} transcripts to rate with {a.rater[0]} ({len(done)} done)", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as fh:
            futs = {ex.submit(rate, a.rater[i % len(a.rater)], rows[k]["transcript"], latest[k[0]]["demographics"]): k for i, k in enumerate(jobs)}
            for n, f in enumerate(as_completed(futs), 1):
                pid, kind = futs[f]
                try:
                    rt = f.result()
                except Exception as e:  # noqa: BLE001
                    print(f"[rerate] error pid {pid} {kind}: {type(e).__name__}: {e}"[:200], flush=True); continue
                fh.write(json.dumps({"pid": pid, "kind": kind, "turns": rows[(pid, kind)]["turns"], "ratings": rt, "format_ok": rt is not None}) + "\n"); fh.flush()
                if n % 200 == 0 or n == len(jobs):
                    print(f"[rerate] {n}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
        res = [json.loads(l) for l in open(out)]
        for kind in sorted({r["kind"] for r in res}):
            rs = [r for r in res if r["kind"] == kind and r["ratings"]]
            if not rs:
                continue
            T = np.array([[latest[r["pid"]]["vector"][i] for i, _ in ITEMS] for r in rs]); P = np.array([[r["ratings"][i] for i, _ in ITEMS] for r in rs])
            s = summary(T, P, ITEMS, n_boot=200)
            print(f"  {kind:22s} n={len(rs):4d} kappa_w {s['mean_kappa_w']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] fmt_fail {sum(1 for r in res if r['kind']==kind and not r['ratings'])}", flush=True)


if __name__ == "__main__":
    main()
