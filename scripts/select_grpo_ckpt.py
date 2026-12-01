"""Checkpoint selection for a GRPO experiment by the rule registered with it (validation subset only).

    python3 scripts/select_grpo_ckpt.py <grpo dir> <run> [<run>...] [--tol 0.01] [--out selected.json]

Per run: among the saved checkpoints (validation steps > 0) whose accuracy term is within --tol of the best of the run, the one
with the fewest turns. Over the runs: the selected checkpoint with the fewest turns, provided its accuracy is within --tol of
every other run's selected checkpoint; otherwise the one with the highest accuracy. Accuracy term = mean of 'acc' over all
validation episodes (a failed episode counts 0), from runs/<run>/val_dumps/<step>.jsonl.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("runs", nargs="+"); ap.add_argument("--tol", type=float, default=0.01); ap.add_argument("--out", default=None)
    ap.add_argument("--metric", choices=["all", "rated"], default="all", help="all: failed episodes count 0; rated: accuracy "
                    "over the episodes that ended with ratings - the full evaluation retries an inadmissible question, so fewer "
                    "failures in training do not show there")
    a = ap.parse_args(); per = {}
    for run in a.runs:
        cand = []
        for f in glob.glob(f"{a.root}/runs/{run}/val_dumps/*.jsonl"):
            step = int(os.path.basename(f)[:-6])
            if step == 0 or not os.path.isdir(f"{a.root}/runs/{run}/ckpt/global_step_{step}"):
                continue
            rows = [json.loads(l) for l in open(f)]
            acc = [r["acc"] for r in rows if a.metric == "all" or not (r.get("stop_failed") or r.get("stop_env"))]
            cand.append({"run": run, "step": step, "acc": float(np.mean(acc)), "turns": float(np.mean([r["turns"] for r in rows])),
                         "joint": float(np.mean([r.get("joint", 0) for r in rows])), "failed": float(np.mean([r["stop_failed"] for r in rows]))})
        if not cand:
            continue
        best = max(c["acc"] for c in cand)
        per[run] = min((c for c in cand if c["acc"] >= best - a.tol), key=lambda c: (c["turns"], -c["acc"]))
        per[run]["best_acc_of_run"] = best; per[run]["steps_seen"] = sorted(c["step"] for c in cand)
    sel = min(per.values(), key=lambda c: c["turns"])
    if any(sel["acc"] < o["acc"] - a.tol for o in per.values()):
        sel = max(per.values(), key=lambda c: c["acc"])
    out = {"selected": sel, "per_run": per, "tol": a.tol}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
