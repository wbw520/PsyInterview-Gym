"""RL dataset for multi-turn GRPO of the interviewer policy.

    PYTHONPATH=<code> python3 scripts/build_grpo_data.py --out outputs/interview-gym/grpo_e006

One row = one simulated patient with a question budget; the episode itself is played by gym/policy/agent_loop.py.
train.parquet: every KEPT patient of the four TRAINING pools, budget drawn uniformly from BUDGET_LO..BUDGET_HI (seeded by
family and pid, so it is the same in every epoch and identical for the rollouts of one group).
val.parquet: the first VAL_PER_FAMILY kept patients (by pid) of each validation pool, once per budget in VAL_BUDGETS.
The test pools are never read. Row fields follow verl's RLHFDataset: prompt (system + interview start), data_source,
agent_name, reward_model (unused: the agent loop returns the rule reward), extra_info (index, pid, pop, family, style,
budget, the planted vector as JSON, the patient's system prompt and reminder).
"""
from __future__ import annotations
IG_ROOT = __import__("os").environ.get("IG_ROOT", ".")

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.policy.format import NAMES, SYSTEM_PROMPT, header  # noqa: E402

# pools: the earlier build under outputs/interview-gym; the earlier build under outputs/interview-gym/v12 (IG_POOL_ROOT)
ROOT = Path(os.environ.get("IG_POOL_ROOT", IG_ROOT + "/outputs/interview-gym"))
FAMILIES = ["qwen", "gemma", "deepseek", "muse"]
BUDGET_LO, BUDGET_HI = 15, 30
VAL_PER_FAMILY = 64
VAL_BUDGETS = (20, 30)


def kept(pop: Path) -> dict:
    out = {}
    for l in open(pop / "patients.jsonl"):
        r = json.loads(l)
        if r.get("pid") not in out or r.get("attempt", 1) >= out[r["pid"]].get("attempt", 1):
            out[r["pid"]] = r
    bad = set(json.load(open(pop / "failed_pids.json"))) if (pop / "failed_pids.json").exists() else set()
    return {p: r for p, r in out.items() if r.get("status") == "probed" and p not in bad}


def row(i: int, pop: Path, fam: str, p: dict, budget: int, source: str) -> dict:
    return {"data_source": source, "agent_name": "interview_agent",
            "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": header(budget)}],
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {"index": i, "pid": int(p["pid"]), "pop": pop.name, "family": p["family"], "style": p.get("manipulated") or "default",
                           "budget": int(budget), "vector": json.dumps({n: int(p["vector"][n]) for n in NAMES}),
                           "patient_system": p["system_prompt"], "reminder": p.get("reminder") or ""}}


def main():
    global BUDGET_LO, BUDGET_HI, VAL_BUDGETS
    lo, hi, vb = BUDGET_LO, BUDGET_HI, VAL_BUDGETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "grpo_e006"))
    ap.add_argument("--budget", type=int, nargs=2, default=[lo, hi], help="training budget range (inclusive)")
    ap.add_argument("--val-budgets", type=int, nargs="+", default=list(vb))
    ap.add_argument("--val-per-family", type=int, default=VAL_PER_FAMILY)
    ap.add_argument("--val-pick", choices=["first", "random"], default="first", help="validation patients per family: the first by pid, or a seeded draw (the first pids of a type-weighted pool are type-balanced, a draw has the pool's mix)")
    a = ap.parse_args()
    BUDGET_LO, BUDGET_HI = a.budget; VAL_BUDGETS = tuple(a.val_budgets)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    train = []; val = []
    for f, fam in enumerate(FAMILIES):
        pop = ROOT / f"pop_train_{fam}"; pts = kept(pop)
        for pid in sorted(pts):
            b = int(np.random.default_rng([20261002, f, pid]).integers(BUDGET_LO, BUDGET_HI + 1))
            train.append(row(len(train), pop, fam, pts[pid], b, f"gym/{fam}"))
        pop = ROOT / f"pop_val_{fam}"; pts = kept(pop)
        vp = sorted(pts)
        if a.val_pick == "random":     # the same draw as scripts/analysis/policy_by_type.py --pick random
            vp = sorted(np.array(vp)[np.random.default_rng(20261004).permutation(len(vp))[: a.val_per_family]].tolist())
        for pid in vp[: a.val_per_family]:
            for b in VAL_BUDGETS:
                val.append(row(len(val), pop, fam, pts[pid], b, f"gym/{fam}/b{b}"))
    order = np.random.default_rng(20261002).permutation(len(train))           # families mixed within every batch
    train = [dict(train[j], extra_info=dict(train[j]["extra_info"], index=i)) for i, j in enumerate(order)]
    pd.DataFrame(train).to_parquet(out / "train.parquet"); pd.DataFrame(val).to_parquet(out / "val.parquet")
    rep = {"train": len(train), "val": len(val), "budget": [BUDGET_LO, BUDGET_HI], "val_budgets": list(VAL_BUDGETS),
           "train_by_family": dict(collections.Counter(r["extra_info"]["family"] for r in train)),
           "train_budget_hist": {str(k): v for k, v in sorted(collections.Counter(r["extra_info"]["budget"] for r in train).items())},
           "families": sorted({r["extra_info"]["family"] for r in train})}
    json.dump(rep, open(out / "report.json", "w"), indent=1); print(json.dumps(rep))


if __name__ == "__main__":
    main()
