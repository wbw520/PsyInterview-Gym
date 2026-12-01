"""Type-weighted final pool from a balanced build (final pools weight the types default 35%, denying 15%, minimising 15%,
the other five 7% each).

The balanced build (build_final.sh, N patients, N/8 per type) stays as it is. This script
  1. (--redo-empty) rebuilds the kept patients whose checker probe contains an empty patient answer (Qwen pools whose first
     attempt ran before the min_tokens fix), same pid / vector / type, attempts 6-10;
  2. tops up default, denying and minimising to their target with NEW pids of the same cell (pid = 8N + 8j + cell, so the
     balanced cycle pid % 8 gives the cell), the same construction and screening, 5 attempts each, up to 3 rounds;
  3. runs the SIGH-D reference (script v3, Kimi judge and rater) on the patients that do not have it yet;
  4. writes the weighted pool to <out>: per type the first `target` kept patients in pid order (originals, then
     replacements, then top-ups), with their readings, audits and reference interviews, and selection.json.

Targets for N patients: other five = round(0.07 N) each, denying = minimising = round(0.15 N), default = the rest
(N = 1024: 356 / 154 / 154 / 72 x 5; N = 256: 90 / 38 / 38 / 18 x 5).

    python3 scripts/topup_weighted.py --pop outputs/interview-gym/v12/pop_train_qwen --n 1024 --seed 20261101 \
        --simulators qwen38-27b qwen38-27b-2 --out outputs/interview-gym/v12/final/pop_train_qwen [--redo-empty]
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

C = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C))
from gym.population.factors import all_manipulations  # noqa: E402

KIMI = "kimi-k26-ep8"
CELLS = [None] + [m.manipulated for m in all_manipulations()]          # cell index = pid % 8 in the balanced cycle
TOPUP = [None, "disclosure=denying", "disclosure=minimising"]


def targets(n: int) -> dict:
    other = round(0.07 * n); wd = round(0.15 * n)
    t = {c: other for c in CELLS}
    t["disclosure=denying"] = t["disclosure=minimising"] = wd
    t[None] = n - 2 * wd - 5 * other
    return t


def latest(pop: Path) -> dict:
    out = {}
    for l in open(pop / "patients.jsonl"):
        r = json.loads(l); out[r["pid"]] = r
    return out


def kept(pop: Path) -> dict:
    failed = set(json.load(open(pop / "failed_pids.json")))
    return {p: r for p, r in latest(pop).items() if r.get("status") == "probed" and p not in failed}


def sh(cmd: list[str], tail: int = 3):
    print("[topup] $ " + " ".join(cmd[:6]) + " ...", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("\n".join((r.stdout + r.stderr).strip().splitlines()[-tail:]), flush=True)


def build(pop: Path, a, pids: list[int], attempts) -> list[int]:
    """Build / rebuild `pids` with the pool's construction; returns those still failing after the last attempt."""
    S = str(C / "scripts")
    for att in attempts:
        if not pids:
            break
        print(f"[topup] attempt {att}: {len(pids)} patients", flush=True)
        sh(["python3", f"{S}/build_population.py", "--out", str(pop), "--n", str(a.n), "--generator", KIMI, "--simulators", *a.simulators,
            "--seed", str(a.seed), "--workers", "24", "--judge", KIMI, "--probe", "sighd3", "--balanced-factors", "--attempt", str(att),
            "--redo-pids", *map(str, pids)], tail=1)
        sh(["python3", f"{S}/read_population.py", "--pop", str(pop), "--reader", KIMI, "--workers", "48"], tail=1)
        sh(["python3", f"{S}/audit_roleplay.py", "--pop", str(pop), "--auditor", KIMI, "--workers", "32"], tail=1)
        sh(["python3", f"{S}/check_population.py", "--pop", str(pop), "--recompute"], tail=1)
        failed = set(json.load(open(pop / "failed_pids.json")))
        pids = [p for p in pids if p in failed]
    return pids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--simulators", nargs="+", required=True)
    ap.add_argument("--redo-empty", action="store_true"); ap.add_argument("--no-reference", action="store_true")
    a = ap.parse_args()
    pop = Path(a.pop); out = Path(a.out); tg = targets(a.n); log = {"n": a.n, "targets": {str(k): v for k, v in tg.items()}}
    log["balanced_kept"] = {str(k): v for k, v in collections.Counter(r["manipulated"] for r in kept(pop).values()).items()}

    if a.redo_empty:
        emp = sorted(p for p, r in kept(pop).items() if any(t["role"] == "patient" and not t["text"] for t in r["probe"]))
        print(f"[topup] {len(emp)} kept patients with an empty answer in the probe -> rebuilt", flush=True)
        still = build(pop, a, emp, range(6, 11))
        log["redo_empty"] = {"pids": emp, "still_failing": still}
        bl = pop / f"baselines_{KIMI}.jsonl"
        if bl.exists() and emp:                      # their reference interviews belong to the old records
            rows = [l for l in open(bl) if json.loads(l)["pid"] not in set(emp)]
            open(bl, "w").writelines(rows)

    log["topup_rounds"] = []; nxt = collections.Counter()
    for p in latest(pop):                            # a re-run continues after the top-up pids already used
        if p >= 8 * a.n:
            c = CELLS[p % 8]; nxt[c] = max(nxt[c], (p - 8 * a.n) // 8 + 1)
    if (out / "selection.json").exists():            # keep the record of earlier runs
        log["earlier_runs"] = json.load(open(out / "selection.json"))
    for rnd in range(1, 6):
        have = collections.Counter(r["manipulated"] for r in kept(pop).values())
        new = []
        for c in TOPUP:
            need = tg[c] - have[c]
            for _ in range(max(need, 0)):
                new.append(8 * a.n + 8 * nxt[c] + CELLS.index(c)); nxt[c] += 1
        if not new:
            break
        print(f"[topup] round {rnd}: {len(new)} new patients ({ {str(c): tg[c] - have[c] for c in TOPUP} })", flush=True)
        still = build(pop, a, new, range(1, 6))
        log["topup_rounds"].append({"round": rnd, "new_pids": new, "still_failing": still})

    if not a.no_reference:
        sh(["python3", str(C / "scripts/run_baselines.py"), "--pop", str(pop), "--rater", KIMI, "--kinds", "sighd3_as_needed_sup2",
            "--patient-endpoints", *a.simulators, "--workers", "32", "--seed", "1"], tail=3)

    k = kept(pop); sel = []
    for c in CELLS:
        ps = sorted(p for p, r in k.items() if r["manipulated"] == c)
        sel += ps[:tg[c]]
        log.setdefault("selected", {})[str(c)] = len(ps[:tg[c]]); log.setdefault("spare", {})[str(c)] = len(ps) - len(ps[:tg[c]])
    sel_set = set(sel); out.mkdir(parents=True, exist_ok=True)
    with open(out / "patients.jsonl", "w") as fh:
        for p in sorted(sel):
            fh.write(json.dumps(k[p], ensure_ascii=False) + "\n")
    json.dump([], open(out / "failed_pids.json", "w"))
    for name in ("readings.jsonl", "audits.jsonl", f"baselines_{KIMI}.jsonl"):
        if (pop / name).exists():
            rows = {}
            for l in open(pop / name):
                r = json.loads(l)
                if r["pid"] in sel_set and (name.startswith("baselines") or r.get("attempt", 1) == k[r["pid"]].get("attempt", 1)):
                    rows[(r["pid"], r.get("kind"))] = l          # the row of the kept attempt
            open(out / name, "w").writelines(rows.values())
            log.setdefault("rows", {})[name] = len(rows)
    log["source"] = str(pop); log["total"] = len(sel)
    json.dump(log, open(out / "selection.json", "w"), indent=1)
    print(f"[topup] {out}: {len(sel)} patients {log['selected']}; spare {log['spare']}", flush=True)


if __name__ == "__main__":
    main()
