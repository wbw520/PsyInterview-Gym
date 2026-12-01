"""Run a trained interviewer policy over a patient population.

    PYTHONPATH=<code> python3 scripts/run_policy.py --pop outputs/interview-gym/pop_val_qwen --policy policy-sft-e005 \
        --patient-endpoints qwen38-27b qwen38-27b-2 --rater kimi-k26-ep8 --tag _sft_e005_s1 [--budget 30] [--seed 1]

Writes <pop>/policy_<policy><tag>.jsonl (one record per patient; resume skips patients already written, error records
included - delete them before a re-run) and prints, over ALL probed patients and over the KEPT ones:
  self = the policy's own final ratings vs the planted vector (the primary outcome; no model judges it)
  rater = the common rater's reading of the same transcript 
plus the share of well-formed episodes, stop kinds, rejected turns, and questions per interview.
`--rater none` skips the rater pass. The frozen environment files are not touched: the policy interviewer lives in
gym/interviewer/policy.py and the rater call is scripted.rate.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.interviewer.policy import policy_interview  # noqa: E402
from gym.interviewer.scripted import ITEMS, rate  # noqa: E402
from gym.score.metrics import summary  # noqa: E402


def family_of(name: str) -> str:
    import re
    return re.sub(r"-\d+$", "", name)


def kept_pids(pop: Path, latest: dict) -> set:
    bad = set(json.load(open(pop / "failed_pids.json"))) if (pop / "failed_pids.json").exists() else set()
    if (pop / "factor_checks.json").exists():
        try:
            bad |= {row["pid"] for row in json.load(open(pop / "factor_checks.json"))["rows"] if row.get("leaked")}
        except (KeyError, TypeError):
            pass
    return {p for p, r in latest.items() if r.get("status") == "probed" and p not in bad}


def one(record: dict, patient_ep: str, policy_ep: str, rater_ep: str | None, seed: int, budget: int) -> dict:
    tr, ratings, info = policy_interview(patient_ep, record["system_prompt"], policy_ep, seed, reminder=record.get("reminder"),
                                         max_q=budget)
    rr = rate(rater_ep, tr, record["demographics"]) if rater_ep else None
    return {"pid": record["pid"], "kind": "policy", "turns": sum(1 for t in tr if t["role"] == "interviewer"), "transcript": tr,
            "ratings": ratings, "format_ok": info["stop"] != "failed", "rater_ratings": rr, "policy": info,
            "family": record["family"], "manipulated": record["manipulated"]}


def one_retry(*args) -> dict:
    """one, repeated when the login node runs out of file handles (see scripts/run_teacher.py)."""
    for k in range(12):
        try:
            return one(*args)
        except Exception as e:  # noqa: BLE001
            if "Too many open files" not in str(e) or k == 11:
                raise
            time.sleep(60)


def report(rows: list[dict], latest: dict, keep: set | None, label: str, n_boot: int) -> dict:
    rs = [x for x in rows if "error" not in x and (keep is None or x["pid"] in keep)]
    if not rs:
        return {}
    T = np.array([[latest[x["pid"]]["vector"][i] for i, _ in ITEMS] for x in rs])
    P = np.array([[x["ratings"][i] for i, _ in ITEMS] for x in rs])
    s = summary(T, P, ITEMS, turns=np.array([x["turns"] for x in rs]), n_boot=n_boot)
    out = {"n": len(rs), "self_kappa": s["mean_kappa_w"], "self_ci": s["ci95"], "self_exact": s["mean_exact"], "turns": s["mean_turns"],
           "well_formed": float(np.mean([x["format_ok"] for x in rs])),
           "stop": dict(collections.Counter(x["policy"]["stop"] for x in rs)),
           "bad_turns_per_episode": float(np.mean([x["policy"]["bad_turns"] for x in rs])),
           "suicide_missed": s.get("suicide_missed_rate")}
    rr = [x for x in rs if x.get("rater_ratings")]
    if rr:
        Tr = np.array([[latest[x["pid"]]["vector"][i] for i, _ in ITEMS] for x in rr])
        Pr = np.array([[x["rater_ratings"][i] for i, _ in ITEMS] for x in rr])
        sr = summary(Tr, Pr, ITEMS, n_boot=n_boot)
        out.update(rater_n=len(rr), rater_kappa=sr["mean_kappa_w"], rater_ci=sr["ci95"])
    print(f"{label:6s} n={out['n']:4d}  self kappa_w {out['self_kappa']:.3f} [{out['self_ci'][0]:.3f}, {out['self_ci'][1]:.3f}]  exact {out['self_exact']:.2f}"
          f"  turns {out['turns']:.1f}  well-formed {out['well_formed']:.3f}  stop {out['stop']}  bad turns/ep {out['bad_turns_per_episode']:.2f}"
          + (f"  | rater kappa_w {out['rater_kappa']:.3f} [{out['rater_ci'][0]:.3f}, {out['rater_ci'][1]:.3f}] (n={out['rater_n']})" if rr else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--policy", required=True, nargs="+", help="policy endpoint(s): replicas of ONE checkpoint, used round-robin; the first names the output")
    ap.add_argument("--patient-endpoints", nargs="+", required=True)
    ap.add_argument("--rater", default="kimi-k26-ep8"); ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--budget", type=int, default=30); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stress", default=None, choices=["conceal", "refuse", "fatigue", "refuse_absent", "guarded", "vague", "tiring", "overstate", "tangent", "evasive2", "vague2", "overstate2", "evasive3", "vague3"], help="STRESS TEST: uncooperative behaviour written into the cooperative patients' prompts in memory; test only")
    ap.add_argument("--out-dir", default=None, help="write the output file here instead of the pool directory (stress test: outside the frozen pools)")
    ap.add_argument("--reply-words", default=None, help="PILOT: replace the patients' 'at most 2 sentences' rule by a word cap in memory - an integer, or 'bytype' (taciturn 8 / talkative 30 / others 15)")
    ap.add_argument("--pids", default=None, help="JSON file with a list of pids: only these patients ")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--force-family", default=None, help="route every patient to the given endpoints' family ")
    a = ap.parse_args()
    pop = Path(a.pop); rater = None if a.rater == "none" else a.rater
    latest = {}
    for l in open(pop / "patients.jsonl"):
        r = json.loads(l); latest[r["pid"]] = r
    by_family = {}
    for e in a.patient_endpoints:
        by_family.setdefault(family_of(e), []).append(e)
    if a.force_family:
        by_family = {a.force_family: list(a.patient_endpoints)}
        for r in latest.values():
            r["family"] = a.force_family
    recs = sorted((r for r in latest.values() if r.get("status") == "probed" and r["family"] in by_family), key=lambda r: r["pid"])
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
        SENT = _re.compile(r"^- Keep each reply to at most \d+ sentences unless your background says you talk at length\.$", _re.M)   # talkative patients: 6 sentences
        for r in recs:
            n = {"productivity=low": 8, "productivity=high": 30}.get(str(r.get("manipulated")), 15) if a.reply_words == "bytype" else int(a.reply_words)
            assert SENT.search(r["system_prompt"]), r["pid"]
            r["system_prompt"] = SENT.sub(f"- Keep each reply to about {n} words at most, like a patient talking in a consultation; one short sentence is often enough.", r["system_prompt"])
    policies = a.policy; a.policy = policies[0]
    outdir = Path(a.out_dir) if a.out_dir else pop; outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"policy_{a.policy}{a.tag}.jsonl"
    done = {json.loads(l)["pid"] for l in open(out)} if out.exists() else set()
    jobs = [r for r in recs if r["pid"] not in done]
    print(f"[policy] {len(jobs)} interviews ({len(recs)} patients), policy {a.policy}, rater {rater}, budget {a.budget}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as fh:
        futs = {}
        for i, r in enumerate(jobs):
            ep = by_family[r["family"]][i % len(by_family[r["family"]])]
            futs[ex.submit(one_retry, r, ep, policies[i % len(policies)], rater, a.seed * 7919 + r["pid"], a.budget)] = r["pid"]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                res = f.result()
            except Exception as e:  # noqa: BLE001
                res = {"pid": futs[f], "kind": "policy", "error": f"{type(e).__name__}: {e}"[:300]}
            fh.write(json.dumps(res) + "\n"); fh.flush()
            if n % 50 == 0 or n == len(jobs):
                print(f"[policy] {n}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    rows = [json.loads(l) for l in open(out)]
    print(f"\n{pop.name}  policy {a.policy}{a.tag}  errors {sum('error' in x for x in rows)}")
    res = {"all": report(rows, latest, None, "all", a.n_boot), "kept": report(rows, latest, kept_pids(pop, latest), "kept", a.n_boot)}
    json.dump(res, open(outdir / f"policy_{a.policy}{a.tag}.summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
