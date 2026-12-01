"""Teacher interviews over a patient population: the guided free interview (gym/interviewer/guided.py) or the SIGH-D
script-v3 administration (gym/interviewer/sighd_v3.py), rated by a separate reader.

    PYTHONPATH=<code> python3 scripts/run_teacher.py --kind guided --pop outputs/interview-gym/pop_train_qwen \
        --patient-endpoints qwen38-27b qwen38-27b-2 --interviewer kimi-k26-ep8 --rater qwen38-27b-i \
        [--kept-only --limit 256] [--tag _s1] [--seed 1] [--workers 24]

--interviewer: the model that writes the questions and answers the yes/no checks (guided), or the as-needed judge (sighd3).
--rater: the reader of the finished transcript (17 item ratings; 'none' to skip). A different model from the
               interviewer, so that the teacher filter is not the interviewer checking itself.
Writes <pop>/<kind>_<interviewer><tag>.jsonl in the format of run_baselines.py (kind 'guided' / 'sighd_v3_as_needed_sup2');
resume skips patients already written (error records included - delete them before a re-run).
--kept-only --limit N: the first N KEPT patients by pid (pid % 8 is the style cell, so the subset is balanced over styles).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.interviewer.scripted import ITEMS, rate  # noqa: E402
from gym.score.metrics import summary  # noqa: E402

KINDS = {"guided": "guided", "sighd3": "sighd_v3_as_needed_sup2"}


GUIDED_KW: dict = {}      # options of the guided teacher (set from the command line)
EXTEND: dict = {}         # pid -> finished record to continue with the insight block (--extend-from)


def one_retry(*args) -> dict:
    """one, repeated when the login node runs out of file handles ('Too many open files in system', a
    system-wide condition of a few minutes that failed every interview started in it)."""
    for k in range(12):
        try:
            return one(*args)
        except Exception as e:  # noqa: BLE001
            if "Too many open files" not in str(e) or k == 11:
                raise
            time.sleep(60)


def one(kind: str, r: dict, patient_ep: str, ivw: str, rater: str | None, seed: int) -> dict:
    info = {}
    if kind == "guided":
        from gym.interviewer.guided import guided_interview
        if EXTEND:           # continue the finished interview of this patient: only the insight block is run, then it is re-rated
            old = EXTEND[r["pid"]]
            tr, more = guided_interview(patient_ep, r["system_prompt"], ivw, seed, reminder=r.get("reminder"),
                                        **{**GUIDED_KW, "insight": True, "resume": old["transcript"]})
            info = {**old.get("info", {}), "insight_asked": more["insight_asked"], "extended_from_turns": more["resumed_turns"],
                    "rejected_insight": more["rejected"], "ratings_before_insight": old.get("ratings")}
        else:
            tr, info = guided_interview(patient_ep, r["system_prompt"], ivw, seed, reminder=r.get("reminder"), **GUIDED_KW)
    else:
        from gym.interviewer.sighd_v3 import administer_v3
        tr = administer_v3(patient_ep, r["system_prompt"], ivw, seed, reminder=r.get("reminder"))
    ratings = rate(rater, tr, r["demographics"]) if rater else None
    return {"pid": r["pid"], "kind": KINDS[kind], "turns": sum(1 for t in tr if t["role"] == "interviewer"), "transcript": tr,
            "ratings": ratings, "format_ok": ratings is not None, "rater": rater, "info": info, "family": r["family"], "manipulated": r["manipulated"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=list(KINDS), required=True); ap.add_argument("--pop", required=True)
    ap.add_argument("--patient-endpoints", nargs="+", required=True)
    ap.add_argument("--interviewer", default="kimi-k26-ep8"); ap.add_argument("--rater", default="qwen38-27b-i")
    ap.add_argument("--tag", default="_s1"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=24); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pids", default=None, help="JSON file with a list of pids: only these patients ")
    ap.add_argument("--stress", default=None, choices=["conceal", "refuse", "fatigue", "refuse_absent", "guarded", "vague", "tiring", "overstate", "tangent", "evasive2", "vague2", "overstate2", "evasive3", "vague3"], help="STRESS TEST: uncooperative behaviour written into the cooperative patients' prompts in memory; test only")
    ap.add_argument("--out-dir", default=None, help="write the output file here instead of the pool directory")
    ap.add_argument("--reply-words", default=None, help="ABLATION: replace the patients' sentence rule by a word cap in memory - an integer, or 'bytype' (taciturn 8 / talkative 30 / others 15)")
    ap.add_argument("--kept-only", action="store_true")
    ap.add_argument("--no-recheck", action="store_true", help="guided: no second ask after a brush-off (the teacher of tag _t1)")
    ap.add_argument("--spill", choices=["mark", "strict"], default="mark", help="guided: close items the patient described "
                    "concretely while answering about another one (strict) or always ask each item (mark)")
    ap.add_argument("--brush", choices=["wide", "narrow"], default="wide", help="guided: what counts as a brush-off (see guided._brushoff)")
    ap.add_argument("--types", nargs="+", default=None, help="only patients whose moved behaviour factor contains one of these words")
    ap.add_argument("--pid-mod", type=int, nargs="+", default=None, metavar="M R", help="only patients with pid %% M in the residues R... (a fixed subset)")
    ap.add_argument("--joint", type=float, nargs="?", const=1.0, default=0.0, help="guided: joint questions - 0 none, 1 strong (every topic), "
                    "in between light (each topic with that probability, two or three of its items); see guided.guided_interview")
    ap.add_argument("--joint-mode", choices=["groups", "free"], default="groups", help="guided: joint questions within the fixed topics, or any two or three open items of the writer's choice ")
    ap.add_argument("--extend-from", default=None, metavar="TAG", help="guided: continue the finished interviews of <kind>_<interviewer><TAG>.jsonl "
                    "with the insight question(s) and rate them again; written under --tag (same patients, same seeds)")
    ap.add_argument("--item-positive", default=None, help="only patients whose planted level of this item is above 0 (pilots)")
    ap.add_argument("--insight", action="store_true", help="guided: ask about insight when the interview does not show it (see guided_interview)")
    ap.add_argument("--judge", default=None, help="guided: endpoint for the yes/no checks (default: the interviewer)")
    ap.add_argument("--max-turns", type=int, default=40); ap.add_argument("--max-per-item", type=int, default=3)
    ap.add_argument("--pin", action="store_true", help="guided teacher: an item described in strong general words without a figure is asked once more for the count")
    a = ap.parse_args()
    GUIDED_KW.update(recheck=not a.no_recheck, spill=a.spill, judge_ep=a.judge, brush=a.brush, joint=a.joint, insight=a.insight, joint_mode=a.joint_mode,
                     max_turns=a.max_turns, max_per_item=a.max_per_item, pin=a.pin)
    pop = Path(a.pop); rater = None if a.rater == "none" else a.rater; latest = {}
    for l in open(pop / "patients.jsonl"):
        r = json.loads(l)
        if r.get("pid") not in latest or r.get("attempt", 1) >= latest[r["pid"]].get("attempt", 1):
            latest[r["pid"]] = r
    by_family = {}
    for e in a.patient_endpoints:
        by_family.setdefault(re.sub(r"-\d+$", "", e), []).append(e)
    bad = set(json.load(open(pop / "failed_pids.json"))) if (a.kept_only and (pop / "failed_pids.json").exists()) else set()
    recs = sorted((r for r in latest.values() if r.get("status") == "probed" and r["family"] in by_family and r["pid"] not in bad), key=lambda r: r["pid"])
    if a.types:
        recs = [r for r in recs if any(w in (str(r.get("manipulated") or "default")) for w in a.types)]   # 'default' = no factor moved
    if a.item_positive:
        recs = [r for r in recs if r["vector"][a.item_positive] > 0]
    if a.pid_mod:
        recs = [r for r in recs if r["pid"] % a.pid_mod[0] in a.pid_mod[1:]]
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
    if a.extend_from:
        for l in open(pop / f"{a.kind}_{a.interviewer}{a.extend_from}.jsonl"):
            x = json.loads(l)
            if "error" not in x and x.get("transcript"):
                EXTEND[x["pid"]] = x
        recs = [r for r in recs if r["pid"] in EXTEND]
    outdir = Path(a.out_dir) if a.out_dir else pop; outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{a.kind}_{a.interviewer}{a.tag}.jsonl"
    done = {json.loads(l)["pid"] for l in open(out)} if out.exists() else set()
    jobs = [r for r in recs if r["pid"] not in done]
    print(f"[teacher] {a.kind}: {len(jobs)} interviews ({len(recs)} patients), interviewer {a.interviewer}, rater {rater}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as fh:
        futs = {}
        for i, r in enumerate(jobs):
            ep = by_family[r["family"]][i % len(by_family[r["family"]])]
            futs[ex.submit(one_retry, a.kind, r, ep, a.interviewer, rater, a.seed * 7919 + r["pid"])] = r["pid"]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                res = f.result()
            except Exception as e:  # noqa: BLE001
                res = {"pid": futs[f], "kind": KINDS[a.kind], "error": f"{type(e).__name__}: {e}"[:300]}
            fh.write(json.dumps(res) + "\n"); fh.flush()
            if n % 25 == 0 or n == len(jobs):
                print(f"[teacher] {n}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    rows = [json.loads(l) for l in open(out)]; ok = [x for x in rows if "error" not in x]
    print(f"\n{pop.name} {a.kind}: {len(ok)} interviews, errors {len(rows)-len(ok)}, turns {np.mean([x['turns'] for x in ok]):.1f}")
    if a.kind == "guided" and ok:
        print("  stop:", dict(collections.Counter(x["info"].get("stop") for x in ok)), "| rejected questions per interview",
              round(float(np.mean([x["info"].get("rejected", 0) for x in ok])), 2), "| fallbacks", sum(x["info"].get("fallback", 0) for x in ok),
              "| joint questions per interview", round(float(np.mean([len(x["info"].get("joint", [])) for x in ok])), 2), "| rejection reasons", dict(collections.Counter(re.sub(r"[:,].*", "", j["why"]) for x in ok for j in x["info"].get("rejections", [])).most_common(5)))
    rs = [x for x in ok if x.get("ratings")]
    if rs:
        T = np.array([[latest[x["pid"]]["vector"][i] for i, _ in ITEMS] for x in rs]); P = np.array([[x["ratings"][i] for i, _ in ITEMS] for x in rs])
        s = summary(T, P, ITEMS, n_boot=300)
        print(f"  rated by {rater}: kappa_w {s['mean_kappa_w']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] exact {s['mean_exact']:.2f} (n={len(rs)})")


if __name__ == "__main__":
    main()
