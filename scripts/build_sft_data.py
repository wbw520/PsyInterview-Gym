"""SFT cold-start data: reward-filtered teacher interviews in the policy turn format.

    PYTHONPATH=<code> python3 scripts/build_sft_data.py --out outputs/interview-gym/sft_e005

Teacher = the SIGH-D as-needed administration (Kimi judge for follow-ups, Kimi rater) that was run on every patient when the
pools were built (baselines_<rater>.jsonl, kind sighd_as_needed_sup2). Training episodes come from the four TRAINING pools
(pop_train_{qwen,gemma,deepseek,muse}), validation episodes from the four validation pools; the test pools are never read.
Kept patients only. Filter (rule-computed, no model call): the teacher's ratings agree with the planted vector on at least
MIN_EXACT of 17 items, no item is off by more than 1, the suicide item is not under-rated; every teacher question passes the
turn rules; no empty patient answer; at most max(BUDGETS) questions. The question budget in the episode header is drawn
at random (seeded by pool and pid) from the BUDGETS that are >= the teacher's number of questions, so that long teacher
interviews (mostly denying / minimising / terse patients) stay in the data and the header never tells the patient type by
itself; with --fixed-budget every header states the same cap.
Guided teacher: --teacher-file guided_kimi-k26-ep8_t1.jsonl --teacher-kind guided --fixed-budget 30; the ratings in
that file are the READER's (Qwen3.8-27B), which are the targets. The targets are the TEACHER's ratings (what the transcript supports), not the planted
vector - the planted vector is used only by the filter.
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
from gym.policy.format import BUDGETS, NAMES, episode_from_teacher  # noqa: E402
from gym.score.metrics import reward  # noqa: E402
from gym.policy.format import ITEMS  # noqa: E402

# pools: the earlier build under outputs/interview-gym; the earlier build under outputs/interview-gym/v12 (IG_POOL_ROOT)
ROOT = Path(os.environ.get("IG_POOL_ROOT", IG_ROOT + "/outputs/interview-gym"))
FAMILIES = ["qwen", "gemma", "deepseek", "muse"]
TEACHER = "sighd_as_needed_sup2"
MIN_EXACT = 15
MIN_EXACT_USED = MIN_EXACT
# the current build: the filter is chosen with --filter. f0 = the earlier build rule (>= MIN_EXACT exact, none off by more than 1,
# suicide not under-rated); f3 = none off by more than 1 and suicide not under-rated (the environment's recoverability rule) -
# current patients answer in <= 20 words and the environment's own standard interview passes f0 in only 0.3-0.6 of default
# patients, so f0 would keep mostly the easy patients. The header cap is --fixed-budget.
FILTER = {"f0": 15, "f3": 0}


def kept(pop: Path) -> dict:
    out = {}
    for l in open(pop / "patients.jsonl"):
        r = json.loads(l)
        if r.get("pid") not in out or r.get("attempt", 1) >= out[r["pid"]].get("attempt", 1):
            out[r["pid"]] = r
    bad = set(json.load(open(pop / "failed_pids.json"))) if (pop / "failed_pids.json").exists() else set()
    if (pop / "factor_checks.json").exists():
        try:
            bad |= {row["pid"] for row in json.load(open(pop / "factor_checks.json"))["rows"] if row.get("leaked")}
        except (KeyError, TypeError):
            pass
    return {p: r for p, r in out.items() if r.get("status") == "probed" and p not in bad}


def _load(pop: Path, fname: str, kind: str, pts: dict) -> dict:
    out = {}
    if (pop / fname).exists():
        for l in open(pop / fname):
            r = json.loads(l)
            if r.get("kind") == kind and r.get("ratings") and r["pid"] in pts:
                out[r["pid"]] = r
    return out


def _episode(r: dict, p: dict, fam: str, split: str, pop: Path, targets: str, fixed_budget: int | None, c: collections.Counter) -> dict | None:
    """One teacher interview -> training row, or None (the reason is counted in c)."""
    pid = r["pid"]
    t = np.array([p["vector"][n] for n in NAMES]); y = np.array([r["ratings"][n] for n in NAMES])
    j = NAMES.index("suicide")
    if (t == y).sum() < MIN_EXACT_USED or np.abs(t - y).max() > 1 or y[j] < t[j]:
        c["dropped_agreement"] += 1; return None
    allowed = [b for b in ((fixed_budget,) if fixed_budget else BUDGETS) if b >= r["turns"]]
    if not allowed:
        c["dropped_over_budget"] += 1; return None
    budget = int(np.random.default_rng([20261001, FAMILIES.index(fam), split == "val", pid]).choice(allowed))
    tgt = r["ratings"] if targets == "teacher" else {n: int(p["vector"][n]) for n in NAMES}   # truth: the planted vector
    msgs = episode_from_teacher(r["transcript"], tgt, budget)
    if msgs is None:
        c["dropped_format"] += 1; return None
    return {"messages": msgs, "pid": pid, "family": fam, "pop": pop.name, "turns": r["turns"], "budget": budget,
            "style": p.get("type") or p.get("manipulated") or "default", "exact": int((t == y).sum()), "reward": reward(t, y, ITEMS, r["turns"]),
            "joint_turns": sum(1 for x in r["transcript"] if x["role"] == "interviewer" and len(x.get("items") or []) > 1),
            "insight_turns": sum(1 for x in r["transcript"] if x["role"] == "interviewer" and x.get("item") == "insight")}


def build(split: str, rater: str, targets: str = "teacher", teacher_file: str | None = None, teacher_kind: str = TEACHER,
          fixed_budget: int | None = None, mix: list[tuple[str, float]] | None = None, insight_suffix: str | None = None,
          insight_share: float = 0.0) -> tuple[list[dict], dict]:
    """mix: [(file, share),...] - further teacher files whose interviews contain joint questions (light / strong form). Per
    family and file, as many patients as needed (seeded draw among those whose interview in that file passes the filter and
    really contains a joint question; a patient is used by one file only) take their episode from it, so that `share` of
    the family's episodes come from that file; all other patients take their episode from teacher_file (one item per
    question). Without mix the function is the earlier one.
    insight_suffix / insight_share: every source file X.jsonl may have a twin X<suffix>.jsonl in which the same interviews are
    continued with the insight question (run_teacher.py --extend-from). A seeded draw per patient (probability insight_share)
    takes the twin's episode instead, when it passes the filter; otherwise the episode without the insight question is kept."""
    rows = []; stats = collections.OrderedDict()
    for fam in FAMILIES:
        pop = ROOT / f"pop_{split}_{fam}"; pts = kept(pop)
        teacher = _load(pop, teacher_file or f"baselines_{rater}.jsonl", teacher_kind, pts)
        if not teacher:
            stats[pop.name] = {"kept": len(pts), "teacher": 0}; continue
        c = collections.Counter(kept=len(pts), teacher=len(teacher)); base = {}
        for pid in sorted(teacher):
            e = _episode(teacher[pid], pts[pid], fam, split, pop, targets, fixed_budget, c)
            if e is not None:
                base[pid] = e
        chosen = {}; n_base = len(base)
        for m, (jf, share) in enumerate(mix or []):
            cj = collections.Counter(); cand = {}
            for pid, r in sorted(_load(pop, jf, teacher_kind, pts).items()):
                if pid in chosen:
                    continue
                e = _episode(r, pts[pid], fam, split, pop, targets, fixed_budget, cj)
                if e is not None and e["joint_turns"] > 0:
                    cand[pid] = dict(e, form=jf)
            order = [int(x) for x in np.random.default_rng([20261002, FAMILIES.index(fam), split == "val", m]).permutation(sorted(cand))]
            k = min(len(order), int(round(share * n_base)))      # the total stays about n_base: a chosen patient replaces its own episode
            chosen.update({pid: cand[pid] for pid in order[:k]})
            c.update({f"candidates[{jf}]": len(cand), f"used[{jf}]": k})
        final = {**base, **chosen}
        if insight_suffix and insight_share > 0:
            twins = {}; ci = collections.Counter()
            for pid in sorted(final):
                if np.random.default_rng([20261003, FAMILIES.index(fam), split == "val", pid]).random() >= insight_share:
                    continue
                src = final[pid].get("form") or (teacher_file or f"baselines_{rater}.jsonl")
                tw = src[: -len(".jsonl")] + insight_suffix + ".jsonl"
                if tw not in twins:
                    twins[tw] = _load(pop, tw, teacher_kind, pts)
                r = twins[tw].get(pid)
                e = _episode(r, pts[pid], fam, split, pop, targets, fixed_budget, ci) if r is not None else None
                if e is not None and e["insight_turns"] > 0:
                    final[pid] = dict(e, **({"form": final[pid]["form"]} if "form" in final[pid] else {}))
                    c["insight_used"] += 1
                else:
                    c["insight_wanted_but_kept_plain"] += 1
        c["episodes"] = len(final)
        rows += [final[pid] for pid in sorted(final)]
        stats[pop.name] = dict(c)
    return rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "sft_e005"))
    ap.add_argument("--rater", default="kimi-k26-ep8")
    ap.add_argument("--targets", choices=["teacher", "truth"], default="teacher",
                    help="belief notes and final ratings: the teacher's ratings, or the planted vector (the filter is the same)")
    ap.add_argument("--teacher-file", default=None, help="teacher interviews file inside each pool (default baselines_<rater>.jsonl); "
                    "script v3: sighd3_kimi-k26-ep8_s1.jsonl with --teacher-kind sighd_v3_as_needed_sup2")
    ap.add_argument("--teacher-kind", default=TEACHER)
    ap.add_argument("--mix", nargs="+", default=None, metavar="FILE:SHARE", help="further teacher files with joint questions and the "
                    "share of episodes each contributes, e.g. guided_kimi-k26-ep8_t4l.jsonl:0.25 guided_kimi-k26-ep8_t4s.jsonl:0.25")
    ap.add_argument("--insight-suffix", default=None, help="tag suffix of the twin files with the insight question, e.g. 'i' (see build)")
    ap.add_argument("--filter", choices=list(FILTER), default="f0", help="f0: >= 15 exact matches; f3: all items within one level")
    ap.add_argument("--insight-share", type=float, default=0.0, help="share of episodes taken from the twin with the insight question")
    ap.add_argument("--fixed-budget", type=int, default=None, help="one question cap in every episode header ( onwards: 30; "
                    "the policy stops by itself) instead of a cap drawn from BUDGETS; longer teacher interviews are dropped")
    a = ap.parse_args()
    global MIN_EXACT_USED
    MIN_EXACT_USED = FILTER[a.filter]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    report = {"teacher": a.teacher_kind, "teacher_file": a.teacher_file, "min_exact": MIN_EXACT, "budgets": [a.fixed_budget] if a.fixed_budget else list(BUDGETS), "targets": a.targets}
    for split in ("train", "val"):
        rows, stats = build(split, a.rater, a.targets, a.teacher_file, a.teacher_kind, a.fixed_budget, [(x.rsplit(":", 1)[0], float(x.rsplit(":", 1)[1])) for x in (a.mix or [])],
                            a.insight_suffix, a.insight_share)
        df = pd.DataFrame(rows)
        df.to_parquet(out / f"{split}.parquet")
        with open(out / f"{split}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        chars = [sum(len(m["content"]) for m in r["messages"]) for r in rows]
        report[split] = {"episodes": len(rows), "per_pool": stats, "mean_turns": float(np.mean([r["turns"] for r in rows])),
                         "mean_chars": float(np.mean(chars)), "max_chars": int(np.max(chars)),
                         "styles": dict(collections.Counter(r["style"] for r in rows)),
                         "episodes_with_joint_question": int(sum(r["joint_turns"] > 0 for r in rows)),
                         "joint_share": float(np.mean([r["joint_turns"] > 0 for r in rows])),
                         "forms": dict(collections.Counter(r.get("form", "single") for r in rows)),
                         "insight_question_share": float(np.mean([r["insight_turns"] > 0 for r in rows])),
                         "insight_turns_per_episode_with_it": float(np.mean([r["insight_turns"] for r in rows if r["insight_turns"] > 0] or [0])),
                         "turns_by_form": {k: float(np.mean([r["turns"] for r in rows if r.get("form", "single") == k])) for k in {r.get("form", "single") for r in rows}},
                         "budgets": {str(k): v for k, v in sorted(collections.Counter(r["budget"] for r in rows).items())}}
        print(split, len(rows), json.dumps(stats))
    json.dump(report, open(out / "report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
