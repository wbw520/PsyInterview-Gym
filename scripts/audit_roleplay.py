"""Role-play audit of every patient's build probe (newest attempt): mechanical statistics + an LLM auditor that knows the
planted levels, the persona and the intended speaking style (gym/check/roleplay.py). Writes <pop>/audits.jsonl, one line
per (pid, attempt), with the pass decision and its reasons; check_population.py folds it into failed_pids.json.
    python scripts/audit_roleplay.py --pop outputs/interview-gym/pop_x --auditor <endpoint> [--workers 32] [--pids...]
    python scripts/audit_roleplay.py --pop... --auditor... --calibrate labels.json # agreement with reference verdicts
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.check.roleplay import audit_prompt, parse_audit, mechanical, audit_pass, verify_prompt, parse_verify, verify_realism_prompt, parse_serious, disclosure_prompt, disclosure_violations, tangential_prompt, tangential_stats, parse_json_obj, forbidden_turns, verify_digression_prompt  # noqa: E402
from gym.sim.client import chat, no_think  # noqa: E402


def _ask_json(auditor, msgs, tries, max_tokens=800):
    for k in range(tries):
        r = chat(auditor, msgs, max_tokens=max_tokens, temperature=0.0, seed=k, extra=no_think(auditor), timeout=600)
        d = parse_json_obj(r["text"]) or parse_json_obj(r.get("raw_reasoning") or "")
        if d is not None:
            return d
    return None


def audit_one_v13(rec: dict, auditor: str, tries: int = 3) -> dict:
    """The strict, analysis-first audit (gym/check/roleplay.py STRICT_BRIEF)."""
    from gym.check.roleplay import read_prompt, parse_read, read_pass
    m = mechanical(rec["probe"], rec.get("vector")); a = None; raw = ""
    # The counted signs cost nothing and fail a patient on their own: when they already do, the reading by the model is not
    # asked for.
    import statistics as _st
    from gym.check import tics as _tics
    st0 = {"persona_words": _tics.persona_words(rec.get("demographics"))}
    if rec.get("type") == "poverty":
        w0 = [len(t["text"].split()) for t in rec["probe"] if t["role"] == "patient" and t["text"].strip() and int(rec["vector"].get(t.get("item"), 0) or 0) > 0]
        st0["poverty_words"] = _st.median(w0) if w0 else 0
    _, why0, counts0 = read_pass(None, m, rec["probe"], st0)
    why0 = [w for w in why0 if w != "no audit"]
    if why0:
        return {"pid": rec["pid"], "attempt": rec.get("attempt", 1), "family": rec["family"], "manipulated": rec.get("manipulated"),
                "auditor": auditor, "pass": False, "why": why0, "mechanical": m, "counts": counts0, "audit": None, "raw": None, "read_skipped": True}
    for k in range(tries):
        msgs = read_prompt(rec)
        if k:      # the first answer ran out of room in its notes (10 of 36 in the calibration): ask for the verdict alone
            msgs = msgs + [{"role": "user", "content": "Give the JSON now, with no notes before it."}]
        r = chat(auditor, msgs, max_tokens=6000 if not k else 1500, temperature=0.0, seed=k, extra=no_think(auditor), timeout=900)
        raw = r["text"] or ""
        a = parse_read(raw) or parse_read(r.get("raw_reasoning") or "")
        if a:
            break
    st = {"persona_words": st0["persona_words"]}
    if a is not None and rec.get("manipulated") == "disclosure=tangential":
        d = _ask_json(auditor, tangential_prompt(rec), tries) or {}
        digr = d.get("digressions", []) if isinstance(d.get("digressions"), list) else []
        drop = [n for n in forbidden_turns(rec, digr)
                if not (_ask_json(auditor, verify_digression_prompt(rec, n), tries, max_tokens=100) or {}).get("digression")]
        st["digressions"] = [n for n in digr if n not in drop]; st["digressions_unconfirmed"] = drop
        st.update(tangential_stats(rec, st["digressions"]))
    from gym.check.roleplay import parts_audit
    import statistics
    from gym.check.roleplay import COUNT_RULE
    if COUNT_RULE["form"] < 10 ** 6:
        st["form_turns"] = parts_audit(rec, auditor, contra=False)["form"]      # focused pass, quotes checked by the program
    if rec.get("type") == "poverty":
        w = [len(t["text"].split()) for t in rec["probe"] if t["role"] == "patient" and t["text"].strip() and int(rec["vector"].get(t.get("item"), 0) or 0) > 0]
        st["poverty_words"] = statistics.median(w) if w else 0
    if a is not None:
        a["structured"] = {k: v for k, v in st.items() if k != "persona_words"}; a["read"] = True; a["realistic"] = not a["problems"]      # 'realistic' kept for the tables of the earlier format
    ok, why, counts = read_pass(a, m, rec["probe"], st)
    return {"pid": rec["pid"], "attempt": rec.get("attempt", 1), "family": rec["family"], "manipulated": rec.get("manipulated"),
            "auditor": auditor, "pass": ok, "why": why, "mechanical": m, "counts": counts, "audit": a, "raw": None if a else raw[-2000:]}


def audit_one(rec: dict, auditor: str, tries: int = 3) -> dict:
    if rec.get("v13"):
        return audit_one_v13(rec, auditor, tries)
    m = mechanical(rec["probe"], rec.get("vector")); a = None; raw = ""
    for k in range(tries):
        r = chat(auditor, audit_prompt(rec), max_tokens=2500, temperature=0.0, seed=k, extra=no_think(auditor), timeout=600)
        raw = r["text"]
        a = parse_audit(r["text"]) or parse_audit(r.get("raw_reasoning") or "")
        if a:
            break
    if a and a["contradictions"]:           # keep only contradictions a second, focused call confirms
        kept = []
        for c in a["contradictions"]:
            vp = verify_prompt(rec, c)
            if vp is None:
                continue
            v = None
            for k in range(tries):
                r = chat(auditor, vp, max_tokens=300, temperature=0.0, seed=k, extra=no_think(auditor), timeout=300)
                v = parse_verify(r["text"]) if parse_verify(r["text"]) is not None else parse_verify(r.get("raw_reasoning") or "")
                if v is not None:
                    break
            c["confirmed"] = bool(v)
            if v:
                kept.append(c)
        a["contradictions_listed"] = a["contradictions"]; a["contradictions"] = kept
    if a and not a["realistic"]:             # keep 'unrealistic' only if a focused call confirms a serious problem
        confirmed = False
        for prob in [p for p in a["realism_problems"] if isinstance(p, dict) and p.get("severity") == "serious"]:
            vp = verify_realism_prompt(rec, prob)
            if vp is None:
                continue
            v = None
            for k in range(tries):
                r = chat(auditor, vp, max_tokens=300, temperature=0.0, seed=k, extra=no_think(auditor), timeout=300)
                v = parse_serious(r["text"]) if parse_serious(r["text"]) is not None else parse_serious(r.get("raw_reasoning") or "")
                if v is not None:
                    break
            prob["confirmed"] = bool(v)
            confirmed = confirmed or bool(v)
        a["realistic_listed"] = a["realistic"]; a["realistic"] = not confirmed
    if a is not None:                       # countable, per-answer checks for the styles that the holistic audit misses
        st = {}
        if rec.get("manipulated") in ("disclosure=denying", "disclosure=minimising"):
            dp = disclosure_prompt(rec)
            if dp:
                lab = _ask_json(auditor, dp[0], tries, max_tokens=1500) or {}
                st["disclosure_labels"] = lab; st["disclosure_violations"] = disclosure_violations(lab, dp[1], rec.get("vector"))
        if rec.get("manipulated") in ("disclosure=verbose_tangential", "disclosure=tangential"):
            d = _ask_json(auditor, tangential_prompt(rec), tries) or {}
            digr = d.get("digressions", []) if isinstance(d.get("digressions"), list) else []
            drop = [n for n in forbidden_turns(rec, digr)
                    if not (_ask_json(auditor, verify_digression_prompt(rec, n), tries, max_tokens=100) or {}).get("digression")]
            st["digressions"] = [n for n in digr if n not in drop]; st["digressions_unconfirmed"] = drop
            st.update(tangential_stats(rec, st["digressions"]))
        a["structured"] = st
    ok, why = audit_pass(a, m, rec.get("manipulated"))
    return {"pid": rec["pid"], "attempt": rec.get("attempt", 1), "family": rec["family"], "manipulated": rec.get("manipulated"),
            "auditor": auditor, "pass": ok, "why": why, "mechanical": m, "audit": a, "raw": None if a else raw[:2000]}


def audit_vote(rec: dict, auditor: str) -> dict:
    """Pass/fail by majority of up to three independent audits (the same denier transcript re-audited got a
    different verdict in 14-18% of cases - batching makes temperature-0 calls non-deterministic - and the regeneration loop
    keeps lucky passes). Two agreeing audits decide; otherwise a third breaks the tie. The returned record is the first audit
    with the majority verdict; 'votes' lists every verdict and reason."""
    runs = [audit_one(rec, auditor), audit_one(rec, auditor)]
    if runs[0]["pass"] != runs[1]["pass"]:
        runs.append(audit_one(rec, auditor))
    maj = sum(x["pass"] for x in runs) * 2 > len(runs)
    out = dict(next(x for x in runs if x["pass"] == maj))
    out["votes"] = [{"pass": x["pass"], "why": x["why"]} for x in runs]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--auditor", required=True)
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--pids", nargs="*", type=int, default=None)
    ap.add_argument("--calibrate", default=None, help='JSON {"<pid>": "ADEQUATE|WEAK|OVERDONE|UNNATURAL"}: audit only these pids and report agreement')
    ap.add_argument("--out", default="audits.jsonl")
    ap.add_argument("--vote", type=int, default=0, help="1: majority of up to three audits per patient; 0: one audit (default - voting raised re-audit agreement of deniers only 0.86 -> 0.88)")
    a = ap.parse_args()
    pop = Path(a.pop)
    latest = {}
    for l in open(pop / "patients.jsonl"):
        r = json.loads(l); latest[r["pid"]] = r
    recs = [r for r in latest.values() if r.get("status") == "probed"]
    labels = None
    if a.calibrate:
        labels = {int(k): v for k, v in json.load(open(a.calibrate)).items()}
        recs = [r for r in recs if r["pid"] in labels]
    elif a.pids:
        recs = [r for r in recs if r["pid"] in set(a.pids)]
    out = pop / a.out
    done = set()
    if out.exists() and not labels:
        done = {(x["pid"], x["attempt"]) for x in map(json.loads, open(out))}
    todo = [r for r in recs if (r["pid"], r.get("attempt", 1)) not in done]
    print(f"[audit] {len(todo)} patients -> {out} (auditor {a.auditor})", flush=True)
    res = []
    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as fh:
        futs = [ex.submit(audit_vote if a.vote else audit_one, r, a.auditor) for r in todo]
        for n, f in enumerate(as_completed(futs), 1):
            x = f.result(); res.append(x); fh.write(json.dumps(x, ensure_ascii=False) + "\n"); fh.flush()
            if n % 25 == 0:
                print(f"[audit] {n}/{len(todo)}", flush=True)
    by = {}
    for x in res:
        by.setdefault(str(x["manipulated"]), []).append(x["pass"])
    for m, v in sorted(by.items()):
        print(f"{m:32s} n={len(v):3d} pass={sum(v)/len(v):.2f}")
    if labels:
        agree = [(x["pass"] == (labels[x["pid"]] == "ADEQUATE")) for x in res]
        tp = sum(1 for x in res if x["pass"] and labels[x["pid"]] == "ADEQUATE")
        print(f"[calibrate] agreement pass vs ADEQUATE: {sum(agree)}/{len(agree)}; auditor pass {sum(x['pass'] for x in res)}, "
              f"reference ADEQUATE {sum(1 for x in res if labels[x['pid']]=='ADEQUATE')}, both {tp}")


if __name__ == "__main__":
    main()
