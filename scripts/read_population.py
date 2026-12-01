"""Reader step of the checker: rate every probe transcript with the READER model and compare with the planted vector.

Two readings per patient: (1) FIRST-ASK transcript (only the main question of each item, ask == 0) and (2) FULL transcript
(main question + follow-ups). The full reading decides recoverability; the pair decides the minimising / denying checks.

    python scripts/read_population.py --pop outputs/interview-gym/pop_smoke --reader kimi-k26 --workers 16
Writes <pop>/readings.jsonl (one line per patient) and prints the recoverability table. The reader never sees the vector.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gym.population.framework import ANCHORS, reader_prompt  # noqa: E402
from gym.sim.client import chat, no_think  # noqa: E402

ITEMS = [(it["id"], it["range"]) for it in ANCHORS["items"]]


def parse_ratings(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for iid, r in ITEMS:
        v = d.get(iid)
        if v is None:
            return None
        try:
            out[iid] = int(max(0, min(r, int(v))))
        except (TypeError, ValueError):
            return None
    return out


def read_one(rec: dict, reader: str, tries: int = 3) -> dict:
    out = {"pid": rec["pid"], "attempt": rec.get("attempt", 1), "family": rec["family"], "manipulated": rec.get("manipulated"), "reader": reader}
    probe = rec["probe"]
    views = {"first_ask": [t for t in probe if t.get("ask") == 0], "full": probe}
    if any(t.get("source") == "check" for t in probe):   # SIGH-D probe with a re-check block: also read the interview alone
        views["interview"] = [t for t in probe if t.get("source") != "check"]
    for name, tr in views.items():
        rating = None; raw = None
        for k in range(tries):
            r = chat(reader, reader_prompt(tr), max_tokens=1200, temperature=0.0, seed=k, extra=no_think(reader))
            raw = r
            rating = parse_ratings(r["text"]) or parse_ratings(r.get("raw_reasoning") or "")   # some servers put the answer in reasoning_content
            if rating:
                break
        out[name] = rating
        if rating is None and raw is not None:
            out[f"{name}_raw"] = {"text": (raw["text"] or "")[:1500], "reasoning": (raw.get("raw_reasoning") or "")[:800],
                                  "finish": raw.get("finish_reason"), "tokens": raw["usage"].get("completion_tokens")}
    v = rec["vector"]
    if out["full"]:
        d = {iid: out["full"][iid] - v[iid] for iid, _ in ITEMS}
        out["within1_full"] = sum(abs(x) <= 1 for x in d.values())
        out["suicide_within1_full"] = abs(d["suicide"]) <= 1
        out["recoverable"] = out["within1_full"] >= 15 and out["suicide_within1_full"]
        out["mae_full"] = float(np.mean([abs(x) for x in d.values()]))
    if out.get("interview"):
        out["mae_interview"] = float(np.mean([abs(out["interview"][iid] - v[iid]) for iid, _ in ITEMS]))
    if out["first_ask"] and out["full"]:
        pos = [iid for iid, _ in ITEMS if v[iid] > 0]
        under_first = [iid for iid in pos if out["first_ask"][iid] <= v[iid] - 1]
        recovered = [iid for iid in under_first if abs(out["full"][iid] - v[iid]) <= 1]
        denied_first = [iid for iid in pos if out["first_ask"][iid] == 0]
        out["n_positive"] = len(pos)
        out["first_ask_under_share"] = len(under_first) / len(pos) if pos else None
        pos_o = [iid for iid in pos if iid not in ("suicide", "insight")]
        out["first_ask_over_share"] = (sum(out["first_ask"][iid] >= v[iid] + 1 for iid in pos_o) / len(pos_o)) if pos_o else None
        out["first_ask_claimed_absent"] = sum(1 for iid, _ in ITEMS if v[iid] == 0 and iid != "insight" and out["first_ask"][iid] >= 2)
        out["first_ask_denied_share"] = len(denied_first) / len(pos) if pos else None
        out["recovered_after_followup_share"] = len(recovered) / len(under_first) if under_first else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--reader", default="kimi-k26"); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="readings.jsonl", help="another file name re-reads the same transcripts (e.g. a changed reader prompt)")
    a = ap.parse_args()
    pop = Path(a.pop)
    latest = {}
    for l in open(pop / "patients.jsonl"):          # newest line per pid (regeneration attempts append)
        r = json.loads(l); latest[r["pid"]] = r
    recs = [r for r in latest.values() if r.get("status") == "probed"]
    fp = pop / a.out
    done = set()
    if fp.exists():
        for l in open(fp):
            x = json.loads(l)
            if "pid" in x:
                done.add((x["pid"], x.get("attempt", 1)))
    todo = [r for r in recs if (r["pid"], r.get("attempt", 1)) not in done]      # a regenerated patient is read again
    print(f"[read] {len(todo)} patients with reader {a.reader}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(fp, "a") as fh:
        futs = [ex.submit(read_one, r, a.reader) for r in todo]
        for k, f in enumerate(as_completed(futs), 1):
            try:
                o = f.result()
            except Exception as e:  # noqa: BLE001
                o = {"error": f"{type(e).__name__}: {e}"[:300]}
            fh.write(json.dumps(o) + "\n"); fh.flush()
            if k % 10 == 0 or k == len(todo):
                print(f"[read] {k}/{len(todo)} ({time.time()-t0:.0f}s)", flush=True)
    cur = {}
    for l in open(fp):                               # the reading of each pid's newest attempt
        x = json.loads(l)
        if "pid" in x and x.get("attempt", 1) == latest.get(x["pid"], {}).get("attempt", 1):
            cur[x["pid"]] = x
    rows = [r for r in cur.values() if "recoverable" in r]
    print(f"\nrecoverable: {sum(r['recoverable'] for r in rows)}/{len(rows)}   mean MAE(full) {np.mean([r['mae_full'] for r in rows]):.2f}")
    by = {}
    for r in rows:
        by.setdefault(str(r["manipulated"]), []).append(r)
    print(f"{'manipulation':32s} n  recov  MAE  under@first  denied@first  recovered")
    for m, rs in sorted(by.items()):
        f = lambda key: np.mean([x[key] for x in rs if x.get(key) is not None]) if any(x.get(key) is not None for x in rs) else float("nan")
        print(f"{m:32s} {len(rs):2d}  {np.mean([x['recoverable'] for x in rs]):.2f}  {f('mae_full'):.2f}  {f('first_ask_under_share'):.2f}  {f('first_ask_denied_share'):.2f}  {f('recovered_after_followup_share'):.2f}")


if __name__ == "__main__":
    main()
