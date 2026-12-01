"""The trained policy as a RATER of other interviewers' transcripts, in its own format ('how does the
trained model rate?' - not with the reader prompt). A stored interview is replayed to the policy as if it had asked the
questions itself: system prompt + [interview start], then for every question an assistant turn
<belief>{}</belief><ask item=... act=...>question</ask> and the patient's reply as the user turn; at the end the assistant
turn is prefilled with <belief>{}</belief><stop/><ratings> and the policy completes the 17 ratings (the forced-stop path of
gym.interviewer.policy). Belief notes are left empty ({} = 'nothing new'): the other interviewer's ratings must not leak in.

    PYTHONPATH=<code> python3 scripts/replay_rate.py --pop <pool> --policy policy-grpo-d policy-grpo-d-2... \
        --src baselines_qwen35-9b_sj_q9b.jsonl... [--pids test512.json] [--workers 32]
Writes <pop>/replay_<policy>__<src> with {pid, kind, ratings, format_ok}; resume skips (pid, kind) already written.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gym.interviewer.policy import _forced_ratings  # noqa: E402
from gym.policy.format import SYSTEM_PROMPT, header, render_ask  # noqa: E402


def messages(transcript: list[dict], max_q: int = 60) -> list[dict] | None:
    turns = [(transcript[i], transcript[i + 1]) for i in range(0, len(transcript) - 1, 2)]
    if 2 * len(turns) != len(transcript) or not turns or len(turns) > max_q:
        return None
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": header(max_q)}]
    seen: set[str] = set()
    for q, a in turns:
        if q["role"] != "interviewer" or a["role"] != "patient":
            return None
        item = q.get("item"); cur = [i for i in (q.get("items") or ([item] if item else []))]
        act = "open" if item is None else "screen" if item not in seen else "probe"
        seen.update(cur)
        msgs.append({"role": "assistant", "content": render_ask({}, item, act, q["text"] or "...", cur)})
        msgs.append({"role": "user", "content": (a["text"] or "").strip() or "(no answer)"})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True); ap.add_argument("--policy", nargs="+", required=True)
    ap.add_argument("--src", nargs="+", required=True); ap.add_argument("--pids", default=None)
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); pop = Path(a.pop)
    keep = set(json.load(open(a.pids))["pids"]) if a.pids else None
    for src in a.src:
        out = pop / f"replay_{a.policy[0]}__{src}"
        done = {(json.loads(l)["pid"], json.loads(l)["kind"]) for l in open(out)} if out.exists() else set()
        rows = []
        for l in open(pop / src):
            r = json.loads(l)
            if r.get("error") or not r.get("transcript") or (keep is not None and r["pid"] not in keep):
                continue
            k = r.get("kind") or "policy"
            if (r["pid"], k) not in done:
                rows.append((r["pid"], k, r["transcript"]))
        print(f"[replay] {src}: {len(rows)} transcripts to rate with {a.policy[0]} ({len(done)} done)", flush=True)

        def one(i, pid, kind, tr):
            msgs = messages(tr)
            if msgs is None:
                return {"pid": pid, "kind": kind, "ratings": None, "format_ok": False, "why": "transcript not replayable"}
            rt = _forced_ratings(a.policy[i % len(a.policy)], msgs, {}, a.seed + pid)
            return {"pid": pid, "kind": kind, "ratings": rt, "format_ok": rt is not None}
        n_ok = 0
        with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as fh:
            futs = [ex.submit(one, i, *row) for i, row in enumerate(rows)]
            for j, f in enumerate(as_completed(futs), 1):
                res = f.result(); fh.write(json.dumps(res) + "\n"); fh.flush(); n_ok += res["format_ok"]
                if j % 100 == 0:
                    print(f"[replay] {j}/{len(rows)}", flush=True)
        print(f"[replay] {src}: {n_ok} rated of {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
