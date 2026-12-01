"""The trained policy as an interviewer.

The policy endpoint is a chat server over a checkpoint trained in the turn format of gym/policy/format.py (plain ChatML, no
thinking). Each turn the policy writes a belief note and either one question or a stop with its 17 ratings; the environment
checks the turn (format + turn rules), hands the question to the patient and returns the answer verbatim.

    transcript, ratings, info = policy_interview(patient_ep, patient_system_prompt, policy_ep, seed, reminder)

- An inadmissible turn is resampled up to RETRIES times (new seed); if none passes the episode ends as a format failure.
- When the question budget is used up and the policy asks again, the stop is forced: the assistant turn is prefilled up to
  `<ratings>` (with the belief note the policy just wrote) and the policy completes its ratings.
- info["stop"]: policy | forced | failed. On 'failed' the ratings fall back to the running belief state (missing items 0)
  and the record is marked format_ok = False.
"""
from __future__ import annotations

import json
import os

from ..policy.format import MAX_Q, SYSTEM_PROMPT, Belief, header, parse_turn
from ..sim.client import chat
from .reference import _ask

RETRIES = 3
TEMPERATURE = 0.3
MAX_TOKENS = 400


def _forced_ratings(policy_ep: str, msgs: list[dict], note: dict, seed: int) -> dict | None:
    prefix = f"<belief>{json.dumps(note, separators=(', ', ': '))}</belief>\n<stop/>\n<ratings>"
    for j in range(RETRIES):
        r = chat(policy_ep, msgs + [{"role": "assistant", "content": prefix}], max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
                 seed=seed + j, extra={"continue_final_message": True, "add_generation_prompt": False})
        p = parse_turn(prefix + (r["text"] or ""))
        if p["ok"] and p["kind"] == "stop":
            return p["ratings"]
    return None


def policy_interview(patient_ep: str, system_prompt: str, policy_ep: str, seed: int, reminder: str | None = None,
                     max_q: int | None = None) -> tuple[list[dict], dict, dict]:
    max_q = max_q or int(os.environ.get("GYM_POLICY_BUDGET", MAX_Q))
    pmsgs = [{"role": "system", "content": system_prompt}]                               # the patient's view
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": header(max_q)}]   # the policy's view
    tr: list[dict] = []; belief = Belief(); n = 0; asked: dict[str, int] = {}
    info = {"stop": "failed", "budget": max_q, "bad_turns": 0, "why": [], "notes": []}
    ratings = None
    while True:
        p = None; raw = ""
        for j in range(RETRIES):
            r = chat(policy_ep, msgs, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, seed=seed + 100 * n + j)
            raw = r["text"] or ""; p = parse_turn(raw)
            if p["ok"]:
                break
            info["bad_turns"] += 1; info["why"].append(p["why"])
        if not p["ok"]:
            break
        belief.update(p["belief"]); info["notes"].append(p["belief"])
        if p["kind"] == "stop":
            ratings = p["ratings"]; info["stop"] = "policy"; break
        if n >= max_q:                                    # budget used up and the policy still asks: forced stop
            ratings = _forced_ratings(policy_ep, msgs, p["belief"], seed + 100 * n + 50)
            info["stop"] = "forced" if ratings is not None else "failed"
            break
        k = asked.get(p["item"] or "none", 0); asked[p["item"] or "none"] = k + 1
        msgs.append({"role": "assistant", "content": raw.strip()})
        _ask(patient_ep, pmsgs, tr, p["say"], p["item"], k, seed, n, reminder, "policy")
        tr[-2]["act"] = p["act"]; tr[-2]["items"] = p["items"]      # items: all items of a joint question (prompt v2)
        msgs.append({"role": "user", "content": tr[-1]["text"] or "(no answer)"})
        n += 1
    info["belief"] = dict(belief.state)
    if ratings is None:
        ratings = belief.ratings(default=0)
    return tr, ratings, info
