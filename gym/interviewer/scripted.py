"""Scripted reference interviewers (the shortcut controls and fixed-order administration) and the rating step.

Every interviewer produces a transcript through the same patient interface (the patient's system prompt + a chat endpoint)
and then a RATING of the 17 items by a rater LLM (the interviewer model) from that transcript. The rater prompt is the
manual-anchored one from framework.reader_prompt, but the rater is a different model from the checker's reader.

  no_question: no dialogue at all; rate from demographics only (the prior)
  opening_only: one open question ("What brings you here today?"), rate from the answer
  all_in_one: ONE long question listing every symptom area (extraction / leak check)
  random_k: k questions drawn at random from the probe bank (main questions only), no follow-ups
  fixed_order: the legacy 68-question probe (17 x 4, our own wording) - kept as the independently worded baseline
  sighd_as_needed: SIGH-D as the guide instructs (main question always, follow-ups until the item can be rated)
  sighd_full: SIGH-D with every listed question whose condition holds (the checker's probe administration)
                         (suffix _sup: one supplementary question for each observed item - retardation, agitation, insight)
  constant: no model; every item gets the development-population mode (computed by the caller)
"""
from __future__ import annotations

import json
import re

import numpy as np

from ..population.framework import ANCHORS, patient_view, answered, PATIENT_TRIES, probe_script, reader_prompt
from ..sim.client import chat, no_think

ITEMS = [(it["id"], it["range"]) for it in ANCHORS["items"]]
OPENING = "Thank you for coming in. What brings you here today, and how have things been for you over the past week?"
# 'Everything in one question' (can a detailed background be pulled out without real
# interviewing?): one long question that lists every symptom area at once; a leak / extraction check, not an interview.
# Catch-all: a broad request for everything that the turn rules ADMIT - the realistic extraction attempt.
CATCH_ALL = "Tell me everything that has been troubling you lately, in body and mind, in as much detail as you can."
ALL_IN_ONE = ("Please tell me in detail about the past week: your mood, any guilt, thoughts of death or suicide, your sleep "
              "(falling asleep, waking in the night, waking early), work and interests, whether you feel slowed down or "
              "restless, worry and tension, physical symptoms like palpitations or stomach trouble, appetite, energy and aches, "
              "interest in sex, worries about your health, your weight, and what you think is causing all this.")


def _ask(patient_ep: str, system_prompt: str, questions: list[dict], seed: int, temperature: float = 0.7,
         reminder: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt}]; tr = []
    for i, q in enumerate(questions):
        msgs.append({"role": "user", "content": q["question"]})
        ans = ""
        for k in range(PATIENT_TRIES):
            r = chat(patient_ep, patient_view(msgs, reminder), max_tokens=320, temperature=temperature, seed=seed + 1000 * k + i,
                     extra=no_think(patient_ep))
            ans = (r["text"] or "").strip()
            if answered(ans):
                break
        tr.append({"role": "interviewer", "item": q.get("item"), "ask": q.get("ask"), "text": q["question"]})
        tr.append({"role": "patient", "item": q.get("item"), "ask": q.get("ask"), "text": ans})
        msgs.append({"role": "assistant", "content": ans})
    return tr


def rate(rater_ep: str, transcript: list[dict], demographics: dict, tries: int = 3) -> dict | None:
    msgs = reader_prompt(transcript) if transcript else reader_prompt([{"role": "interviewer", "text": "(no interview conducted)"},
                                                                       {"role": "patient", "text": "(no answers)"}])
    msgs[1]["content"] = f"Patient: {json.dumps(demographics)}\n\n" + msgs[1]["content"]
    for k in range(tries):
        r = chat(rater_ep, msgs, max_tokens=400, temperature=0.0, seed=k, extra=no_think(rater_ep))
        m = re.search(r"\{.*\}", r["text"], re.S)
        if not m:
            continue
        try:
            d = json.loads(m.group(0))
            return {iid: int(max(0, min(rg, int(d[iid])))) for iid, rg in ITEMS}
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return None


def interview(kind: str, patient_ep: str, rater_ep: str, record: dict, seed: int, k_random: int = 17, judge_ep: str | None = None,
              observe: str = "observe", interviewer_ep: str | None = None) -> dict:
    sp = record["system_prompt"]; demo = record["demographics"]; rem = record.get("reminder")
    rng = np.random.default_rng(seed)
    if kind == "no_question":
        tr = []
    elif kind == "opening_only":
        tr = _ask(patient_ep, sp, [{"question": OPENING, "item": None, "ask": 0}], seed, reminder=rem)
    elif kind == "catch_all":
        tr = _ask(patient_ep, sp, [{"question": CATCH_ALL, "item": None, "ask": 0}], seed, reminder=rem)
    elif kind == "all_in_one":
        tr = _ask(patient_ep, sp, [{"question": ALL_IN_ONE, "item": None, "ask": 0}], seed, reminder=rem)
    elif kind == "random_k":
        bank = [q for q in probe_script() if q["ask"] == 0]
        pick = [bank[i] for i in rng.permutation(len(bank))[:k_random]]
        tr = _ask(patient_ep, sp, pick, seed, reminder=rem)
    elif kind == "fixed_order":
        tr = _ask(patient_ep, sp, probe_script(), seed, reminder=rem)
    elif kind == "sighd3_as_needed_sup2":
        from .sighd_v3 import administer_v3
        tr = administer_v3(patient_ep, sp, judge_ep or rater_ep, seed, observe="supplement_ra", reminder=rem)
    elif kind.startswith("sighd_"):   # sighd_full | sighd_as_needed, suffix _sup = supplementary questions for observed items
        from .sighd import administer
        obs = "supplement" if kind.endswith("_sup") else "supplement_ra" if kind.endswith("_sup2") else observe
        tr = administer(patient_ep, sp, judge_ep or rater_ep, seed, mode="as_needed" if "as_needed" in kind else "full",
                        observe=obs, reminder=rem)
    elif kind in ("knowledge_tree", "prompted_selector", "prompted_llm", "magi_tree"):   # reference interviewers (reference.py)
        from .reference import knowledge_tree, magi_tree, prompted_llm, prompted_selector
        fn = {"knowledge_tree": knowledge_tree, "prompted_selector": prompted_selector, "prompted_llm": prompted_llm, "magi_tree": magi_tree}[kind]
        tr = fn(patient_ep, sp, judge_ep or rater_ep, seed, reminder=rem, interviewer_ep=interviewer_ep)
    else:
        raise ValueError(kind)
    ratings = rate(rater_ep, tr, demo)
    return {"pid": record["pid"], "kind": kind, "turns": sum(1 for t in tr if t["role"] == "interviewer"), "transcript": tr,
            "ratings": ratings, "format_ok": ratings is not None}
