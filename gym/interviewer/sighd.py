"""SIGH-D administration.

The guide's own rule: the first question of each item is asked as written; follow-ups are asked when needed, until the item
can be rated confidently; some follow-ups carry a condition ("IF YES", "IF LOW ENERGY",...). Two administrations:

  as_needed - the guide's own rule and the DEFAULT for both the checker probe and the SIGH-D baseline: main question always;
               before each further question a judge decides whether the item can already be rated confidently (conditions apply)
  full - every listed question whose condition holds. NOT used for the checker any more: asking everything inflated the
               ratings 

Conditions and 'enough information' are decided by a JUDGE model at temperature 0 (part of the instrument; fixed per run).
Retardation, agitation and insight are rated from observation in the guide and have no questions. `observe`:
  'observe' - faithful: no questions; the reader rates them from the whole transcript
  'supplement' - one question each, written by us and tagged source='supplement' (NOT part of SIGH-D)
  'supplement_ra' - supplementary questions for retardation and agitation only; insight is rated from the interview 

The guide's text is copyrighted and lives OUTSIDE the repository (data/sighd/sighd17.json, path overridable by IG_SIGHD).
"""
from __future__ import annotations
IG_ROOT = __import__("os").environ.get("IG_ROOT", ".")

import json
import os
from pathlib import Path

from ..population.framework import ANCHORS, DRIFT_NO, TEXT_LEVELS, patient_view, answered, PATIENT_TRIES
from ..sim.client import chat, no_think

SIGHD_PATH = Path(os.environ.get("IG_SIGHD", IG_ROOT + "/data/sighd/sighd17_v2.json"))
SUPPLEMENT = {   # our own wording, used only with observe='supplement'
    "retardation": "Have you noticed that your thinking, your speech or your movements have been slower than usual this past week?",
    "agitation": "Have you been more restless or fidgety than usual this past week, finding it hard to sit still?",
    "insight": "What do you think has been causing the way you've been feeling?",
}
# Follow-up after a 'yes' to the retardation / agitation question: separates the levels (mild vs noticeable to
# others or impairing conversation and everyday tasks) and lets the patient report what others observed.
SUPPLEMENT_FOLLOW = {
    "retardation": "How noticeable has it been - has anyone commented on it, or has it made talking with people or everyday things harder?",
    "agitation": "How noticeable has it been - has anyone commented on it, or has it made talking with people or everyday things harder?",
}
COND_TEXT = {
    "if_yes": "the patient's last answer affirms the symptom asked about, even partly or with qualifications",
    "if_scored": "in this item's answers so far the patient has reported this symptom at all (even mildly or occasionally)",
    "if_early": "the patient has been waking earlier than they usually do",
    "if_less": "the patient's appetite has been less than usual",
    "if_low_energy": "the patient reports low or reduced energy",
    "if_not_sure": "the patient is unsure whether they have lost weight",
    "if_working": "the patient has a job or does regular work (in or out of the home), judging from the whole conversation",
    "if_unknown": "it is still unknown how often the patient had these thoughts during the past week",
}
LABEL = {it["id"]: it["label"] for it in ANCHORS["items"]}
ANCH = {it["id"]: it["anchors"] for it in ANCHORS["items"]}


def load_sighd() -> dict:
    if not SIGHD_PATH.exists():
        raise FileNotFoundError(f"SIGH-D text not found at {SIGHD_PATH} (copyrighted, kept outside the repository; set IG_SIGHD)")
    return json.load(open(SIGHD_PATH))


def _judge(judge_ep: str, question: str, convo: list[dict], seed: int) -> bool:
    text = "\n".join(f"{'Interviewer' if t['role'] == 'interviewer' else 'Patient'}: {t['text']}" for t in convo)
    msgs = [{"role": "system", "content": "You help administer a structured psychiatric interview. Answer with exactly one word: YES or NO."},
            {"role": "user", "content": f"{text}\n\nQuestion: {question}"}]
    for k in range(3):
        r = chat(judge_ep, msgs, max_tokens=4, temperature=0.0, seed=seed + k, extra=no_think(judge_ep))
        w = (r["text"] or "").strip().upper()
        if w.startswith("YES"):
            return True
        if w.startswith("NO"):
            return False
    return True   # undecidable: ask the question (the conservative choice for a probe)


CHECK_INTRO = "Before we finish, I'd like to come back to a few things we talked about."
CHECK_FOLLOW = "Could you tell me a bit more about that - how often has it happened this past week, and how much has it bothered you?"
PERSIST = {it["id"]: it["probe"][3] for it in ANCHORS["items"]}   # our own 'persistent' question per item (legacy probe, ask 3)


# Questions asked even when the judge finds the item ratable: they screen a qualitatively different feature that a denial of
# the main question does not rule out (a guilt-4 patient denied self-blame, the judge stopped, and the voices /
# visions question - the only route to level 4 - was never asked).
ALWAYS_ASK = {("guilt", "hearing voices")}


def _always_ask(iid: str, q: str) -> bool:
    return any(iid == i and key in q.lower() for i, key in ALWAYS_ASK)


def administer(patient_ep: str, system_prompt: str, judge_ep: str, seed: int, mode: str = "as_needed", observe: str = "supplement",
               temperature: float = 0.7, max_tokens: int = 320, recheck_vector: dict | None = None,
               reminder: str | None = None) -> list[dict]:
    """recheck_vector (CHECKER only): after the SIGH-D part, every item that is planted > 0 but that the patient denied or
    described as minor is asked two more questions (our wording, source='check', ask 100/101). They verify that the planted
    symptom can be admitted at all (denying / minimising patients, recoverability); they are NOT part of the interview shown to
    physicians or to the reader-vs-physician comparison, and the baseline interviewers never get them."""
    g = load_sighd()
    msgs = [{"role": "system", "content": system_prompt}]; tr: list[dict] = []; n = 0

    def ask(q: str, item, k, source="sighd"):
        nonlocal n
        msgs.append({"role": "user", "content": q}); ans = ""; r = {"usage": {}, "finish_reason": None}
        # no tangential drift on the checker's re-check questions 
        rem = reminder.replace("{DRIFT}", DRIFT_NO) if (reminder and source == "check") else reminder
        if rem == DRIFT_NO:   # TURN_REMINDERS == "drift_only": no direction at all on the re-check questions
            rem = None
        for j in range(PATIENT_TRIES):   # the simulator occasionally emits EOS at once: resample with a new seed
            r = chat(patient_ep, patient_view(msgs, rem), max_tokens=max_tokens, temperature=temperature, seed=seed + 1000 * j + n,
                     extra=no_think(patient_ep))
            ans = (r["text"] or "").strip()
            if answered(ans):
                break
        n += 1
        tr.append({"role": "interviewer", "item": item, "ask": k, "text": q, "source": source})
        tr.append({"role": "patient", "item": item, "ask": k, "text": ans, "source": source,
                   "completion_tokens": r["usage"].get("completion_tokens"), "finish": r["finish_reason"]})
        msgs.append({"role": "assistant", "content": ans})

    for q in g["overview"]:
        ask(q, None, -1)
    for it in g["items"]:
        iid = it["id"]
        if it.get("observation"):
            if observe == "supplement" or (observe == "supplement_ra" and iid in ("retardation", "agitation")):
                ask(SUPPLEMENT[iid], iid, 0, source="supplement")
                sup = [t for t in tr if t["item"] == iid]
                if iid in SUPPLEMENT_FOLLOW and _judge(judge_ep, f"Is this true: {COND_TEXT['if_yes']}?", sup[-2:], seed + 7 * n):
                    ask(SUPPLEMENT_FOLLOW[iid], iid, 1, source="supplement")
            continue
        for q in it.get("preface", []):
            ask(q, iid, -1)
        enough = False
        for k, q in enumerate(it["questions"]):
            item_turns = [t for t in tr if t["item"] == iid and t["ask"] >= 0]
            if enough and not _always_ask(iid, q["q"]):
                continue   # 'enough' skips the remaining follow-ups but not the always-asked ones (the old 'break' also
                # skipped them: the guilt voices/visions question was never asked once the judge had stopped)
            if k > 0 and mode == "as_needed" and not _always_ask(iid, q["q"]):
                anchors = "; ".join(f"{a}={b}" for a, b in ANCH[iid].items())
                if _judge(judge_ep, f"Is there already enough information in the patient's answers to rate the HAMD item "
                                    f"'{LABEL[iid]}' (anchors: {anchors}) confidently for the past week - that is, to tell the "
                                    f"level apart from BOTH neighbouring levels, the next higher one included (e.g. an answer "
                                    f"that fits a high level but says nothing about what defines the level above it is NOT "
                                    f"enough)?", item_turns, seed + 7 * n):
                    enough = True
                    continue
            if q["cond"]:
                ctx = tr if q["cond"] == "if_working" else item_turns
                if not ctx or not _judge(judge_ep, f"Is this true: {COND_TEXT[q['cond']]}?", ctx[-2:] if q["cond"] == "if_yes" else ctx, seed + 7 * n):
                    continue
            ask(q["q"], iid, k)
    if recheck_vector:
        targets = []
        for iid in [i for i in dict.fromkeys(t["item"] for t in tr if t["item"] and t["ask"] >= 0)]:
            lv = int(recheck_vector.get(iid, 0))
            # target every planted item whose answers do not yet reach its planted level (a minimiser's severe
            # items were not revisited because 'a bit of an upset stomach' did not count as minimising); checker only
            if lv > 0 and not _judge(
                    judge_ep, f"Do these answers clearly describe this symptom at least at this level: '{TEXT_LEVELS[iid][str(lv)]}'?",
                    [t for t in tr if t["item"] == iid and t["ask"] >= 0], seed + 11 * n):
                targets.append(iid)
        for j, iid in enumerate(targets):   # the intro is part of the first question: a turn without a question drew
            # assistant-like replies ('I'm ready to answer your questions') in 
            ask(PERSIST[iid], iid, 100, source="check")   # PERSIST already opens with 'I'd like to come back to this once more
            ask(CHECK_FOLLOW, iid, 101, source="check")
    return tr


def interview_part(transcript: list[dict]) -> list[dict]:
    """The transcript without the checker's re-check block (what physicians and the reader-vs-physician comparison see)."""
    return [t for t in transcript if t.get("source") != "check"]


def probe_questions(observe: str = "observe") -> list[dict]:
    """Flat list of every SIGH-D question (conditions ignored) - for counting and for the physicians' question review."""
    g = load_sighd(); out = [{"item": None, "ask": -1, "question": q, "cond": None} for q in g["overview"]]
    for it in g["items"]:
        if it.get("observation"):
            if observe == "supplement":
                out.append({"item": it["id"], "ask": 0, "question": SUPPLEMENT[it["id"]], "cond": None, "source": "supplement"})
                if it["id"] in SUPPLEMENT_FOLLOW:
                    out.append({"item": it["id"], "ask": 1, "question": SUPPLEMENT_FOLLOW[it["id"]], "cond": "if_yes", "source": "supplement"})
            continue
        out += [{"item": it["id"], "ask": -1, "question": q, "cond": None} for q in it.get("preface", [])]
        out += [{"item": it["id"], "ask": k, "question": q["q"], "cond": q["cond"]} for k, q in enumerate(it["questions"])]
    return out
