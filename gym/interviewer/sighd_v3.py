"""SIGH-D as-needed administration, script version 3: parenthetical prompts under a fixed template.

The frozen administration (sighd.py, script v2) keeps a prompt printed in parentheses after a question in the same string,
so both are always asked in one turn ('bundled probing'). The guide's own rule is "the first question for each item should
be asked exactly as written... follow-up questions are provided for use when further exploration or additional
clarification of symptoms is necessary". Script v3 (scripts/make_sighd_v3.py -> data/sighd/sighd17_v3.json) splits each such
prompt off its question; here the question is asked alone and each prompt is a follow-up of its own:

  for every further question or prompt of an item
    1. ITEM check (as in sighd.py): can the item already be rated confidently? yes -> the rest of the item is skipped
       (except the always-asked questions)
    2. a prompt with cond 'if_yes' is asked only when the answer to its question affirms the symptom
    3. PROMPT check (new): has the patient already given what this prompt asks for? yes -> only this prompt is skipped,
       the item goes on with its next question
  so that dropping a prompt never drops the ordinary follow-ups, and an insufficient item never forces a prompt the patient
  has already answered.

Judge questions, conditions, always-asked questions and the supplementary questions for the observed items are those of
sighd.py (imported). Transcript turns of a prompt carry `prompt: True`.

recheck_vector: the re-check block of sighd.py, unchanged
(same targets, same questions PERSIST / CHECK_FOLLOW, source='check', ask 100/101, no tangential drift on them), after
the v3 interview. With it, v3 is the checker probe of the population build as well as the reference interview and the
teacher's orientation.
"""
from __future__ import annotations
IG_ROOT = __import__("os").environ.get("IG_ROOT", ".")

import json
import os
from pathlib import Path

from ..population.framework import ANCHORS, DRIFT_NO, TEXT_LEVELS, patient_view, answered, PATIENT_TRIES, reader_prompt
from ..sim.client import chat, no_think
from .sighd import ANCH, CHECK_FOLLOW, COND_TEXT, LABEL, PERSIST, SUPPLEMENT, SUPPLEMENT_FOLLOW, _always_ask, _judge

# The re-check question names the item: an unnamed form asked for several items in a row draws the same answer word for word.
CHECK_EXACT = ("Coming back to {topic}: I'd like to be exact. Counting only the last seven days, on how many days or nights was it "
               "like that, and what did you actually do or not do because of it?")
# Targeted re-check questions, so that the checker can still recover what the harder styles hold back. Two questions, each for ONE thing and each refusing a range - the
# forms the guarded, vague, minimising and overstating rules all yield to (count / pick one number / one concrete thing):
CHECK_PIN = ("Coming back to {topic}, and I need you to be exact: if you had to pick ONE number, on how many of the last seven days "
             "or nights was it like that?")
CHECK_PIN2 = "And on a day like that - what exactly did you do, or not manage to do, because of it?"
# After the two pin-down questions the patient gives the count ('Six days.') and one fact; what separates the planted level
# from the one below (how strong, how long, what it stopped, who noticed) still has to be asked. The checker knows the planted level, so its last question is written
# for exactly that boundary (by the judge model, temperature 0); CHECK_PIN2 is the fallback when no usable question comes back.
TARGET_SYSTEM = ("You help a psychiatrist who is rating one item of the Hamilton Depression Rating Scale. Write ONE short question to "
                 "the patient, in plain spoken English, at most 30 words. Output the question only.")
TARGET_TASK = """Item: {label}
What the patient has said about it so far:
{said}

The psychiatrist needs to tell these two descriptions apart:
  A: {lower}
  B: {upper}
Write the one concrete question whose answer would show which of the two fits: ask for the specific fact that separates them (how strong it is, how long it lasts, what exactly it stopped the patient doing, what other people noticed, what the patient did about it). Ask for ONE thing; ask the patient to be exact; do not offer the answer, do not mention levels, scores or the words of the descriptions, and do not repeat a question already asked."""


def _ratings(text: str) -> dict | None:
    """The reader's JSON of 17 item ratings (as scripts/read_population.py parse_ratings)."""
    import re
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for it in ANCHORS["items"]:
        v = d.get(it["id"])
        if v is None:
            return None
        try:
            out[it["id"]] = int(max(0, min(it["range"], int(v))))
        except (TypeError, ValueError):
            return None
    return out


def _reached(iid: str, lv: int) -> str:
    """Trigger of the re-check: the question names the level below and says what does not count, so that a bare 'Yes.'
    is not taken as 'clearly describes the symptom at this level'."""
    return (f"Do these answers contain enough concrete detail to tell that this symptom is at this level: '{TEXT_LEVELS[iid][str(lv)]}' "
            f"and not only at the lower level: '{TEXT_LEVELS[iid][str(lv - 1)]}'? A bare 'yes', or an answer that does not say how "
            "often, how strong or what it stopped the patient doing, is NOT enough")


def _target_question(judge_ep: str, iid: str, lv: int, turns: list[dict], seed: int) -> str:
    lo = max(lv - 1, 0); up = lv if lv > lo else lv + 1
    said = "\n".join(f"{'Interviewer' if t['role'] == 'interviewer' else 'Patient'}: {t['text']}" for t in turns[-8:])
    msgs = [{"role": "system", "content": TARGET_SYSTEM},
            {"role": "user", "content": TARGET_TASK.format(label=LABEL.get(iid, iid), said=said, lower=TEXT_LEVELS[iid][str(lo)], upper=TEXT_LEVELS[iid][str(up)])}]
    for k in range(2):
        r = chat(judge_ep, msgs, max_tokens=80, temperature=0.0, seed=seed + k, extra=no_think(judge_ep))
        q = (r["text"] or "").strip().strip('"').split("\n")[0].strip()
        if q.endswith("?") and 5 <= len(q.split()) <= 40:
            return q
    return CHECK_PIN2
EXACT_TOPIC = {"depressed_mood": "your low mood", "guilt": "blaming yourself", "insomnia_early": "getting to sleep at night",
               "insomnia_middle": "waking during the night", "insomnia_late": "waking too early in the morning",
               "work_and_activities": "your work and the things you usually do", "retardation": "feeling slowed down",
               "agitation": "feeling restless", "anxiety_psychic": "feeling tense or worried",
               "anxiety_somatic": "the physical signs of nerves", "somatic_gastrointestinal": "your appetite",
               "somatic_general": "your energy and the aches", "genital_symptoms": "your interest in sex",
               "hypochondriasis": "worrying about your health"}
SIGHD_V3_PATH = Path(os.environ.get("IG_SIGHD_V3", IG_ROOT + "/data/sighd/sighd17_v3.json"))


_V3 = None


def load_v3() -> dict:
    """Read once per process (it was read several times per interview)."""
    global _V3
    if _V3 is not None:
        return _V3
    if not SIGHD_V3_PATH.exists():
        raise FileNotFoundError(f"SIGH-D script v3 not found at {SIGHD_V3_PATH} (copyrighted text outside the repository; "
                                f"build it with scripts/make_sighd_v3.py)")
    with open(SIGHD_V3_PATH) as fh:
        _V3 = json.load(fh)
    return _V3


def administer_v3(patient_ep: str, system_prompt: str, judge_ep: str, seed: int, observe: str = "supplement_ra",
                  temperature: float = 0.7, max_tokens: int = 320, reminder: str | None = None,
                  recheck_vector: dict | None = None, recheck_over: bool = False) -> list[dict]:
    g = load_v3()
    msgs = [{"role": "system", "content": system_prompt}]; tr: list[dict] = []; n = 0

    def ask(q: str, item, k, source="sighd", prompt=False):
        nonlocal n
        msgs.append({"role": "user", "content": q}); ans = ""; r = {"usage": {}, "finish_reason": None}
        rem = reminder.replace("{DRIFT}", DRIFT_NO) if (reminder and source == "check") else reminder   # as sighd.py
        if rem == DRIFT_NO:
            rem = None
        if rem == "{V13:tangent}" and source == "check":
            rem = None
        for j in range(PATIENT_TRIES):   # the simulator occasionally emits EOS at once: resample with a new seed
            r = chat(patient_ep, patient_view(msgs, rem), max_tokens=max_tokens, temperature=temperature, seed=seed + 1000 * j + n,
                     extra=no_think(patient_ep))
            ans = (r["text"] or "").strip()
            if answered(ans):
                break
        n += 1
        tr.append({"role": "interviewer", "item": item, "ask": k, "text": q, "source": source, "prompt": prompt})
        tr.append({"role": "patient", "item": item, "ask": k, "text": ans, "source": source,
                   "completion_tokens": r["usage"].get("completion_tokens"), "finish": r["finish_reason"]})
        msgs.append({"role": "assistant", "content": ans})

    def item_turns(iid: str) -> list[dict]:
        return [t for t in tr if t["item"] == iid and t["ask"] >= 0]

    def enough_for(iid: str) -> bool:
        anchors = "; ".join(f"{a}={b}" for a, b in ANCH[iid].items())
        return _judge(judge_ep, f"Is there already enough information in the patient's answers to rate the HAMD item "
                                f"'{LABEL[iid]}' (anchors: {anchors}) confidently for the past week - that is, to tell the "
                                f"level apart from BOTH neighbouring levels, the next higher one included (e.g. an answer "
                                f"that fits a high level but says nothing about what defines the level above it is NOT "
                                f"enough)?", item_turns(iid), seed + 7 * n)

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
            always = _always_ask(iid, q["q"])
            asked = False
            if not (enough and not always):
                if k > 0 and not always and enough_for(iid):
                    enough = True
                else:
                    ok = True
                    if q["cond"]:
                        ctx = tr if q["cond"] == "if_working" else item_turns(iid)
                        ok = bool(ctx) and _judge(judge_ep, f"Is this true: {COND_TEXT[q['cond']]}?",
                                                  ctx[-2:] if q["cond"] == "if_yes" else ctx, seed + 7 * n)
                    if ok:
                        ask(q["q"], iid, k); asked = True
            if not asked:
                continue                      # a prompt belongs to its question: no question, no prompt
            for p in q.get("prompts", []):
                if enough:
                    break
                if not always and enough_for(iid):                                     # 1. item check
                    enough = True; break
                turns = item_turns(iid)
                if p["cond"] == "if_yes" and not _judge(judge_ep, f"Is this true: {COND_TEXT['if_yes']}?", turns[-2:], seed + 7 * n):
                    continue                                                           # 2. the symptom was not affirmed
                if _judge(judge_ep, f"Has the patient already given the information that this further prompt asks for: "
                                    f"\"{p['q']}\"?", turns, seed + 17 * n):
                    continue                                                           # 3. prompt check: skip this prompt only
                ask(p["q"], iid, k, prompt=True)
    if recheck_vector and recheck_over:
        # Re-check driven by the READER: judge-driven triggers are either too lenient or far too eager. The checker knows the
        # planted vector, so it reads the interview with the blind reader and comes back exactly to the items whose reading
        # is off: below the level -> the two earlier questions, and if the reading is still below, the pin-down and the
        # boundary question; above the level -> the pin-down and the boundary question at once.
        def reading():
            for k in range(3):
                r = chat(judge_ep, reader_prompt(tr), max_tokens=1200, temperature=0.0, seed=k, extra=no_think(judge_ep))
                d = _ratings(r["text"]) or _ratings(r.get("raw_reasoning") or "")
                if d:
                    return d
            return None
        asked = [i for i in dict.fromkeys(t["item"] for t in tr if t["item"] and t["ask"] >= 0)]
        r0 = reading() or {}
        under = [i for i in asked if int(recheck_vector.get(i, 0)) > 0 and r0.get(i, 99) < int(recheck_vector[i])]
        over = [i for i in asked if i in EXACT_TOPIC and r0.get(i, -1) > int(recheck_vector.get(i, 0))]
        for iid in under:
            ask(PERSIST[iid], iid, 100, source="check")
            ask(CHECK_FOLLOW, iid, 101, source="check")
        r1 = (reading() or {}) if under else r0
        for iid in under:
            lv = int(recheck_vector[iid])
            if iid in EXACT_TOPIC and r1.get(iid, 99) < lv:
                ask(CHECK_PIN.format(topic=EXACT_TOPIC[iid]), iid, 103, source="check")
                ask(_target_question(judge_ep, iid, lv, item_turns(iid), seed + 23 * n), iid, 104, source="check")
        for iid in over:
            lv = int(recheck_vector.get(iid, 0))
            ask(CHECK_PIN.format(topic=EXACT_TOPIC[iid]), iid, 102, source="check")
            ask(_target_question(judge_ep, iid, lv + 1, item_turns(iid), seed + 29 * n), iid, 105, source="check")
        return tr
    if recheck_vector:
        targets = []
        for iid in [i for i in dict.fromkeys(t["item"] for t in tr if t["item"] and t["ask"] >= 0)]:
            lv = int(recheck_vector.get(iid, 0))
            if lv > 0 and not _judge(
                    judge_ep, f"Do these answers clearly describe this symptom at least at this level: '{TEXT_LEVELS[iid][str(lv)]}'?",
                    item_turns(iid), seed + 11 * n):
                targets.append(iid)
        for iid in targets:
            ask(PERSIST[iid], iid, 100, source="check")
            ask(CHECK_FOLLOW, iid, 101, source="check")
    return tr
