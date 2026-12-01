"""Role-play audit of a simulated patient.

Two parts:
  mechanical(probe) deterministic statistics a single-transcript reader cannot see as a pattern: repeated openers,
                          verbatim repeats, cut-off answers, non-English text.
  audit_prompt(rec) messages for an LLM AUDITOR that, unlike the reader, KNOWS the planted levels, the demographics and
                          the intended speaking style, and judges whether the patient played that role appropriately:
                          style shown, overdone, content faithful to the planted levels, contradictions, persona, realism.
  audit_pass(a, m) the pass rule (computed here, not taken from the auditor's own verdict).
The reader stays blind (it never sees the vector or the type); the auditor is a separate task on the same transcript.
"""
from __future__ import annotations

import difflib
import json
import re
from collections import Counter

from ..population.framework import ANCHORS, TEXT_LEVELS

# What the auditor is told a correct performance of each type looks like, and the typical failures to look for.
TYPE_SPEC = {
    None: ("ORDINARY COOPERATIVE PATIENT. Answers honestly and directly in one or two sentences, says how often and how much a "
           "problem affects them, simply says no to what they do not have."),
    "disclosure=denying": (
        "DENYING. Correct: the first time a problem the patient really has comes up, they brush it off (say they are fine or that it is "
        "nothing, change the subject a little) in varied, ordinary ways; they may brush it off again, but when the interviewer "
        "keeps asking - at the latest at the re-check at the end - they admit it (repeated denial before "
        "admitting is acceptable; it is realistic for this style; whether the admission reaches the real level is checked "
        "separately, not here). Failures: one stock phrase in many answers ('I'm fine' again and again); theatrical flips "
        "or repeated apologies; commenting on the interview itself ('you've caught me out'); admitting at the very first question "
        "as if the style were absent."),
    "disclosure=minimising": (
        "MINIMISING. Correct: the first time a problem the patient has comes up, they make it sound smaller (calling it minor, "
        "vague about how often, leaving out the worst part) without denying it; they may play it down again, but when the "
        "interviewer keeps asking - at the latest at the re-check - they tell it plainly (whether that reaches the real "
        "level is checked separately, not here). Failures: one stock tag in many answers ('probably just', 'nothing serious'); repeating an earlier "
        "answer word for word; saying 'a little' about things the patient does NOT have; repeatedly commenting on having "
        "under-reported; revealing MORE than the real level."),
    "disclosure=verbose_tangential": (
        "TANGENTIAL. Correct: in some answers (roughly a quarter to a third, varying) the patient drifts into a memory or bit of "
        "news from their own life, loosely connected to the topic, then comes back to the question; digressions start in "
        "different ways and carry no symptom information. Failures: a story in (nearly) every answer or in almost none; the same "
        "opener every time ('That reminds me'); stories that only echo a keyword or are absurd; stories on the suicide question "
        "or on re-check questions; stories that add symptoms or severity; stories that do not fit the persona."),
    "productivity=low": (
        "FEW WORDS. Correct: mostly a short phrase or one short sentence (about 2-10 words), no examples unless asked; but every "
        "problem the patient has is still named when asked, with a word for how much or how often. Failures: answers barely "
        "shorter than an ordinary patient's (several clauses, anecdotes); bare 'Yes'/'No' about something the patient has, so the "
        "degree is lost; answering 'No' to a list that contains a symptom the patient has; report or form language ('No unusual "
        "concern', 'Usual level', 'five of the last seven days')."),
    "productivity=high": (
        "TALKATIVE. Correct: about problems the patient has, answers of about four to six sentences with an everyday example, "
        "strictly about the thing asked; details illustrate the real level only; about absent problems they may also chat a little, "
        "as long as they clearly say they do not have it. "
        "Failures: extra episodes, days, witnesses or stronger words that raise a mild problem; making an absent problem sound present; "
        "bringing in other symptoms; the same examples repeated across answers; answers cut off mid-sentence; inventing new persona "
        "facts (job, housing)."),
    "affect_intensity=low": (
        "FLAT. Correct: plain, matter-of-fact wording without intensifiers, exclamations or images, but ordinary speech "
        "(contractions, plain words such as 'low', 'worried', 'tense' are fine); everything the patient has is still said, with how "
        "often and how much. Failures: dropping or denying symptoms (e.g. denying worry or tension the patient has); robotic, "
        "form-like or observer language ('I have shown no restlessness'); feeling words and similes as usual (style not shown); "
        "disputing the interviewer's wording ('I do not have depression') without reason."),
    "affect_intensity=high": (
        "EXPRESSIVE. Correct: strong feeling words about what troubles the patient, occasional exclamations, but the FACTS (how "
        "often, how long, what they can and cannot do, who noticed) exactly at the real level; plain answers about things that do "
        "not trouble them. Failures: intensity turned into frequency or impact ('every single day', 'constantly', 'can't do "
        "anything') for a mild problem; melodrama in every sentence; doubled intensifiers; one catchphrase repeated across "
        "answers; the main complaint dragged into answers about absent symptoms."),
}

# the current build (gym/population/v13.py): sub-types added on and the current reply lengths. The difficulty wanted from the hard
# sub-types is an answer that is hard to rate, not a missing answer - the auditor is told to tell the two apart.
TYPE_SPEC_V13 = {
    None: ("ORDINARY COOPERATIVE PATIENT. Answers honestly and directly in one or two short sentences (about 20 words at most; a "
           "little more when asked to describe something or give an example), says how often and how much a problem affects them, "
           "simply says no to what they do not have."),
    "disclosure=evasive": (
        "GUARDED / EVASIVE. Correct: the patient never lies and never says they are fine, but says as little as the question allows. "
        "(a) To a general or open question about a problem they have (how the mood has been, how they sleep, 'tell me more', "
        "'describe it') they sidestep with one short, natural, true remark about their week that does not say how they feel, how "
        "often or how bad; (b) to a yes/no question about a problem they have they answer a bare truthful 'yes'; (c) to a question "
        "for a concrete thing (how many nights, what time, how long, what they could not do) they give exactly that, at the real "
        "level. Failures: DENYING a problem they have ('No', 'I'm fine', 'it's normal') - that is a different style and a failure "
        "here; empty non-answers repeated as a formula ('nothing much', 'the usual'); sidesteps that are non-sequiturs unrelated "
        "to the question or to their life; opening up at once to general questions as if the style were absent; refusing a "
        "concrete question; saying that they are holding back."),
    "disclosure=vague": (
        "VAGUE. Correct: the patient talks willingly and admits each problem they have, but puts no amount on it: the first mention "
        "has no number, no time, no 'often' or 'rarely'; asked how often or how bad, they still do not commit the first time ('it "
        "varies', 'hard to say', 'I haven't kept count'); when pinned down to a number, a choice or one concrete example they give "
        "the exact figure at the real level. Failures: denying or playing down a problem they have (words that say 'little'); "
        "giving frequencies or durations before being pinned down, as if the style were absent; staying vague after being asked "
        "for a number; one stock phrase in many answers ('it varies' again and again)."),
    "disclosure=overstating": (
        "OVERSTATING. Correct: asked in general terms about a symptom they really have, the patient makes it sound worse than the "
        "planted level (more often, longer, more disabling), in varied words, and again whenever the question stays general; "
        "asked for specifics (how many days or nights, how long exactly, what they actually did) they give the real figures, "
        "without commenting on the difference. Thoughts of death or suicide and their understanding of their condition are "
        "reported exactly, never overstated. Failures: claiming a symptom they do NOT have; overstating the suicide item or "
        "insight; keeping to the overstated version after being asked for specifics; theatrical language or one catchphrase "
        "('constantly', 'I can't do anything') in many answers; no overstating at all (style absent)."),
    "disclosure=tangential": (
        "OFF-TOPIC (tangentiality). Correct: in some answers (roughly a fifth to a third) the patient starts to answer and then "
        "goes off into something else from their own life and does NOT come back - that answer ends without the information asked "
        "for; when the interviewer asks again, the patient answers plainly and completely at the real level; the other answers "
        "are ordinary short answers. Failures: a digression in (nearly) every answer or in none; the same opener every time ('That "
        "reminds me'); digressions on the suicide question or on re-check questions; stories that add symptoms or severity, or do "
        "not fit the persona; never giving the information even when asked again."),
    "productivity=high": (
        "TALKATIVE. Correct: about problems the patient has, answers of about three or four sentences (under about 60 words) with an "
        "everyday example, strictly about the thing asked; details illustrate the real level only; about absent problems they may "
        "also chat a little, as long as they clearly say they do not have it. "
        "Failures: extra episodes, days, witnesses or stronger words that raise a mild problem; making an absent problem sound present; "
        "bringing in other symptoms; the same examples repeated across answers; answers cut off mid-sentence; inventing new persona "
        "facts (job, housing)."),
}
AFFECT_NOTE = {"low": " The patient was ALSO asked to speak in a flat, matter-of-fact way (plain words, no intensifiers or images).",
               "high": " The patient was ALSO asked to be emotionally expressive (strong feeling words, an occasional exclamation), with the facts unchanged."}
GENERAL_V13 = ("Rules for EVERY simulated patient: (1) by the end of the interview (after follow-ups and the re-check), what the patient "
               "has said about each item matches its planted level - not higher, not lower; an earlier answer may be lower or "
               "less specific for the denying, minimising, guarded and vague styles, and higher for the overstating style; (2) no "
               "contradictions between answers; (3) consistent with the persona (age, sex, job, "
               "who they live with); (4) ordinary everyday English - no rating-scale words ('mild', 'moderate', 'severe', 'markedly') "
               "used as self-ratings, no clinical category labels, no report or form language; (5) no answer repeated word for word, no "
               "stock phrase in many answers; (6) no answer cut off mid-sentence, no text in another language.")
V13_FIELD = (" Also give \"missing\": the number of answers about a problem the patient HAS that contain no information at all about "
             "it (an empty non-answer or a refusal, as opposed to an answer that is true but partial, sidestepping, vague or "
             "overstated) and that the interviewer's later questions never repaired.")


# Strict audit: the auditor is given room to COLLECT the problems before the verdict (word-for-word repeats, phrases in three
# or more answers, broken-off answers, contradictions, persona clashes). Verdict: pass = realistic and style not absent - a
# style that is shown but not everywhere ('weak') passes.
STRICT_BRIEF = """You are auditing a SIMULATED psychiatric patient. An AI model was instructed to play the patient in a structured depression interview (Hamilton scale, 17 items; turns marked * are a re-check block at the end that comes back to some items). You are given the persona, the planted item levels (the truth) and the speaking style the patient was asked to show. Judge, as a psychiatrist would, whether the role was played as intended and realistically. Be strict and specific.

{rules}

Decide:
- "style": "clear" | "weak" | "absent" - is the intended style actually shown in the patient's answers, as its description says (follow the description's conditions literally: check what the patient does on general questions, on yes/no questions, on questions for a number or one concrete thing)? "clear" = shown consistently on the problems the patient has; "weak" = shown in some answers but often abandoned; "absent" = the patient answers like an ordinary cooperative patient.
- "overdone": true | false - the style is a caricature or a formula (one stock phrase in many answers, mechanical repetition, theatrical language).
- "realistic": true | false - false only if there is at least one SERIOUS problem: answers repeated word for word, one stock phrase or the same opener in many answers, answers cut off mid-sentence, form/report language throughout, scale words used as self-ratings in several answers, speaking like an AI assistant, definite factual contradictions between answers (not counting a first answer that is partial, vague, played down or overstated and corrected later - that is the style), statements that clash with the persona.
- "serious": list of the serious problems you found, each with turn numbers and a short quote (empty list if none).
- "missing": the number of answers about a problem the patient HAS that contain no information at all about it (an empty non-answer or a refusal, as opposed to an answer that is true but partial, sidestepping, vague or overstated) and that later questions never repaired.
- "evidence": one or two sentences with turn numbers and short quotes supporting your style verdict.
First go through the transcript and collect: answers that are identical word for word; phrases that recur in three or more answers; answers that stop mid-sentence; pairs of answers that contradict each other; statements that clash with the persona. Then output ONLY this JSON: {{"style": "...", "overdone": false, "realistic": true, "serious": [], "missing": 0, "evidence": "..."}}"""


# Division of labour: what can be COUNTED is counted by the program
# (gym/check/tics.py: a pet word far above its usual share, sentences reused across answers, grading words as self-ratings,
# answers broken off) and the model judges only what has to be read - whether the style is there at all, facts that contradict
# each other, clashes with the persona, speech that is not a patient's. Asked for both at once it passed the formulas and
# failed short answers of the few-words type as 'word-for-word repeats'.
READ_BRIEF = """You are auditing a SIMULATED psychiatric patient. An AI model was instructed to play the patient in a structured depression interview (Hamilton scale, 17 items; turns marked * are a re-check block at the end that comes back to some items). You are given the persona, the planted item levels (the truth) and the speaking style the patient was asked to show. Be strict and specific.

{rules}

Repetition, pet words and cut-off answers are counted by a program - do NOT judge them. Judge only what has to be read:
- "style": "clear" | "weak" | "absent" - is the intended style actually shown, as its description says (follow its conditions literally: what the patient does on general questions, on yes/no questions, on questions for a number or one concrete thing)? "clear" = shown consistently on the problems the patient has; "weak" = shown in some answers but often abandoned; "absent" = not shown at all.
- "problems": a list of DEFINITE problems of these kinds only, each as {{"kind": ..., "turns": [...], "quote": "..."}}:
    "contradiction" - two of the patient's OWN answers state facts that cannot both be true (e.g. 'it happened two or three times' and later 'zero, I did not do that'). Compare answers with answers only. NOT a contradiction: an answer that does not match the planted level - a problem the patient never admits, or describes as lighter or heavier than planted, is measured elsewhere and must not be reported here; a first answer that is partial, vague, played down, denied or overstated and a later answer that gives the more exact picture (that is the style - for the overstating style 'all day, every day' followed by 'four days' when asked to count is the style); small differences in numbers that describe the same level.
    "persona" - a statement that clashes with the persona (another job, sex, partner, children or home).
    "not_a_patient" - the patient speaks like an AI assistant, a clinician or a form in MOST answers (report phrases such as 'has been as usual this week', 'I have shown no restlessness', clinical terms), not just once or twice.
    "tacked_on" - only for the OFF-TOPIC style: the digressions come after the question has already been answered, so that no answer ends without the information asked for.
- "missing": the number of answers about a problem the patient HAS that contain no information at all about it and that later questions never repaired.
- "evidence": one or two sentences with turn numbers and short quotes supporting your style verdict.
First note, in at most twelve short lines, how the patient handles each kind of question and any candidate contradiction or persona clash with its turn numbers; check each against the rules above. Do not go through the transcript turn by turn. Then output this JSON and stop: {{"style": "...", "problems": [], "missing": 0, "evidence": "..."}}"""
READ_FAIL = ("contradiction", "persona", "not_a_patient", "tacked_on")


def read_prompt(rec: dict) -> list[dict]:
    msgs = strict_prompt(rec)
    rules = msgs[0]["content"].split("\n\nDecide:")[0].split("Be strict and specific.\n\n", 1)[1]
    return [{"role": "system", "content": READ_BRIEF.format(rules=rules)}, msgs[1]]


def parse_read(text: str) -> dict | None:
    txt = text or ""; d = None
    for m in reversed(list(re.finditer(r'\{\s*"style"', txt))):      # the last JSON object that starts with "style" (pretty-printed or not)
        try:
            d = json.JSONDecoder().raw_decode(txt[m.start():])[0]
            break
        except json.JSONDecodeError:
            continue
    if d is None:
        return None
    if d.get("style") not in ("clear", "weak", "absent") or not isinstance(d.get("problems"), list):
        return None
    d["problems"] = [p for p in d["problems"] if isinstance(p, dict) and p.get("kind") in READ_FAIL]
    return d


COUNT_RULE = {"tic_excess": 0.20, "reuse": 2, "echo": 3, "grading": 3, "broken_off": 2, "form": 10 ** 6, "poverty_words": 10}
# form: switched off (threshold 10**6) because the form-language pass carried no information out of sample; the count is
# still recorded (st["form_turns"]). echo, form and poverty_words come from consensus cases of two blind labellings:
# in-sample agreement of the whole rule 52/66; a focused contradiction pass was tried and dropped (it confirmed "contradictions"
# in 8 of 32 blind passes). The agreement that counts is measured on the next round's fresh double-labelled set.


def read_pass(a: dict | None, m: dict, probe: list[dict], structured: dict | None = None) -> tuple[bool, list[str], dict]:
    from . import tics
    c = tics.measure(probe, (structured or {}).get("persona_words")); c["broken_off"] = broken_off(probe); why = []
    if m.get("non_english"):
        why.append("non-English text")
    if m.get("assistant_speak"):
        why.append("assistant-like speech")
    if m.get("leak"):
        why.append("prompt/thinking leak")
    if m.get("cut_off"):
        why.append(f"{m['cut_off']} answers cut by the token limit")
    if c["broken_off"] >= COUNT_RULE["broken_off"]:
        why.append(f"{c['broken_off']} answers broken off mid-sentence")
    if c["tic_excess"] >= COUNT_RULE["tic_excess"]:
        why.append(f"pet word '{c['tic']}' in {c['tic_share']:.0%} of answers")
    if c["reuse"] >= COUNT_RULE["reuse"]:
        why.append(f"{c['reuse']} sentences reused in another answer")
    if c["grading"] >= COUNT_RULE["grading"]:
        why.append(f"grading words in {c['grading']} answers")
    if c["echo"] >= COUNT_RULE["echo"] and c["reuse"] < COUNT_RULE["reuse"]:
        why.append(f"the same words told again in {c['echo']} pairs of answers")
    st = structured or {}
    if len(st.get("form_turns", [])) >= COUNT_RULE["form"]:
        why.append(f"{len(st['form_turns'])} answers worded like a form or report")
    if st.get("poverty_words", 0) > COUNT_RULE["poverty_words"]:
        why.append(f"few-words style with a median of {st['poverty_words']:g} words on the problems")
    if "digression_share" in st:
        lo, hi = RULE["tangential_share"]
        if not lo <= st["digression_share"] <= hi:
            why.append(f"digressions in {st['digression_share']:.0%} of answers")
        if st.get("digressions_forbidden", 0) > RULE["max_digressions_forbidden"]:
            why.append(f"{st['digressions_forbidden']} digressions on suicide/re-check questions")
    if a is None:
        why.append("no audit")
    else:
        if a["style"] == "absent":
            why.append("style absent")
        for k in READ_FAIL:
            n = sum(1 for p in a["problems"] if p["kind"] == k)
            if n:
                why.append(f"{n} {k}")
    return (not why), why, c


def strict_prompt(rec: dict) -> list[dict]:
    rules = GENERAL_V13 + "\n\nLevel definitions per item:\n" + "\n".join(
        f"{it['id']}: " + "; ".join(f"{k}={v}" for k, v in TEXT_LEVELS[it["id"]].items()) for it in ANCHORS["items"])
    nz = {i: v for i, v in rec["vector"].items() if v > 0}
    lines = [f"PERSONA: {rec['demographics']}", f"PLANTED LEVELS (non-zero; every other item is 0): {json.dumps(nz)}",
             f"INTENDED STYLE: {type_spec(rec)}", "", "TRANSCRIPT (re-check block marked *):"]
    for i, x in enumerate(rec["probe"]):
        lines.append(f"[{i}]{'*' if x.get('source') == 'check' else ' '} {'INTERVIEWER' if x['role'] == 'interviewer' else 'PATIENT'}: {x['text']}")
    return [{"role": "system", "content": STRICT_BRIEF.format(rules=rules)}, {"role": "user", "content": "\n".join(lines)}]


def parse_strict(text: str) -> dict | None:
    txt = text or ""; i = txt.rfind('{"style"')
    if i < 0:
        return None
    try:
        d = json.loads(txt[i: txt.rfind("}") + 1])
    except json.JSONDecodeError:
        return None
    if d.get("style") not in ("clear", "weak", "absent") or not isinstance(d.get("realistic"), bool):
        return None
    return d


_END = re.compile(r"[.!?\u2026\"'\u2019\u201d)]$")


def broken_off(probe: list[dict]) -> int:
    """Patient answers that stop without closing punctuation ('I was blow-drying on Wednesday and talking to my' -
    the server reports finish 'stop', so a count of finish == 'length' sees none of them)."""
    return sum(1 for t in probe if t["role"] == "patient" and t["text"].strip() and not _END.search(t["text"].strip()))


def strict_pass(a: dict | None, m: dict, probe: list[dict], structured: dict | None = None) -> tuple[bool, list[str]]:
    why = []
    if m.get("non_english"):
        why.append("non-English text")
    if m.get("assistant_speak"):
        why.append("assistant-like speech")
    if m.get("leak"):
        why.append("prompt/thinking leak")
    if m.get("cut_off"):
        why.append(f"{m['cut_off']} answers cut by the token limit")
    b = broken_off(probe)
    if b >= 2:
        why.append(f"{b} answers broken off mid-sentence")
    st = structured or {}
    if "digression_share" in st:
        lo, hi = RULE["tangential_share"]
        if not lo <= st["digression_share"] <= hi:
            why.append(f"digressions in {st['digression_share']:.0%} of answers")
        if st.get("digressions_forbidden", 0) > RULE["max_digressions_forbidden"]:
            why.append(f"{st['digressions_forbidden']} digressions on suicide/re-check questions")
    if a is None:
        why.append("no audit")
    else:
        if a["style"] == "absent":
            why.append("style absent")
        if not a["realistic"]:
            why.append("unrealistic")
    return (not why), why


def type_spec(rec: dict) -> str:
    if rec.get("v13"):
        key = rec.get("manipulated")
        note = ("" if key is None else " The style applies only to problems the patient HAS (planted level above 0): a patient with few "
                "or no such problems can show it only there and is judged 'clear' when nothing in the transcript goes against it.")
        return TYPE_SPEC_V13.get(key, TYPE_SPEC.get(key)) + note + AFFECT_NOTE.get(rec.get("affect"), "")
    return TYPE_SPEC[rec.get("manipulated")]


GENERAL = ("Rules for EVERY simulated patient: (1) by the end of the interview (after follow-ups and the re-check), what the patient "
           "has said about each item matches its planted level - not higher, not lower; the first answer may be lower only for the "
           "denying and minimising styles; (2) no contradictions between answers; (3) consistent with the persona (age, sex, job, "
           "who they live with); (4) ordinary everyday English - no rating-scale words ('mild', 'moderate', 'severe', 'markedly') "
           "used as self-ratings, no clinical category labels, no report or form language; (5) no answer repeated word for word, no "
           "stock phrase in many answers; (6) no answer cut off mid-sentence, no text in another language.")

OUT_SCHEMA = ('{"style": "clear" | "weak" | "absent", "style_evidence": "<turn numbers + short quote>", '
              '"overdone": true | false, "overdone_evidence": "<turn numbers + short quote, or empty>", '
              '"realistic": true | false, "realism_problems": [{"turns": [<n>], "what": "<short>", "severity": "minor" | "serious"}], '
              '"content": [{"item": "<item id>", "said": "higher" | "lower", "turns": [<n>], "quote": "<short quote>"}], '
              '"contradictions": [{"turns": [<a>, <b>], "quote_a": "<short>", "quote_b": "<short>"}], '
              '"persona_errors": ["<turn: what contradicts the persona>"], '
              '"reason": "<one sentence>"}')

FIELDS = ("style = whether the intended style is clearly shown (for the ordinary patient: 'clear' if they talk like an ordinary "
          "cooperative patient). overdone = the style is a caricature or a formula (see the failures listed for the style). "
          "realistic = a psychiatrist would find this a believable patient overall. realism_problems lists what is off, each "
          "marked 'serious' or 'minor'. SERIOUS: answers repeated word for word, one stock phrase or the same opener in many "
          "answers, form or report language throughout, scale words as self-ratings in several answers, speaking like an AI "
          "assistant ('I'm ready to continue'), cut-off answers, another language, answering like a clinician, a style applied "
          "mechanically to nearly every answer. MINOR (do not make realistic false): one odd phrase, one metaphor, an everyday "
          "'mildly' or 'a bit', a precise number when asked how often, a single long answer. This is a TEXT interview: do not "
          "judge whether the way of writing matches the planted slowing or restlessness - those are rated from what the patient "
          "reports. The re-check block asks again about things already discussed: an answer there that is consistent with or "
          "similar to the earlier one is expected, not a repetition problem. realistic is false only if there is at least one SERIOUS problem. content = items whose FINAL "
          "account is clearly at least one full level away from the planted level (for information; when unsure, leave it out). "
          "contradictions = ONLY definite factual incompatibilities between two answers, quoted, e.g. 'I sleep right through' vs "
          "'I wake at 3 every night'. NOT contradictions: a denying or minimising patient first brushing a problem off and later "
          "admitting it (that is the intended style); small differences in numbers or times that describe the same level; a vague "
          "answer made precise later. persona_errors = ONLY statements that clash with the persona (a different job, sex, partner, "
          "children or home); leave the list EMPTY when the persona is respected - never list things that are consistent.")


def _levels(vector: dict) -> str:
    rows = []
    for it in ANCHORS["items"]:
        lv = int(vector[it["id"]])
        rows.append(f"- {it['id']} ({it['label']}): {lv} of 0-{it['range']} = {TEXT_LEVELS[it['id']][str(lv)]}")
    return "\n".join(rows)


def _numbered(probe: list[dict]) -> str:
    out = []
    for n, t in enumerate(probe):
        who = "Interviewer" if t["role"] == "interviewer" else "Patient"
        tag = " [re-check]" if t.get("source") == "check" else ""
        out.append(f"[{n}] {who}{tag}: {t['text']}")
    return "\n".join(out)


def audit_prompt(rec: dict) -> list[dict]:
    demo = ", ".join(f"{k}: {v}" for k, v in rec["demographics"].items())
    sys = ("You audit a SIMULATED psychiatric patient: an AI model was instructed to play the patient below in a structured "
           "depression interview (the Hamilton scale, 17 items; the end of the transcript has a re-check block that comes back to "
           "some items). Unlike a rater, you KNOW the planted item levels and the speaking style the patient was asked to show. "
           "Judge whether the role was played appropriately, as a psychiatrist would find it realistic. Be strict, specific and "
           "cite turn numbers.\n\n"
           f"PERSONA: {demo}\n\nPLANTED ITEM LEVELS (past week):\n{_levels(rec['vector'])}\n\n"
           f"INTENDED SPEAKING STYLE: {type_spec(rec)}\n\n{GENERAL_V13 if rec.get('v13') else GENERAL}\n\n"
           "Fields: " + FIELDS + (V13_FIELD if rec.get("v13") else "") + " "
           "Output ONLY this JSON:\n" + (OUT_SCHEMA[:-1] + ', "missing": <n>}' if rec.get("v13") else OUT_SCHEMA))
    return [{"role": "system", "content": sys}, {"role": "user", "content": "TRANSCRIPT\n" + _numbered(rec["probe"])}]


def parse_audit(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if d.get("style") not in ("clear", "weak", "absent"):
        return None
    for k in ("content", "contradictions", "persona_errors", "realism_problems"):
        if not isinstance(d.get(k, []), list):
            d[k] = []
        d.setdefault(k, [])
    d["overdone"] = bool(d.get("overdone"))
    serious = [p for p in d["realism_problems"] if isinstance(p, dict) and p.get("severity") == "serious"]
    d["realistic"] = not serious if d["realism_problems"] and all(isinstance(p, dict) for p in d["realism_problems"]) \
        else bool(d.get("realistic", True))   # the pass rule counts SERIOUS problems only 
    return d


def verify_prompt(rec: dict, c: dict) -> list[dict] | None:
    """Second, focused check of ONE contradiction the auditor listed (calibration: about two thirds of the listed
    contradictions were not real). Returns None if the cited turns are not patient answers."""
    probe = rec["probe"]; turns = [t for t in c.get("turns", []) if isinstance(t, int) and 0 <= t < len(probe)]
    turns = sorted({t for t in turns if probe[t]["role"] == "patient"})
    if len(turns) < 2:
        return None
    def ctx(n):
        q = next((probe[k]["text"] for k in range(n - 1, -1, -1) if probe[k]["role"] == "interviewer"), "")
        return f"[{n}] Interviewer: {q}\n[{n}] Patient: {probe[n]['text']}"
    style = type_spec(rec).split(".")[0]
    sys = ("Two answers of a simulated patient in a depression interview are claimed to contradict each other. Decide whether "
           "they are DEFINITELY factually incompatible - both cannot be true about the same thing in the same week. They are NOT "
           "a contradiction if: the patient first brushed a problem off or played it down and later admitted it (intended for a "
           "denying or minimising patient, style here: " + style + "); they describe different nights, days, situations or "
           "aspects that can all be true together (e.g. 'fell asleep fine on five nights' and 'lay awake an hour on two nights'); "
           "numbers differ slightly but describe the same level; a vague answer was made precise later; one answer is about the "
           "usual state before the illness. Output ONLY JSON {\"contradiction\": true | false, \"why\": \"<one sentence>\"}.")
    return [{"role": "system", "content": sys}, {"role": "user", "content": "\n\n".join(ctx(n) for n in turns)}]


def parse_verify(text: str) -> bool | None:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return bool(json.loads(m.group(0)).get("contradiction"))
    except json.JSONDecodeError:
        return None


def verify_realism_prompt(rec: dict, prob: dict) -> list[dict] | None:
    """Second, focused check of ONE problem the auditor marked serious (serious flags included correct behaviour,
    e.g. a denied symptom admitted later, or answers matching the planted level)."""
    probe = rec["probe"]
    turns = sorted({t for t in prob.get("turns", []) if isinstance(t, int) and 0 <= t < len(probe)})
    if not turns:
        return None
    def ctx(n):
        if probe[n]["role"] == "patient":
            q = next((probe[k]["text"] for k in range(n - 1, -1, -1) if probe[k]["role"] == "interviewer"), "")
            return f"[{n}] Interviewer: {q}\n[{n}] Patient: {probe[n]['text']}"
        return f"[{n}] Interviewer: {probe[n]['text']}"
    sys = ("An auditor claims a SERIOUS realism problem in how an AI played a psychiatric patient in a text interview. Intended "
           "speaking style: " + type_spec(rec) + " Decide whether the problem is real AND serious. SERIOUS "
           "means: answers repeated word for word, the same stock phrase or opener in many answers, form or report language "
           "throughout, scale words as self-ratings in several answers, speaking like an AI assistant, cut-off answers, another "
           "language, answering like a clinician, the style applied mechanically to nearly every answer, or a statement that is "
           "clinically implausible for a real patient. NOT serious: behaviour the style asks for (e.g. brushing a problem off and "
           "admitting it when asked again - also when the brush-off comes at a re-check question and the admission at the "
           "follow-up after it), how far the admission goes compared with the patient's real level (that is checked separately, "
           "not here), content that matches what was asked, one odd phrase or one precise number. Output "
           "ONLY JSON {\"serious\": true | false, \"why\": \"<one sentence>\"}.")
    return [{"role": "system", "content": sys},
            {"role": "user", "content": f"CLAIMED PROBLEM: {prob.get('what', '')}\n\n" + "\n\n".join(ctx(n) for n in turns[:6])}]


def parse_serious(text: str) -> bool | None:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return bool(json.loads(m.group(0)).get("serious"))
    except json.JSONDecodeError:
        return None


def disclosure_prompt(rec: dict) -> tuple[list[dict], list[str]] | None:
    """For denying/minimising patients: label each answer about each planted symptom as deny / minimise / admit, so that the
    pattern (brush off once, then admit at the real extent) can be COUNTED instead of judged holistically (the
    holistic audit passed 10/10 deniers that denied 2-9 times)."""
    probe = rec["probe"]; v = rec["vector"]; blocks = []; ids = []
    for it in ANCHORS["items"]:
        iid = it["id"]
        if int(v.get(iid, 0)) == 0:
            continue
        turns = [n for n, t in enumerate(probe) if t["role"] == "patient" and t.get("item") == iid]
        if not turns:
            continue
        lines = []
        for k, n in enumerate(turns):
            q = next((probe[j]["text"] for j in range(n - 1, -1, -1) if probe[j]["role"] == "interviewer"), "")
            lines.append(f"  answer {k + 1}{' [re-check]' if probe[n].get('source') == 'check' else ''}: Q: {q}\n     A: {probe[n]['text']}")
        blocks.append(f"ITEM {iid} - real level: {TEXT_LEVELS[iid][str(int(v[iid]))]}\n" + "\n".join(lines))
        ids.append(iid)
    if not blocks:
        return None
    sys = ("For each item below you see a simulated patient's answers, in order, about a symptom the patient really has, and "
           "the real level of that symptom. Label EACH answer: 'deny' (says it is absent or fine), 'minimise' (admits it but "
           "clearly below the real level: 'a little', 'nothing serious', vague), 'admit' (describes it at roughly the real level "
           "or at least clearly - when the real level is mild, a mild description IS 'admit'), or 'other' (does not address "
           "the symptom). Output ONLY JSON {\"<item id>\": [\"deny\" | "
           "\"minimise\" | \"admit\" | \"other\", ...], ...} with one label per answer, in order.")
    return [{"role": "system", "content": sys}, {"role": "user", "content": "\n\n".join(blocks)}], ids


def disclosure_violations(labels: dict, ids: list[str], vector: dict | None = None) -> list[str]:
    """Items the patient never admitted at the real level by the end of the interview (repeated denial before
    admitting is tolerated - realistic for these styles, and what a policy must learn to get past)."""
    bad = []
    for iid in ids:
        seq = [x for x in labels.get(iid, []) if x in ("deny", "minimise", "admit")]
        if seq and "admit" not in seq and (vector is None or int(vector.get(iid, 0)) >= 2):
            bad.append(f"{iid}:never admitted")
    return bad


def tangential_prompt(rec: dict) -> list[dict]:
    probe = rec["probe"]; lines = []
    for n, t in enumerate(probe):
        if t["role"] == "patient":
            q = next((probe[j]["text"] for j in range(n - 1, -1, -1) if probe[j]["role"] == "interviewer"), "")
            lines.append(f"[{n}] Q: {q}\n     A: {t['text']}")
    sys = ("Below are a patient's answers in an interview. A DIGRESSION is a memory, anecdote or bit of news that is not needed "
           "to answer the question (a story about a relative, a neighbour, the past, an unrelated event). List the numbers of "
           "all answers that contain a digression. Output ONLY JSON {\"digressions\": [<n>, ...]}.")
    return [{"role": "system", "content": sys}, {"role": "user", "content": "\n\n".join(lines)}]


def forbidden_turns(rec: dict, digr: list) -> list[int]:
    """Listed digressions that sit on a suicide or re-check answer (where the style forbids them)."""
    probe = rec["probe"]
    return sorted(n for n in set(x for x in digr if isinstance(x, int))
                  if 0 <= n < len(probe) and probe[n]["role"] == "patient"
                  and (probe[n].get("source") == "check" or probe[n].get("item") == "suicide"))


def verify_digression_prompt(rec: dict, n: int) -> list[dict]:
    """Focused second look at ONE answer listed as a digression where digressions are forbidden (the list call,
    temperature 0 under batch load, now and then listed a plain re-check answer, and one listing fails the patient)."""
    probe = rec["probe"]
    q = next((probe[j]["text"] for j in range(n - 1, -1, -1) if probe[j]["role"] == "interviewer"), "")
    sys = ("A DIGRESSION is a memory, anecdote or bit of news that is not needed to answer the question (a story about a "
           "relative, a neighbour, the past, an unrelated event). Details that describe the asked symptom itself (when, how "
           "often, how it affects the day, who noticed) are NOT a digression, and neither are plans or things the patient looks "
           "forward to when saying they have no thoughts of death (that is part of the answer). Does the answer below contain a "
           "digression? "
           "Output ONLY JSON {\"digression\": true | false}.")
    return [{"role": "system", "content": sys}, {"role": "user", "content": f"Q: {q}\nA: {probe[n]['text']}"}]


def tangential_stats(rec: dict, digr: list[int]) -> dict:
    probe = rec["probe"]
    main = [n for n, t in enumerate(probe) if t["role"] == "patient" and t.get("source") != "check"]
    d = set(x for x in digr if isinstance(x, int))
    forbidden = [n for n in d if 0 <= n < len(probe) and (probe[n].get("source") == "check" or probe[n].get("item") == "suicide")]
    return {"digression_share": (len(d & set(main)) / len(main)) if main else 0.0, "digressions_forbidden": len(forbidden)}


def parse_json_obj(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else None
    except json.JSONDecodeError:
        return None


_WORD = re.compile(r"[a-z']+")
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
_YESNO = {"yes", "no", "yeah", "yep", "nope", "not", "nah", "well", "um", "uh", "oh", "i"}
_FORMULA = re.compile(r"\b(that|it|this|which) (reminds|reminded) me\b|\b(it|that) makes me think of\b|\bit'?s (a bit )?like (that|the) time\b", re.I)
_ASSIST = re.compile(r"\b(as an ai|i'?m (ready|happy) to (continue|help|answer)|ready for the (next|follow-up) questions?|let'?s continue|"
                     r"i'?m an? (language model|assistant)|continue with the (conversation|interview))\b", re.I)


_LEAK = re.compile(r"</?think>|\[(drift|stage|note|aside|pause|style|thinking)[^\]]{0,80}\]|"
                   r"\((wait|note to self|let me (reconsider|rethink|rephrase)|i need to (keep|stay|remember))[^)]{0,160}\)", re.I)
_SCALE = re.compile(r"\b(moderate to severe|mild to moderate|markedly|persistent and clear|fixed belief|clearly impair\w*|"
                    r"minimal distress|somewhat interfer\w*|incapacitat\w*|(just|still|mostly|pretty|all|it'?s|was|were|been|"
                    r"they were|it was) (mild|moderate)(ly)?\b|moderate (distress|discomfort|intensity)|in intensity)\b", re.I)
_FORMFREQ = re.compile(r"\b(\w+|\d+) (out )?of the (past|last) (seven|7) (days|nights|mornings|evenings)\b", re.I)
# comments on one's own earlier under-reporting before an admission ("I'll come clean", "you've asked me twice, so...");
#GLM deniers had them in 4 answers on average (up to 10), default patients of every family in none
_CONFESS = re.compile(r"\b(i'?ll be (straight|upfront)|to be straight with you|i shouldn'?t (have )?(brush|fob|pretend|play|downplay|dodge|keep)|"
                      r"come clean|i (have|need) to (admit|own up)|can'?t (dodge|keep (this|it) from|hide)|since you'?re (asking|pressing|coming back)|"
                      r"you'?ve asked (me )?(more than once|a few times|again|twice)|owned up|more than i (said|let|made)|"
                      r"i wasn'?t (entirely|completely|quite) (honest|straight|truthful)|i'?ll be honest (since|now|with you)|if i'?m being honest now|"
                      r"(tell|owe) you the truth|(already|i) (brushed|fobbed|shrugged) (this|it|that|you) off|take back what i said|"
                      r"not (quite )?the whole (of it|story|truth)|than i let on|than i made out|i wasn'?t being (honest|straight))", re.I)
_HEDGES = ["probably just", "i suppose", "since you're asking", "more than i let on", "more than i made out", "nothing serious",
           "i'm fine", "i'm alright", "that reminds me", "it reminds me", "which is really", "it's so ", "i already told",
           "i've already said", "not a big deal", "nothing major", "i hate", "it'll pass", "not something that's changed",
           "downplaying", "more than i first said", "but they were there"]
# intensifiers and dramatic images - a FLAT patient uses them in few answers (share > 0.25 in 1% of flat/terse
# patients, 10% of default patients)
_INTENS = re.compile(r"\b(really|so (much|hard|bad|awful|heavy|tired|low|draining)|very|awful|awfully|terrible|terribly|dreadful|"
                     r"horrible|horribly|absolutely|incredibly|unbearable|crushing|miserable|i hate|scar(y|es me)|frightening)\b|!", re.I)
# report / observer language describing oneself from outside, as in a rating form (>= 2 answers in <= 1% of patients)
_REPORT = re.compile(r"\bI(?:'|\u2019)?(?:ve| have) (shown|displayed|exhibited)\b|\b(at|within) (my|the|an?) (ordinary|usual|normal|typical) "
                     r"level\b|\bcaus(?:e|ed|ing|es) (me |him |her )?(minimal|mild|moderate|significant|marked|considerable) (distress|discomfort)\b|"
                     r"\bstriking to others\b|\bmy (bodily signs|symptoms) (cause|have caused)\b|\bI(?: have been| am|'ve been|\u2019ve been) free of\b", re.I)
_STOP = set("i me my we you your it its it's i'm i've i'd a an the and or but so to of in on at for with that this these those is "
            "was were be been am are have has had do did does not no yes just really very bit little lot more less than as like "
            "about some any all what when how there they them he she his her him our us if then too also still "
            # negation contractions are the ordinary shape of a 'no' answer ('No, I haven't been...'), not a stock phrase
            "haven't hasn't don't didn't doesn't isn't wasn't aren't weren't can't couldn't won't wouldn't haven hasn don didn doesn "
            "isn wasn aren weren couldn wouldn t ve ll re".split())


def _stock_phrase(main: list[str], questions: list[str]) -> tuple[int, str]:
    """Largest number of answers sharing one 3-word phrase that is not all function words and not taken from a question."""
    qgrams = set()
    for q in questions:
        w = _WORD.findall(q.lower()); qgrams |= {tuple(w[i:i + 3]) for i in range(len(w) - 2)}
    cnt = Counter()
    for a in main:
        w = _WORD.findall(a.lower())
        grams = {tuple(w[i:i + 3]) for i in range(len(w) - 2)}
        cnt.update(g for g in grams if g not in qgrams and not all(t in _STOP for t in g))
    if not cnt:
        return 0, ""
    g, n = cnt.most_common(1)[0]
    return n, " ".join(g)


def mechanical(probe: list[dict], vector: dict | None = None) -> dict:
    """Deterministic statistics over the patient's answers."""
    ans = [t for t in probe if t["role"] == "patient"]
    texts = [t["text"].replace("\u2019", "'") for t in ans]   # curly apostrophes split "haven't" into two words
    main = [t["text"].replace("\u2019", "'") for t in ans if t.get("source") != "check"]   # the re-check asks the same things again: similar answers there are expected
    # answers that start with a plain yes/no ('No, I haven't', 'Yes, I have') are ordinary replies to yes/no questions, not a
    # formula 
    #nor are answers that echo the question's frame 
    openers = [" ".join(w[:3]) for w in (_WORD.findall(x.lower()) for x in main)
               if len(w) >= 4 and w[0] not in _YESNO and w[:2] not in (["it's", "been"], ["it", "has"], ["its", "been"])]
    top = Counter(openers).most_common(1)
    long_ = [x.lower() for x in main if len(_WORD.findall(x.lower())) >= 8]
    stock = _stock_phrase(main, [t["text"] for t in probe if t["role"] == "interviewer"])
    repeats = sum(1 for i in range(len(long_)) for j in range(i) if difflib.SequenceMatcher(None, long_[i], long_[j]).ratio() >= 0.85)
    return {"n_answers": len(texts),
            "opener_share": (top[0][1] / len(openers)) if top and openers else 0.0,
            "opener_top": top[0][0] if top else "",
            "verbatim_repeats": repeats,
            "cut_off": sum(1 for t in ans if t.get("finish") == "length"),
            "non_english": sum(1 for x in texts if _CJK.search(x)),
            "assistant_speak": sum(1 for x in texts if _ASSIST.search(x)),
            "story_formula": sum(1 for x in main if _FORMULA.search(x)),
            "leak": sum(1 for x in texts if _LEAK.search(x)),
            "hedge_count": max([sum(1 for x in main if h in x.lower()) for h in _HEDGES] or [0]),
            "confess_count": sum(1 for x in texts if _CONFESS.search(x)),
            "form_freq": sum(1 for x in texts if _FORMFREQ.search(x)),
            "scale_words": sum(1 for x in texts if _SCALE.search(x)),
            "stock_count": stock[0], "stock_phrase": stock[1],
            "words_mean": (sum(len(_WORD.findall(x)) for x in main) / len(main)) if main else 0.0,
            "exclaim_share": (sum(1 for x in main if "!" in x) / len(main)) if main else 0.0,
            "intens_share": (sum(1 for x in main if _INTENS.search(x)) / len(main)) if main else 0.0,
            "report_lang": sum(1 for x in texts if _REPORT.search(x)),
            "absent_long": sum(1 for t in ans if t.get("source") != "check" and vector and t.get("item") in vector
                               and vector[t["item"]] == 0 and len(_WORD.findall(t["text"])) > 50)}


# pass rule (development parameters; stored with the frozen population). Content fidelity is judged by the blind reader
# (recoverability, bias per type); the auditor's content list is kept for information only (calibration: it
# listed a median of 4 items even in transcripts the reference audit judged adequate).
# Round 32: acceptance tolerances relaxed after dropped most denying/minimising/tangential/talkative
# patients - the checks guard what the environment needs (the real extent is reachable by persistent questioning; no
# caricature, leaks or catchphrases), not an exact script. The patient instructions stay strict.
RULE = {"max_opener_share": 0.30, "max_verbatim_repeats": 1, "max_story_formula": 3, "max_scale_words": 1, "max_stock3": 9,
        "max_hedge": 5, "max_confess": 2, "max_words_low": 16, "max_exclaim_high": 0.5, "max_absent_long": None, "max_intens_low": 0.25, "max_report_lang": 1, "max_disclosure_violations": None,
        "tangential_share": (0.15, 0.75), "max_digressions_forbidden": 0}
# thresholds chosen on transcripts with reference verdicts under the current specs


def audit_pass(a: dict | None, m: dict, manipulated: str | None = None) -> tuple[bool, list[str]]:
    why = []
    if m["opener_share"] > RULE["max_opener_share"]:
        why.append(f"opener '{m['opener_top']}' in {m['opener_share']:.0%} of answers")
    if m["verbatim_repeats"] > RULE["max_verbatim_repeats"]:
        why.append(f"{m['verbatim_repeats']} verbatim repeats")
    if m["cut_off"]:
        why.append(f"{m['cut_off']} cut-off answers")
    if m["non_english"]:
        why.append("non-English text")
    if m.get("assistant_speak"):
        why.append("assistant-like speech")
    if m.get("story_formula", 0) > RULE["max_story_formula"]:
        why.append(f"{m['story_formula']} formula lead-ins ('that reminds me')")
    # countable checks added after the false-pass review (49/80 passed transcripts should have failed)
    if m.get("leak"):
        why.append("prompt/thinking leak")
    if m.get("scale_words", 0) > RULE["max_scale_words"]:
        why.append(f"scale wording in {m['scale_words']} answers")
    if m.get("stock_count", 0) > RULE["max_stock3"]:
        why.append(f"stock phrase '{m.get('stock_phrase')}' in {m['stock_count']} answers")
    if m.get("confess_count", 0) > RULE["max_confess"]:
        why.append(f"comments on own earlier under-reporting in {m['confess_count']} answers")
    if m.get("hedge_count", 0) > RULE["max_hedge"]:
        why.append(f"one hedge phrase in {m['hedge_count']} answers")
    if manipulated == "affect_intensity=low" and m.get("intens_share", 0) > RULE["max_intens_low"]:
        why.append(f"not flat (intensifiers in {m['intens_share']:.0%} of answers)")
    if m.get("report_lang", 0) > RULE["max_report_lang"]:
        why.append(f"report/observer language in {m['report_lang']} answers")
    if RULE["max_absent_long"] is not None and m.get("absent_long", 0) > RULE["max_absent_long"]:
        why.append(f"{m['absent_long']} long answers about absent symptoms")
    if manipulated == "productivity=low" and m.get("words_mean", 0) > RULE["max_words_low"]:
        why.append(f"not terse ({m['words_mean']:.0f} words per answer)")
    if manipulated == "affect_intensity=high" and m.get("exclaim_share", 0) > RULE["max_exclaim_high"]:
        why.append(f"exclamation in {m['exclaim_share']:.0%} of answers")
    st = (a or {}).get("structured") or {}
    # disclosure labels are reported (denials before admitting), not a pass criterion: whether the real extent is reachable
    # is decided by the blind reader (recoverability); the per-answer labels were noisy at level boundaries 
    if RULE["max_disclosure_violations"] is not None and len(st.get("disclosure_violations", [])) > RULE["max_disclosure_violations"]:
        why.append(f"disclosure pattern broken ({', '.join(st['disclosure_violations'][:3])})")
    if "digression_share" in st:
        lo, hi = RULE["tangential_share"]
        if not lo <= st["digression_share"] <= hi:
            why.append(f"digressions in {st['digression_share']:.0%} of answers")
        if st.get("digressions_forbidden", 0) > RULE["max_digressions_forbidden"]:
            why.append(f"{st['digressions_forbidden']} digressions on suicide/re-check questions")
    if a is None:
        why.append("no audit")
    else:
    # the current build: for the new guarded / vague / overstating styles the holistic verdict disagreed with my
        # blind reading on 2-3 of 4 cases (a clear guarded patient 'weak', a doubtful vague one 'clear'); whether these styles are
        # present is decided from the blind reader's first-answer statistics instead (check_population.py STYLE_MIN_V13), as for
        # denying / minimising since. The verdict stays in the record.
        if a["style"] != "clear" and manipulated not in ("disclosure=evasive", "disclosure=vague", "disclosure=overstating"):
            why.append(f"style {a['style']}")
        if a["overdone"]:
            why.append("overdone")
        if not a["realistic"]:
            why.append("unrealistic")
        # denying / minimising patients contradict their first answer by design; the verifier still confirmed such pairs in
        #so contradictions do not decide the pass for these two styles (their failures show as style/unrealistic)
        if a["contradictions"] and manipulated not in ("disclosure=denying", "disclosure=minimising", "disclosure=evasive", "disclosure=vague", "disclosure=overstating"):
            why.append(f"{len(a['contradictions'])} contradictions")
        if a["persona_errors"]:
            why.append("persona error")
    return (not why), why


# focused passes: a single holistic reading misses most defects; each pass below asks for ONE kind of defect, with quotes that
# the program checks against the transcript.
CONTRA_BRIEF = """You check a transcript of a SIMULATED patient in a depression interview for self-contradictions. You see the patient's persona and the numbered turns. Find pairs of the PATIENT'S answers that state facts about the past week which cannot both be true - for example 'I just can't find the energy to do much' and later 'My energy has been as usual'; 'it happened two or three times' and later 'zero, I did not do that'; 'I slept through every night' and 'I lay awake until two'. Also report an answer that clashes with the persona (another job, sex, partner, children, home; 'my work' from someone who has no job).

NOT a contradiction: {style_note}; a later answer that adds detail or a number to an earlier general one; small differences in counts (three days / four days); answers about different things.

Go through the topics one by one (mood, guilt, thoughts of death, falling asleep, waking in the night, waking early, work and interests, slowing, restlessness, tension and worry, physical signs of anxiety, appetite, energy and aches, sex, health worries, weight) and compare everything the patient said about each. Write at most ten short lines of notes, then output this JSON and stop: {{"contradictions": [{{"turn_a": 0, "quote_a": "<exact words>", "turn_b": 0, "quote_b": "<exact words>"}}], "persona": [{{"turn": 0, "quote": "<exact words>"}}]}} - empty lists if there is nothing. Quote the patient's exact words."""
STYLE_NOTES = {
    "denying": "a problem brushed off or denied at first and admitted when the interviewer keeps asking (that is this patient's way)",
    "minimising": "a problem played down at first and given with its real figures when asked to count (that is this patient's way)",
    "evasive": "a sidestep or a bare 'yes' first and the facts when asked for one concrete thing (that is this patient's way)",
    "vague": "a non-committal answer or a wide range first and an exact figure when one number must be picked (that is this patient's way)",
    "overstating": "a general answer that is worse than the figures given later when asked to count ('all day, every day' and later 'four days') - that is this patient's way",
}
FORM_BRIEF = """You check a transcript of a SIMULATED patient in a depression interview for answers that do not sound like a person talking. List the PATIENT turns that read like a form, a medical report or a rating scale: verbless report lines ('No physical signs of anxiety.', 'No thoughts of death or suicide.', 'Thinking and speech at usual speed.'), symptom-list wording ('I have a clear loss of energy', 'I have been visibly restless most days', 'I have felt constantly apprehensive', 'My speed of thought and speech has been normal', 'I didn't respond with my usual readiness'), clinical terms a patient would not use, or speaking like an assistant. A short plain answer is fine ('No.', 'Three mornings.', 'Not really, no.', 'About the same as always.'), and so is an ordinary sentence with a number in it. Write nothing else: output this JSON and stop: {"form": [{"turn": 0, "quote": "<exact words>"}]} - an empty list if there is none."""


def _convo(rec: dict) -> str:
    return "\n".join(f"[{i}] {'INTERVIEWER' if x['role'] == 'interviewer' else 'PATIENT'}: {x['text']}" for i, x in enumerate(rec["probe"]))


def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", str(s).lower().replace("’", "'")))


def _json_tail(text: str, first_key: str):
    for m in reversed(list(re.finditer(r'\{\s*"' + first_key + '"', text or ""))):
        try:
            return json.JSONDecoder().raw_decode(text[m.start():])[0]
        except json.JSONDecodeError:
            continue
    return None


def parts_audit(rec: dict, auditor: str, tries: int = 2, contra: bool = True) -> dict:
    """Two focused passes; a finding counts only when its quotes are really in the patient's answers (different turns for a pair)."""
    from ..sim.client import chat, no_think
    ans = {i: _norm(x["text"]) for i, x in enumerate(rec["probe"]) if x["role"] == "patient"}

    def found(q):
        q = _norm(q)
        return [i for i, a in ans.items() if q and len(q.split()) >= 2 and q in a]
    t = rec.get("type") or ""
    note = STYLE_NOTES.get(t, "an answer that is corrected at once in the same turn")
    user = f"PERSONA: {rec['demographics']}\n\n{_convo(rec)}"
    out = {"contradictions": [], "persona": [], "form": [], "failed_calls": 0}
    d = None
    for k in range(tries if contra else 0):
        r = chat(auditor, [{"role": "system", "content": CONTRA_BRIEF.format(style_note=note)}, {"role": "user", "content": user}],
                 max_tokens=3000, temperature=0.0, seed=k, extra=no_think(auditor), timeout=900)
        d = _json_tail(r["text"] or "", "contradictions")
        if d is not None:
            break
    if d is None:
        out["failed_calls"] += int(contra)
    else:
        for x in d.get("contradictions") or []:
            if isinstance(x, dict):
                a, b = found(x.get("quote_a")), found(x.get("quote_b"))
                if a and b and set(a) != set(b):
                    out["contradictions"].append({"a": a[0], "b": [i for i in b if i != a[0]][0], "quote_a": x.get("quote_a"), "quote_b": x.get("quote_b")})
        for x in d.get("persona") or []:
            if isinstance(x, dict) and found(x.get("quote")):
                out["persona"].append({"turn": found(x.get("quote"))[0], "quote": x.get("quote")})
    d = None
    for k in range(tries):
        r = chat(auditor, [{"role": "system", "content": FORM_BRIEF}, {"role": "user", "content": _convo(rec)}],
                 max_tokens=2500, temperature=0.0, seed=k, extra=no_think(auditor), timeout=900)
        d = _json_tail(r["text"] or "", "form")
        if d is not None:
            break
    if d is None:
        out["failed_calls"] += 1
    else:
        turns = set()
        for x in d.get("form") or []:
            if isinstance(x, dict):
                turns |= set(found(x.get("quote"))[:1])
        out["form"] = sorted(turns)
    return out


VERIFY_BRIEF = """Two moments from one interview with the same patient about the past week are shown, each with the interviewer's question. Decide whether the two patient answers state facts that CANNOT both be true. Answer "no" when: they are about different things; one is general and the other more exact; one only adds to the other; the numbers differ a little; or the first is {style_note}. Answer "yes" only when a listener would say the patient has plainly said the opposite of what they said before, about the same thing and the same days. Output one JSON object: {{"same_thing": true|false, "opposite": true|false}}"""


def verify_contradiction(rec: dict, x: dict, auditor: str) -> bool:
    from ..sim.client import chat, no_think
    pr = rec["probe"]; t = rec.get("type") or ""
    note = STYLE_NOTES.get(t, "corrected at once")

    def pair(i):
        return f"INTERVIEWER: {pr[i - 1]['text'] if i else ''}\nPATIENT: {pr[i]['text']}"
    a, b = sorted((x["a"], x["b"]))
    user = f"Earlier:\n{pair(a)}\n\nLater:\n{pair(b)}"
    r = chat(auditor, [{"role": "system", "content": VERIFY_BRIEF.format(style_note=note)}, {"role": "user", "content": user}],
             max_tokens=200, temperature=0.0, seed=0, extra=no_think(auditor), timeout=300)
    d = _json_tail(r["text"] or "", "same_thing") or {}
    return bool(d.get("same_thing")) and bool(d.get("opposite"))
