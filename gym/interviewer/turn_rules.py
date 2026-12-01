"""Admissible interviewer turns (option C: the environment itself rules out 'one question for
everything'). A turn is rejected if it is longer than MAX_WORDS or touches more than MAX_AREAS symptom areas. The trained
policy's environment applies it to every turn; the all-in-one extraction CHECK deliberately bypasses it.

    ok, why = validate_turn(text)
"""
from __future__ import annotations

import os
import re

MAX_WORDS = int(os.environ.get("GYM_MAX_WORDS", "60"))
MAX_AREAS = 3
# One entry per symptom area (HAMD-17 items grouped as a clinician would ask about them); word stems, lower case.
AREAS = {
    "mood": ["mood", "depress", "down", "sad", "hopeless", "low spirit", "tearful", "cry", "feeling low", "felt low", "empty"],
    "guilt": ["guilt", "blam", "fault", "punish", "let others down", "let people down", "putting yourself down"],
    "suicide": ["suicid", "better off dead", "worth living", "death", "dying", "kill", "hurt yourself", "wish you were dead", "rather not be here"],
    "sleep": ["sleep", "asleep", "insomnia", "wake", "waking", "awake", "in the night"],
    "work_interest": ["work", "job", "interest", "hobb", "activit", "enjoy", "look forward"],
    "psychomotor": ["slow", "restless", "fidget", "sit still", "concentrat", "focus"],
    "anxiety": ["anxi", "worr", "tense", "tension", "nervous", "irritab", "argumentative", "impatient"],
    "somatic_anxiety": ["palpitat", "heart", "stomach", "indigestion", "sweat", "breath", "urinat", "dry mouth", "belch", "diarrh"],
    "appetite": ["appetite", "eat", "meal", "food"],
    "energy_pain": ["energy", "tired", "fatigue", "ache", "pain", "heaviness"],
    "sex": ["sex", "libido", "intima"],
    "health_worry": ["health", "illness", "disease", "physically ill", "doctor"],
    "weight": ["weight", "clothes are looser"],
    "insight": ["what do you think is causing", "what do you think has been causing", "why do you think you"],
}


def areas_in(text: str) -> list[str]:
    """Areas whose stems occur at a WORD START (so 'sweating' does not count as 'eat', 'because of' not as 'cause of')."""
    t = text.lower()
    # naming a condition as context is not asking about a symptom ('along with depression or anxiety, people might...'),
    # and 'interest in sex' belongs to the sex area only
    t = re.sub(r"\b(depression|anxiety) or (depression|anxiety)\b", " ", t)
    t = re.sub(r"\binterest in sex\b", "sex", t)
    return [a for a, stems in AREAS.items() if any(re.search(r"\b" + re.escape(s), t) for s in stems)]


# the earlier build: a question in which the keyword rule finds MAX_AREAS or more areas is checked by a local model
# (endpoint in GYM_TURN_JUDGE, temperature 0) that names the areas the question actually ASKS about, and its count decides:
# it clears questions the keywords over-count (context, other word senses) and rejects those they under-count. If the judge
# is unreachable, or without GYM_TURN_JUDGE, the rule is the earlier build keyword rule.
JUDGE_SYSTEM = ("You check questions that an interviewer asks a patient in a depression interview. Reply with a JSON list of "
                "area names only.")
JUDGE_TASK = """Areas:
{areas}

Interviewer's question:
"{q}"

Which of these areas does the question ASK the patient about now? Count an area only if the patient is asked to tell how it has been.
Do NOT count an area that only appears as context - something the patient said before and the question repeats ("You mentioned feeling low ...") - or a word used in another sense (e.g. "slowed down" is about pace, not mood).
Reply with the JSON list of the areas asked about."""
AREA_TEXT = {"mood": "low mood, sadness, hopelessness", "guilt": "guilt, self-blame", "suicide": "thoughts of death or suicide",
             "sleep": "sleep (falling asleep, night waking, early waking)", "work_interest": "work, activities, interest, enjoyment",
             "psychomotor": "slowed or restless movement, speech, thinking; concentration", "anxiety": "worry, tension, irritability",
             "somatic_anxiety": "bodily signs of anxiety (racing heart, sweating, breathlessness, dry mouth, tension headaches)",
             "appetite": "appetite, eating, stomach fullness or upset", "energy_pain": "energy, tiredness, aches, heaviness", "sex": "sexual interest",
             "health_worry": "worry about physical health or illness", "weight": "weight change",
             "insight": "what the patient thinks is causing the problems"}
_JUDGED: dict[str, list[str]] = {}


def judge_areas(text: str, endpoint: str) -> list[str] | None:
    """Areas the question asks about according to the judge model (None if the call fails)."""
    if text in _JUDGED:
        return _JUDGED[text]
    import json as _json
    from ..sim.client import chat, no_think
    task = JUDGE_TASK.format(areas="\n".join(f"- {k}: {v}" for k, v in AREA_TEXT.items()), q=text)
    for k in range(2):
        try:
            r = chat(endpoint, [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": task}], max_tokens=80,
                     temperature=0.0, seed=17 + k, extra=no_think(endpoint))
            m = re.search(r"\[.*?\]", r["text"] or "", re.S)
            got = [x for x in _json.loads(m.group(0)) if x in AREAS] if m else None
            if got is not None:
                _JUDGED[text] = got
                return got
        except Exception:  # noqa: BLE001 - judge unreachable: fall back on the keyword rule
            pass
    return None


def validate_turn(text: str, judge: str | None = None, max_words: int | None = MAX_WORDS) -> tuple[bool, str]:
    """max_words=None: no length rule - the reference interviewers (the word limit is a rule of the teacher
    data, SFT and GRPO, not of the environment; the symptom-area rule stays for every interviewer)."""
    words = len(re.findall(r"\S+", text))
    if max_words is not None and words > max_words:
        return False, f"too long: {words} words (max {max_words})"
    a = areas_in(text)
    judge = judge or os.environ.get("GYM_TURN_JUDGE")
    asked = judge_areas(text, judge) if judge and len(a) >= MAX_AREAS else None
    n = len(asked) if asked is not None else len(a)
    if n > MAX_AREAS:
        return False, f"too many symptom areas in one turn: {', '.join(asked if asked is not None else a)} (max {MAX_AREAS})"
    return True, ""
