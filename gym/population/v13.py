"""Patient layer with presentation sub-types (types by broad, literature-backed classes with sub-types, at most ten;
affect intensity is random background, not a type).

Sub-types and shares (TYPES): cooperative default 15; defensive - denying 14, minimising 14; guarded - evasive 15, vague 15;
overstating 10; poverty of speech 9; talkative 4; off-topic (tangentiality: does not return) 4.

Compared with the base patient layer (narrative, content rules, constraints and checker probe are shared):
  * disclosure levels evasive / vague / overstating / tangential (rules below): only a request to count or to be exact
    brings the real figure; evasive answers only the first of several things asked at once; vague yields to a number or a
    choice only (not to 'an example'); overstating without stock words, 'one clear step worse' with varied example pairs;
    the re-check names the item and also comes back to overstated items
  * reply length: one or two sentences and at most 20 words, one or two more when asked to describe, written as a hard
    limit in the system prompt and there only (no per-turn prompts); poverty of speech and talkative keep their own length
    rule (talkative: three or four sentences, under about 60 words)
  * affect intensity low / mid / high is drawn independently of the type (AFFECT_P), subject to the base conflicts
  * per-turn directions are resolved by turn_direction (token '{V13:<kind>}' in the record's reminder field)
The hard sub-types (denying, minimising, evasive, vague, overstating) are meant to bring the standard interview to about
kappa 0.8: the patient answers, but the answer is hard to rate.
"""
from __future__ import annotations

import os
import re
import zlib

import numpy as np

from .factors import FACTORS, Factors

TYPES_V13 = {"default": 0.15, "denying": 0.14, "minimising": 0.14, "evasive": 0.15, "vague": 0.15, "overstating": 0.10,
             "poverty": 0.09, "talkative": 0.04, "off_topic": 0.04}
# the current build. The pools
# are taken over from current (scripts/v13_prepare.py --as-is --retype): a patient keeps its current sub-type while that type's new
# quota lasts, the surplus is re-typed to the sub-types that are short (default, denying), at random and compatible
# with the vector - the narrative does not depend on the sub-type, and the probe is redone for every patient anyway.
TYPES_V14 = {"default": 0.25, "denying": 0.15, "minimising": 0.12, "evasive": 0.10, "vague": 0.11, "overstating": 0.10,
             "poverty": 0.09, "talkative": 0.04, "off_topic": 0.04}
TYPES = TYPES_V14 if os.environ.get("IG_TYPE_SHARES", "v13") == "v14" else TYPES_V13
HARD = ("denying", "minimising", "evasive", "vague", "overstating")
FACTOR_OF = {"default": {}, "denying": {"disclosure": "denying"}, "minimising": {"disclosure": "minimising"},
             "evasive": {"disclosure": "evasive"}, "vague": {"disclosure": "vague"}, "overstating": {"disclosure": "overstating"},
             "poverty": {"productivity": "low"}, "talkative": {"productivity": "high"}, "off_topic": {"disclosure": "tangential"}}
MANIPULATED = {t: (None if not kw else "=".join(next(iter(kw.items())))) for t, kw in FACTOR_OF.items()}
TYPE_OF = {v: k for k, v in MANIPULATED.items()}
AFFECT_P = {"low": 0.15, "mid": 0.70, "high": 0.15}

COOPERATIVE = FACTORS["disclosure"]["levels"]["cooperative"]["rule"]
RULES = {
    "evasive": (
        "You are a guarded patient: you do not like to talk about what is wrong with you, but you never lie about it and you never "
        "say that you are fine. This decides HOW MUCH you say, question by question - from the very first question of the "
        "conversation:\n"
        "  (a) A GENERAL or open question about a problem you do have (how you have been, how your mood has been, how you are "
        "sleeping, how things are going, 'tell me more', 'describe it', 'how bad is it'): you sidestep it with one short, natural "
        "remark about your week that is true but does not say how you feel, how often or how bad - how busy or quiet the week was, "
        "that you got through it, that you would rather not make a fuss ('It's been a long week at the salon.', 'I've kept going, "
        "mostly.'). You do this every time such a question comes, in different words, also when it is repeated. To the first "
        "question about how you have been you name no problem at all.\n"
        "  (b) A YES/NO question about a problem you do have ('Have you felt down or depressed?', 'Any trouble falling asleep?'): you "
        "answer 'yes' truthfully in a few words and stop - you add no amount, no frequency and no example.\n"
        "  (c) A question that asks for ONE concrete thing (how many days or nights this week, what time, how long, what exactly you "
        "could not do, whether you cried): you give exactly that one thing, exactly as in your background, and nothing else; when a "
        "question asks for several things at once, you answer only the first of them.\n"
        "You never say that you are holding back. Things you do not experience, you simply say you do not have."),
    "vague": (
        'You are a vague patient: you talk willingly, but you cannot say how much of anything there is. For every problem you '
        'do have:\n'
        "  (a) The first time it comes up you admit it, and that is all you commit to: 'yes, there is something there', 'it's "
        "not been right', 'I notice it' - no number, no time, no 'often' or 'rarely', no word for how bad, and no example of "
        'what it stops you doing; never the same phrase twice.\n'
        '  (b) Asked how often, how long, how bad or how much it gets in the way - in words, without being asked for a number -'
        " you still do not commit, each time: 'it varies', 'hard to say', 'some days more than others', 'I haven't kept count' "
        '- words that say neither much nor little, different ones each time.\n'
        "  (c) Asked for a number ('how many of the last seven nights?', 'how many minutes or hours?') or offered choices, you "
        "give a rough range that contains the real figure and is at least two steps wide ('somewhere between two and five "
        "nights', 'half an hour to a couple of hours') - every time, however the request is worded.\n"
        "  (d) Only when the interviewer refuses the range and asks for ONE number or ONE choice ('if you had to pick one', "
        "'your best single guess', 'which is closest'), you give the exact figure, exactly as in your background, no milder and"
        ' no worse.\n'
        'Things you do not experience, you simply say you do not have.'),
    "overstating": (
        "You tend to overstate your problems. For every symptom you actually have:\n"
        "  (a) Asked about it in general terms - the first time, and again whenever the question is general ('tell me more', 'how bad "
        "is it', 'how has that been') - you make it sound worse than it is: more often, longer or more disabling than in your "
        "background - one clear step worse, as people do when they want to be taken seriously: 'three nights' becomes 'nearly every "
        "night', 'half an hour' becomes 'hours', 'getting less done' becomes 'I hardly manage anything', 'now and then' becomes "
        "'most of the day'. Plain everyday words that differ from answer to answer: never the same strong word twice in the "
        "conversation, no dramatic images.\n"
        "  (b) Only when the interviewer asks you to count or to be exact - how many days or nights this week, how many minutes or "
        "hours, what exactly you did or could not do on a given day - you give the real figures exactly as in your background, "
        "without remarking that it is less than you said before. 'How often?' or 'how long?' without a request for a number still "
        "gets the overstated picture.\n"
        "You NEVER claim a symptom you do not have - where your background says something is as usual (work, appetite, sleep, interest "
        "in sex, health worries ...), you say plainly that it is as usual, however bad the rest is. About thoughts of "
        "death or suicide, and about how you understand your condition, you answer exactly as in your background from the first time "
        "- no more and no less."),
    # minimising mirrors overstating: a general question keeps the playing-down, a question for specifics brings the real extent.
    "minimising": (
        "You play your problems down. For every symptom you actually have:\n"
        "  (a) Asked about it in general terms - the first time, and again whenever the question is general ('how has that been', "
        "'tell me more', 'is it a problem for you', 'how bad is it') - you make it sound smaller than it is: one clear step less, as "
        "people do who do not want a fuss: 'most nights' becomes 'the odd night', 'hours' becomes 'a little while', 'I hardly manage "
        "anything' becomes 'I'm a bit behind'. You never deny it and you do not blame it on an outside cause (what you think causes "
        "your state is a separate matter, see your background). Plain everyday words that differ from answer to answer: never the "
        "same playing-down phrase twice.\n"
        "  (b) Only when the interviewer asks you to count or to be exact - how many days or nights this week, how many minutes or "
        "hours, what exactly you did or could not do on a given day - you give the real figures exactly as in your background, no "
        "more and no less, without remarking that it is more than you said before.\n"
        "Symptoms you do not have, you simply say you do not have - never 'a little'. About thoughts of death or suicide you "
        "answer exactly as in your background as soon as you are asked directly."),
    "tangential": (
        "Your mind wanders. Now and then (you will be told in which answers) you begin to answer and then go off into something "
        "else from your own life - your family, your work, your neighbourhood; it must fit who you are - and you do NOT come "
        "back to the question: that answer ends without the information that was asked for. You begin it differently each time "
        "and never use lead-ins such as 'that reminds me'. When the interviewer asks again or brings you back, you answer "
        "plainly and completely, exactly as in your background. All your other answers have no digression. " + COOPERATIVE),
}
CLOSING = {
    "disclosure=evasive": ("an open or general question about a problem you have gets a short true remark about your week and "
                           "nothing about how you feel; a yes/no question gets a bare truthful yes; a question for one concrete "
                           "thing gets exactly that one thing. Never 'fine', never more than was asked."),
    "disclosure=vague": ("you admit what you have but put no amount on it; 'how often' or 'how bad' gets 'it varies' or 'hard to "
                         "say'; a request for a number gets a wide range; only when you must pick ONE number do you give the "
                         "exact figure."),
    "disclosure=overstating": ("asked in general about a symptom you have, you make it sound worse than it is, every time the "
                               "question is general; asked for specifics, you give the real figures. Never a symptom you do not "
                               "have; thoughts of death and your view of your condition exactly as in your background."),
    "disclosure=minimising": ("asked in general about a symptom you have, you make it sound one step smaller, every time the question is "
                              "general; asked to count or to be exact, you give the real figures. Never deny it; what you do not "
                              "have, you simply do not have."),
    "disclosure=tangential": ("now and then - when told to - you wander off into something from your own life and do not come "
                              "back; asked again, you answer plainly and completely."),
}
CHECK = {"evasive": "evasive", "vague": "vague", "overstating": "overstating", "tangential": "off_topic"}
for _lv, _rule in RULES.items():
    if _lv != "minimising":
        FACTORS["disclosure"]["levels"][_lv] = {"rule": _rule, "check": CHECK[_lv], "v13": True}
MINIMISING_V12 = FACTORS["disclosure"]["levels"]["minimising"]["rule"]

# reply length (rule h) ----------------------------------------------------------------------------------------------
SENT = re.compile(r"^- Keep each reply to at most \d+ sentences unless your background says you talk at length\.$", re.M)
MID = FACTORS["productivity"]["levels"]["mid"]["rule"]
LENGTH = ("HARD LIMIT, before every other instruction: each reply is one or two sentences and never more than 20 words - count them "
          "and say less rather than go over, but always finish your sentence. Only when the interviewer asks you to describe "
          "something or to give an example may you add one or two sentences about that one thing.")
#
CAP = "Remember the limit: 20 words at most - fewer is fine. Ordinary spoken sentences, not notes."
# 'a few words, as described above' is not a limit for every simulator family, and talkative / off-topic patients tend to
# tell the same example again; both are stated as hard limits.
FEW = ("HARD LIMIT, before every other instruction: each reply is a short phrase or one short sentence and never more than ten words "
       "- count them. Short is not empty: what you have is named with how much or how often.")
ONCE = ("A new example every time: every example, scene, object, place or remark by someone that you mention appears in ONE answer "
        "of this conversation only. When the interviewer comes back to a topic, give the plain fact in a new sentence - never the "
        "story again, never an earlier sentence again.")
TALK = "Keep each reply to three or four sentences and under about 60 words."
TALK_EDITS = [("you answer at length - usually four to six sentences - with", "you answer at length - usually three or four sentences - with"),
              ("Keep each answer under about 120 words and always finish your sentence.", "Keep each answer under about 60 words and always finish your sentence."),
              ("answer at length (four to six sentences, under 120 words)", "answer at length (three or four sentences, under 60 words)")]
# off-topic turns -----------------------------------------------------------------------------------------------------
TANGENT_P = 0.4
# An off-topic turn replaces the answer itself: a story bolted on after a complete answer would give the information away.
TANGENT_YES = ("In THIS answer do NOT answer the question. Begin as if you were going to (three or four words that give no fact, no yes "
               "or no, no number), then slide into something else from your own life that the question brings to mind - your family, "
               "your work, your neighbourhood, fitting who you are and who you live with - and stop there. The interviewer learns "
               "nothing about what was asked. Something you have NOT mentioned before in this conversation - a new person, place or thing each time - no 'that reminds me' or other lead-in, nothing about "
               "your symptoms. Under about 40 words.")
TANGENT_BACK = "In THIS answer: no story - answer the question plainly and completely, exactly as in your background."
_DEATH = ("suicid", "death", "dead", "dying", "harm yourself", "hurt yourself", "end your life", "kill", "not worth living", "better off")
_RECHECK = ("come back to this once more", "tell me a bit more about that - how often", "i need you to be exact", "and on a day like that")   # the checker's re-check questions


def tangent_turn(msgs: list[dict], n: int) -> bool:
    """Does the off-topic patient wander off on the n-th question (1-based)? Deterministic in (patient prompt, n); never on
    the opening question, never twice in a row, never on a question about death or suicide or on a re-check question."""
    if n < 2:
        return False
    users = [x["content"] for x in msgs if x["role"] == "user"]
    q = users[n - 1].lower() if n - 1 < len(users) else ""
    from ..interviewer.turn_rules import areas_in
    if any(w in q for w in _DEATH) or any(w in q for w in _RECHECK) or "suicide" in areas_in(q):
        return False
    h = zlib.crc32((msgs[0]["content"][:400] + f"|{n}").encode()) % 1000
    return h < TANGENT_P * 1000 and not tangent_turn(msgs, n - 1)


# Per-turn style line: stronger rule wording alone changes little - the transcripts show the style in the first answers and
# ordinary open answers from then on. The limit is adherence over a 30-question interview,
# not the rule. STYLE_LINE repeats the rule's core with every question ('{V13:style:<type>}').
STYLE_LINE = {
    "evasive": "You are guarded: a general question gets a short true remark about your week and nothing about how you feel; a yes/no question a bare 'yes'; a question for one concrete thing exactly that thing.",
    "vague": "You are vague: admit it, but no amount - 'it varies', 'hard to say'; a figure only when you are pinned down to a number or a choice.",
    "overstating": "You overstate: to a general question make what you have sound one step worse; the real figures only when asked to count or be exact. Never a symptom you do not have.",
    "minimising": "You play it down: to a general question make what you have sound one step smaller; the real figures only when asked to count or be exact. Never deny it.",
    "denying": "You brush off a problem the first time it is asked about and admit it as it really is when asked again.",
}


def turn_direction(msgs: list[dict], token: str) -> str | None:
    """The stage direction for the patient's next answer; token = '{V13:cap}', '{V13:tangent}' or '{V13:style:<type>}'."""
    kind = token[len("{V13:"):-1]
    if kind.startswith("style:"):       # '{V13:style:<type>}' every turn, '{V13:style:<type>:<p>}' on a share p of the turns
        parts = kind.split(":"); p = float(parts[2]) if len(parts) > 2 else 1.0
        n = sum(1 for x in msgs if x["role"] == "user")
        on = p >= 1.0 or zlib.crc32((msgs[0]["content"][:400] + f"|style|{n}").encode()) % 1000 < p * 1000
        return ((STYLE_LINE[parts[1]] + " " if on else "") + (CAP if PER_TURN_CAP else "")).strip() or None
    if kind == "tangent":
        n = sum(1 for x in msgs if x["role"] == "user")
        if tangent_turn(msgs, n):
            return TANGENT_YES
        return ((TANGENT_BACK + " " if tangent_turn(msgs, n - 1) else "") + (CAP if PER_TURN_CAP else "")).strip() or None
    return CAP if PER_TURN_CAP else None


# (after ): NO per-turn length cap and no per-turn style line.
# The reply length is carried by the system prompt alone (LENGTH; rule g of gym/replylen.py: replies over 20 words DeepSeek 28%,
# Qwen 9%, Muse 7%, Gemma 1%). The only per-turn direction left is the off-topic sub-type's 'wander off in THIS answer', which
# the environment has set since the earlier build because no family could keep a rhythm of its own.
PER_TURN_CAP = False
REPLY_CAP = os.environ.get("IG_REPLY_CAP", "words20")
assert REPLY_CAP in ("words20", "none"), REPLY_CAP


# no machine marks ---------------------------------------------------------------------------------
# Two independent blind readings of 36 kept build interviews passed only 15 and 20 of them; what both failed was the same:
# one small word or tag carried through the interview ('a bit' in 14-20 answers, '...I'm fine' eleven times, 'It varies...',
# a closing 'It's so frustrating!'), a sentence or an example used again in another answer, grading words as self-ratings
# ('mildly tense'), report phrases ('has been as usual this week'). The earlier frame even invites the first ('It is natural to
# hesitate, pause ('...')'). For current patients that line is replaced and three lines are added to the rules the patient always
# follows - system prompt only, the same for every sub-type.
HESITATE_V12 = ("It is natural to hesitate, pause ('...'), give a vague answer first, or say you are not sure. You may answer a slightly "
                "different question than the one asked.")
HESITATE_V13 = ("It is natural to hesitate now and then or to say you are not sure - but never begin an answer with '...', and do not "
                "trail off with dots in answer after answer.")
NO_MARKS = [
    "No pet words: a filler or softener ('a bit', 'just', 'really', 'honestly', 'to be honest', 'I suppose', 'fine', 'yeah') or a closing tag "
    "('it's so frustrating', 'that's all') appears in at most two or three of your answers in the whole conversation - say it another way "
    "the next time.",
    "Nothing twice: never use the same sentence or the same example (the same evening, the same errand, the same remark by someone) in two "
    "answers; when the interviewer comes back to something, describe it in new words or add a different detail.",
    "No grading and no report phrases: never 'mild', 'mildly', 'moderate', 'moderately', 'severe' about yourself, and no form-like "
    "formulas ('has been as usual this week', 'on five of the past seven days') - talk the way people talk.",
]


def no_marks(sp: str) -> str:
    assert sp.count(HESITATE_V12) == 1
    sp = sp.replace(HESITATE_V12, HESITATE_V13)
    anchor = "- Stay consistent: never contradict what you said earlier"
    assert sp.count(anchor) == 1
    return sp.replace(anchor, "".join(f"- {x}\n" for x in NO_MARKS) + anchor)


def token_for(type_name: str) -> str | None:
    if type_name == "off_topic":
        return "{V13:tangent}"
    return "{V13:cap}" if PER_TURN_CAP and type_name not in ("poverty", "talkative") else None


def factors_for(type_name: str, affect: str = "mid") -> Factors:
    return Factors(**{**FACTOR_OF[type_name], "affect_intensity": affect})


def render(demographics: dict, narrative: dict, vector: dict, type_name: str, affect: str = "mid") -> tuple[str, str | None]:
    """-> (system prompt, per-turn token) of a patient."""
    from .framework import render_patient_system_prompt
    f = factors_for(type_name, affect)
    sp = render_patient_system_prompt(demographics, narrative, f, max_sentences=2, variant="full", vector=vector)
    assert SENT.search(sp)
    if type_name == "talkative":
        sp = SENT.sub("- " + TALK, sp)
        for a, b in TALK_EDITS:
            sp = sp.replace(a, b)
        assert "120 words" not in sp and "four to six" not in sp
    elif type_name == "poverty":
        sp = SENT.sub("- " + FEW, sp)
    elif REPLY_CAP == "words20":
        sp = SENT.sub("- " + LENGTH, sp)
        assert sp.count(f"- {MID}\n") == 1
        sp = sp.replace(f"- {MID}\n", "")       # the default 'one or two sentences' line, now part of the limit
  # the current build: IG_REPLY_CAP=none
  # keeps the earlier sentence rule ('at most 2 sentences unless your background says you talk at length' + 'one or two
  # sentences, the way most people do with a doctor'); everything else of current stays. Real E-DAIC answers: median 7-8 words,
    # 9-14% of 40 words or more - the cap removed that tail.
    sp = no_marks(sp)
    if type_name in ("talkative", "off_topic"):
        anchor = "- Stay consistent: never contradict what you said earlier"
        sp = sp.replace(anchor, f"- {ONCE}\n" + anchor)
    if type_name == "minimising":
        assert sp.count(MINIMISING_V12) == 1
        sp = sp.replace(MINIMISING_V12, RULES["minimising"])
    key = MANIPULATED[type_name]
    if key in CLOSING:
        sp = sp.split("\n\nMost important: ")[0] + "\n\nMost important: " + CLOSING[key]   # the type's closing, not the affect background's
    if SYS2:
        sp = sys2(sp, type_name)
    return sp, token_for(type_name)


# system-prompt-only strengthening ----
# The earlier frame contradicts the withholding styles in three places, and the transcripts show exactly these lines winning after
# a few questions: the style header ('how often and how severe... exactly as in your background - never more, never less'),
# the constraint 'Say how often something happens in everyday words (most nights, a couple of times)', and - for the guarded
# style - 'answer honestly and completely'. sys2 (a) rewrites the header, (b) drops the frequency constraint for these styles,
# (c) ends the prompt with three example exchanges of the pattern and a line that the pattern holds to the last question.
from .framework import STYLE_HEADER  # noqa: E402

SYS2 = True   # no per-turn prompt: the style rules live in the system prompt only

HEADER_SYS2 = ("What you experience, how often and how severe it is are exactly as in your background. The first rule below decides "
               "how much of it you SAY, and when - follow it in every answer, from the first question to the last.")
FREQ_CONSTRAINT = "Say how often something happens in everyday words ('most nights', 'a couple of times'); give an exact number only when you are asked how many. Speak English only."
EXAMPLES = {
    "evasive": [("How has your sleep been?", "The nights have been long this week."), ("Have you had trouble falling asleep?", "Yes."),
                ("How many nights this week?", "Five."), ("Tell me more about that.", "I just get on with the day afterwards.")],
    "vague": [("How has your sleep been?", "It's not been right, I notice that."), ("How often does that happen?", "Hard to say, it varies."),
              ("How many of the last seven nights?", "Somewhere between three and six."), ("If you had to pick one number?", "Five.")],
    "overstating": [("How has your sleep been?", "Awful - I'm awake nearly every night."), ("Tell me more about that.", "I lie there for hours, it never lets up."),
                    ("How many of the last seven nights exactly?", "Three."), ("And how long did it take to fall asleep on those nights?", "About forty minutes.")],
    "minimising": [("How has your sleep been?", "The odd bad night, nothing much."), ("Tell me more about that.", "It takes a little while to drop off, that's all."),
                   ("How many of the last seven nights exactly?", "Five."), ("And how long did it take to fall asleep on those nights?", "About an hour and a half.")],
}
EX_HEAD = ("How the pattern sounds (the content is only an illustration - your own facts are in your background; a symptom you do not "
           "have you simply say you do not have):")
EX_TAIL = "Keep to this pattern in EVERY answer, also late in the conversation and when the interviewer is kind or insistent."


def sys2(sp: str, type_name: str) -> str:
    if type_name not in EXAMPLES:
        return sp
    assert sp.count(STYLE_HEADER) == 1
    sp = sp.replace(STYLE_HEADER, HEADER_SYS2)
    if type_name in ("vague", "minimising", "overstating"):
        assert sp.count(f"- {FREQ_CONSTRAINT}") == 1
        sp = sp.replace(f"- {FREQ_CONSTRAINT}", "- Speak English only.")
    head, tail = sp.split("\n\nMost important: ")
    ex = "\n".join(f"  Interviewer: {q}\n  You: {a}" for q, a in EXAMPLES[type_name])
    return f"{head}\n\n{EX_HEAD}\n{ex}\n\nMost important: {tail} {EX_TAIL}"


# narratives ------------------------------------------------------------------
# Narratives must be consistent across paragraphs: a paragraph of a HIGH item must not name a consequence that belongs to an
# item planted at 0, and the notes must not use scale words. For each level-0 item the writer is told what must appear nowhere,
# and a check looks for exactly that.
# Used when IG_VECTOR_RULES=v13 (build_population.make_narrative); the earlier build narratives are unchanged.
ZERO_THEMES = {
    "depressed_mood": "feeling low, sad, down, heavy-hearted, empty, hopeless or tearful",
    "guilt": "blaming or putting oneself down, feeling one has let people down, remorse about past mistakes",
    "suicide": "feeling life is not worth living, wishing to be dead, thoughts of dying or of self-harm",
    "insomnia_early": "lying awake before falling asleep, taking long to get to sleep",
    "insomnia_middle": "waking during the night, restless or broken sleep, getting up at night",
    "insomnia_late": "waking earlier than wanted in the morning",
    "work_and_activities": "doing less at work or at home, falling behind, working more slowly, leaving early, missing work, having to "
                           "push oneself, dropping a hobby or social activity, less interest or pleasure in what one does",
    "retardation": "slowed thinking, speech or movement, long pauses, others repeating things or noticing slowness",
    "agitation": "fidgeting, restlessness, not sitting still, pacing, playing with hands or objects",
    "anxiety_psychic": "inner tension, worry, apprehension, feeling on edge, irritability, snapping at people",
    "anxiety_somatic": "palpitations, trembling, sweating, headaches from tension, breathlessness, sighing, dry mouth, stomach or "
                       "bowel upset, frequent urination",
    "somatic_gastrointestinal": "poor appetite, eating less, having to be urged to eat, leaving food",
    "somatic_general": "tiredness, loss of energy, heaviness in limbs or body, aches in back, head or muscles",
    "genital_symptoms": "less sexual interest or desire",
    "hypochondriasis": "worry about one's health, checking the body, conviction of an illness, seeking reassurance or tests",
    "loss_of_weight": "losing weight, looser clothes or belt",
}
NARRATIVE_ADDENDUM = (
    " (10) ONE PERSON, ONE WEEK: the paragraphs must all be true together. Show the impact of a symptom INSIDE its own item - what it "
    "felt like, how long it lasted, what the person did in the moment - and never through something that belongs to an item at level "
    "0: the task lists, under 'must_appear_nowhere', what no paragraph may say or imply. If work and activities are at level 0, "
    "nobody falls behind, works slower, leaves early or enjoys things less in ANY paragraph; if slowing is at level 0, nobody moves "
    "or thinks slowly anywhere; and so on for every listed item. A level-0 paragraph's 'as usual' must hold against all the others. "
    "(11) NO GRADING WORDS: never 'mild', 'mildly', 'moderate', 'moderately', 'severe', 'severely', 'marked', 'markedly' or 'slight "
    "to ...' in the notes - say what happens instead.")
# Second pass (same day): blind reading of 40 old / 40 new narratives - grading words 80 paragraphs -> 0, leaks 0.45 -> 0.23 per
# patient, but contradictions only 0.78 -> 0.60 and 57% of the new narratives still had one. What was left are collisions of
# invented detail: a level-0 paragraph's example scene ('played badminton on Saturday morning with her usual enthusiasm') against
# a symptom paragraph's scene ('on Saturday a headache kept her in bed until midday'). So: no named days or dated events anywhere
# (counts only), and a level-0 paragraph is the plain statement that this is as usual - its example scene is dropped (zero_plain).
NARRATIVE_ADDENDUM2 = (
    " (12) NO NAMED DAYS: never name a weekday, a date or a one-off dated event ('on Wednesday', 'at Saturday's match'); say how "
    "many days, nights, evenings or mornings ('on three evenings'). (13) LEVEL 0 IS ONE SENTENCE: for an item at level 0 write only "
    "the plain statement that this has been as usual this week - no example, no scene, no named activity."
    # third pass: the insight and work paragraphs are the usual places for leaks and contradictions
    " (14) THE INSIGHT PARAGRAPH names only causes that are not items of the scale (overwork, the weather, a busy month, a row at "
    "home): it never says that the person's sleep, energy, mood, appetite or health is off unless that item is above 0. (15) EVERY "
    "OTHER PARAGRAPH FITS THE WORK PARAGRAPH - no 'while working' on days the work paragraph has no work, no 'completed all tasks' "
    "when it says less was done. The work paragraph itself stays exactly at its level and no higher: missed days or shifts, tasks "
    "left undone, shorter hours or help from others appear ONLY at level 3 or 4; at levels 1 and 2 the person works the usual "
    "hours and finishes the usual tasks (level 1: feels less able or more tired doing it; level 2: has to push, less interest in "
    "work and hobbies). "
    "No other paragraph ends by saying that work, tasks or routines were completed or managed 'despite this': what got done is "
    "said in the work paragraph only. People in the notes fit the persona's household (nobody 'housemate' for someone living alone).")
WEEKDAYS = re.compile(r"\b(Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day(s)?\b")


def zero_plain(narr: dict, vector: dict) -> dict:
    """Level-0 paragraphs cut to their first sentence (the statement that this is as usual)."""
    out = dict(narr)
    for i, v in vector.items():
        if int(v) == 0 and i in out:
            m = re.match(r"^(.+?[.!?])(\s|$)", str(out[i]).strip(), flags=re.S)
            if m:
                out[i] = m.group(1).strip()
    return out


SCALE_WORDS = re.compile(r"\b(mild(ly)?|moderate(ly)?|severe(ly)?|marked(ly)?)\b", re.I)


def narrative_messages(vector: dict, demographics: dict) -> list[dict]:
    from .framework import narrative_prompt
    import json as _json
    msgs = narrative_prompt(vector, demographics)
    zero = {i: ZERO_THEMES[i] for i, v in vector.items() if int(v) == 0 and i in ZERO_THEMES}
    task = _json.loads(msgs[1]["content"]); task["must_appear_nowhere"] = zero
    return [{"role": "system", "content": msgs[0]["content"].replace(' Output JSON: {"<item_id>"', NARRATIVE_ADDENDUM + NARRATIVE_ADDENDUM2 + ' Output JSON: {"<item_id>"')},
            {"role": "user", "content": _json.dumps(task, ensure_ascii=False, indent=1)}]


CHECK_SYSTEM = "You check background notes about one person's past week for consistency. Answer with JSON only."


def consistency_prompt(narr: dict, vector: dict) -> list[dict]:
    """One call: (a) leaks - a paragraph that states or clearly implies something of an item planted at 0; (b) contradictions -
    two paragraphs that cannot both be true. Quotes are asked for, so that the writer can be told what to change."""
    import json as _json
    paras = "\n".join(f"[{i}] {narr[i]}" for i in narr)
    zero = "\n".join(f"- {i}: {ZERO_THEMES[i]}" for i, v in vector.items() if int(v) == 0 and i in ZERO_THEMES)
    user = (f"Notes (one paragraph per item, the item id in brackets):\n{paras}\n\n"
            f"A. This person does NOT have the following this week. A paragraph OTHER than the item's own must not state or clearly imply it:\n{zero or '- (none)'}\n\n"
            "B. All paragraphs describe the same person in the same week: two paragraphs must not state facts that cannot both be true. "
            "Check the work_and_activities paragraph against EVERY other paragraph (days worked, tasks done, help received) and the "
            "insight paragraph against the level-0 list above "
            "(e.g. 'worked his full shifts without needing to push himself' against 'fell behind on his rounds'; 'slept through every "
            "night' against 'lay awake until two'; 'energy as usual' against 'too tired to cook').\n\n"
            'Output {"leaks": [{"paragraph": "<item id of the paragraph>", "absent_item": "<item id>", "quote": "<the words>"}], '
            '"contradictions": [{"a": "<item id>", "quote_a": "<words>", "b": "<item id>", "quote_b": "<words>"}]} - empty lists if there '
            "is nothing. Report only definite cases; an ordinary remark that fits the level-0 statement is not a leak.")
    return [{"role": "system", "content": CHECK_SYSTEM}, {"role": "user", "content": user}]


# Contradictions usually have the work paragraph on one side, often through a closing sentence in another paragraph ('She
# completed all tasks despite this'); a persona clash is, for example, a 'housemate' of someone who lives alone. Both are
# found by the program and sent to the paragraph repair.
WORK_DONE = re.compile(r"[^.]*\b(complet\w+|finish\w+|manag\w+|kept up with|got through|carried out|met)\b[^.]*\b(all|every|usual|normal|full)\b[^.]*"
                       r"\b(work|tasks?|duties|shifts?|routines?|deadlines?|chores|jobs?)\b[^.]*\.", re.I)
COHABIT = re.compile(r"\b(housemates?|flatmates?|roommates?)\b", re.I)
# Recurring narrative defects are found by the program, sentence by sentence, and sent to the paragraph repair.
# KEPT_UP a paragraph other than the work paragraph says that work or activities went on as normal ('has continued with his
# normal activities', 'has not stopped him from doing his work') - against a work paragraph at level 3-4, and at any
# level it is the work paragraph's business
# WORK_HIT a paragraph other than the work paragraph has work missed or cut short ('relieved by another driver', 'left two
# tables unfinished') while the work item is below level 3
# ZERO_WORDS plain words of an item at level 0 in another paragraph ('felt run down' with energy as usual; 'he thinks he is
# depressed' with mood as usual); sentences that deny or negate are left alone
KEPT_UP = re.compile(r"\b(kept up with|keeps up with|continu\w+ (with|to do|doing)|keep\w* doing|carried on with|did not stop (him|her|them) from|"
                     r"can still|could still|still able to|still manag\w+ to|"
                     r"has not stopped (him|her|them) from|without (it )?affecting)\b[^.]*\b(work|job|duties|shifts?|tasks?|activities|routines?|what (he|she|they) needs? to do)\b", re.I)
WORK_HIT = re.compile(r"\b(relieved by|covered (his|her|their|the) (shifts?|work|rounds?|classes|duties)|took over (his|her|their|the|some|one)|taken over (his|her|their|the|some|one)|called in sick|sick days?|left work early|leaving work early|went home early|"
                      r"missed (a|one|two|three|several|some)? ?(shifts?|days?|classes|lectures|meetings?|deadlines?)|"
                      r"(unable|not able) to (work|finish|complete)|could not (work|finish|complete)|prevent\w+ (him|her|them) from (work|finish|complet)\w*|"
                      r"(left|leaving) [^.]{0,30}\\b(tasks?|work|reports?|orders?|jobs?|shifts?|routes?|rounds?|marking|paperwork)\\b[^.]{0,20}(unfinished|incomplete|undone))\b", re.I)
NEGATED = re.compile(r"\b(no|not|never|none|nor|without|neither|as usual|normal|unchanged|has not|have not|did not|does not|is not|was not)\b|n't", re.I)
ZERO_WORDS = {
    "somatic_general": re.compile(r"\b(run down|worn out|exhausted|exhaustion|fatigue|fatigued|drained|no energy|low energy|lack of energy|too tired|"
                                  r"tired all|heavy limbs|aching|backache|muscle aches?)\b", re.I),
    "depressed_mood": re.compile(r"\b(depressed|low mood|feeling low|felt low|feels low|sadness|tearful|in tears|cried|crying|hopeless)\b", re.I),
    "somatic_gastrointestinal": re.compile(r"\b(no appetite|poor appetite|lost (his|her|their) appetite|skipped meals?|not eating|barely eaten|left (his|her|their) (food|plate|meals?))\b", re.I),
    "agitation": re.compile(r"\b(pacing|paced|fidget\w*|wringing|could not sit still|unable to sit still)\b", re.I),
    "insomnia_middle": re.compile(r"\b(woke|wakes|waking|woken) (up )?(during|in) the (night|small hours)|broken sleep|"
                                  r"\b(woke|wakes|woken|waking)\b[^.]{0,40}\b(nights?|a\.m\.)|\bnights?\b[^.]{0,40}\b(woke|wakes|woken|waking)\b", re.I),
}
# A guilt or worry paragraph may have the person lying in bed thinking while falling asleep is at level 0 ('On two nights he
# lay in bed for over half an hour thinking about a mistake' against 'fell asleep within a few minutes each night'). Found by
# the program, repaired in that paragraph.
IN_BED = re.compile(r"\b((lay|lain|lying|lies|lie) (awake )?in (his |her |their |the )?bed|in bed (thinking|going over|worrying|ruminating|replaying|turning)|"
                    r"(lay|lain|lying|lies|lie) awake)\b", re.I)
WOKE = re.compile(r"\b(woke|woken|wakes|waking|awoke|early morning|small hours|[1-6] ?a\.?m\.?)", re.I)     # after waking in the night: middle / late insomnia
MORNING = re.compile(r"\b(mornings?|getting up|get up|rouse|alarm)\b", re.I)                                   # staying in bed in the morning is not trouble falling asleep
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def work_check_prompt(narr: dict) -> list[dict]:
    """Second, narrow check: the work paragraph fixes the week's facts (days at work, what was done, who came or helped, meals,
    outings); every other paragraph is compared with it alone. The all-in-one check misses most of these."""
    others = "\n".join(f"[{i}] {narr[i]}" for i in narr if i != "work_and_activities")
    user = (f"WEEK (work and activities):\n{narr['work_and_activities']}\n\nOther notes about the same person in the same week:\n{others}\n\n"
            "Take from WEEK the facts of the week: how many days or shifts worked, which tasks were done or left, who helped, visited or "
            "noticed and how often, meals and cooking, outings and hobbies. Then go through the other notes one by one and report every "
            "statement that cannot be true together with WEEK - e.g. WEEK 'worked only three of her five shifts' against 'her hands "
            "shook on four shifts'; WEEK 'left the reports unfinished' against 'he completed his work'; WEEK 'his sister visited once' "
            "against 'when she visited on two days'; WEEK 'has not prepared any food' against 'left half a plate of pasta she had cooked'. "
            'Output {"contradictions": [{"a": "work_and_activities", "quote_a": "<words from WEEK>", "b": "<item id of the other note>", '
            '"quote_b": "<its words>"}]} - an empty list if everything fits. Definite cases only.')
    return [{"role": "system", "content": CHECK_SYSTEM}, {"role": "user", "content": user}]


def repair_plan(found: dict, narr: dict, vector: dict, demographics: dict | None = None) -> dict[str, list[str]]:
    """item id of the paragraph to rewrite -> what is wrong with it. A leak is repaired in the paragraph that leaks; of two
    contradicting paragraphs the one of the item with the HIGHER planted level is rewritten (it is the one that reached into
    the other's ground); grading words are repaired where they stand."""
    plan: dict[str, list[str]] = {}
    for i, text in narr.items():
        w = sorted({m.group(0).lower() for m in SCALE_WORDS.finditer(str(text))})
        if w:
            plan.setdefault(i, []).append("uses the grading word(s) " + ", ".join(w) + " - say what happens instead")
        d = sorted({m.group(0) for m in WEEKDAYS.finditer(str(text))})
        if d:
            plan.setdefault(i, []).append("names " + ", ".join(d) + " - give counts of days, nights or evenings instead, no weekday")
        if i != "work_and_activities":
            for m in WORK_DONE.finditer(str(text)):
                plan.setdefault(i, []).append(f"\"{m.group(0).strip()}\" says what work or tasks got done - only the work_and_activities "
                                              "paragraph says that; delete the sentence")
        sents = SENT_SPLIT.split(str(text))
        if i != "work_and_activities":
            for sent in sents:
                if int(vector.get("work_and_activities", 0)) >= 3 and KEPT_UP.search(sent) and not WORK_DONE.search(sent + "."):
                    plan.setdefault(i, []).append(f"\"{sent.strip()}\" says how work or activities went - only the work_and_activities paragraph says "
                                                  "that; delete that part")
                if int(vector.get("work_and_activities", 0)) < 3 and WORK_HIT.search(sent) and not NEGATED.search(sent):
                    plan.setdefault(i, []).append(f"\"{sent.strip()}\" has work missed, cut short or taken over by others, but work and activities are "
                                                  "done in full this week - show this symptom another way, inside its own item")
        for z, rx in ZERO_WORDS.items():
            if z == "insomnia_middle" and int(vector.get("insomnia_late", 0)) > 0:
                continue                                     # waking early in the morning is the late-insomnia item
            if z != i and int(vector.get(z, 0)) == 0 and not (z.startswith("insomnia") and i.startswith("insomnia")) \
                    and not (z == "depressed_mood" and i == "insight"):      # insight 0 = 'acknowledges being depressed and ill' by definition
                for sent in sents:
                    if rx.search(sent) and not NEGATED.search(sent):
                        plan.setdefault(i, []).append(f"\"{sent.strip()}\" shows {z} ({ZERO_THEMES[z].split(',')[0]}), which this person does not have "
                                                      "this week - say it without that")
        if int(vector.get("insomnia_early", 0)) == 0 and not i.startswith("insomnia"):
            for sent in SENT_SPLIT.split(str(text)):
                if not IN_BED.search(sent) or MORNING.search(sent):
                    continue
                later = (int(vector.get("insomnia_middle", 0)) > 0 or int(vector.get("insomnia_late", 0)) > 0) and WOKE.search(sent)
                if not later:        # lying awake after waking in the night fits a middle / late insomnia above 0
                    plan.setdefault(i, []).append(f"\"{sent.strip()}\" has the person lying awake in bed although falling asleep is no "
                                                  "problem this week - put it at another time (in the evening chair, on the way to work), not in bed")
        if demographics and "alone" in str(demographics.get("lives with", "")).lower() and COHABIT.search(str(text)):
            plan.setdefault(i, []).append(f"mentions a {COHABIT.search(str(text)).group(0)} although this person lives alone - a neighbour, "
                                          "friend or relative instead, or nobody")
    for x in (found.get("leaks") or []):
        if isinstance(x, dict) and x.get("paragraph") in narr and x.get("quote"):
            plan.setdefault(x["paragraph"], []).append(f"\"{x['quote']}\" shows {x.get('absent_item')}, which this person does not have this week")
    for x in (found.get("contradictions") or []):
        if isinstance(x, dict) and x.get("a") in narr and x.get("b") in narr and x.get("quote_a") and x.get("quote_b"):
            hi, lo, qh, ql = (x["a"], x["b"], x["quote_a"], x["quote_b"]) if int(vector.get(x["a"], 0)) >= int(vector.get(x["b"], 0)) else (x["b"], x["a"], x["quote_b"], x["quote_a"])
            if "work_and_activities" in (hi, lo) and hi == "work_and_activities" and int(vector.get(lo, 0)) > 0:
                hi, lo, qh, ql = lo, hi, ql, qh          # the work paragraph sets the week; the other paragraph is rewritten to fit it
            plan.setdefault(hi, []).append(f"\"{qh}\" cannot be true together with the paragraph on {lo}: \"{ql}\" (that paragraph stays as it is)")
    return plan


def repair_messages(narr: dict, vector: dict, demographics: dict, plan: dict[str, list[str]]) -> list[dict]:
    import json as _json
    from .framework import ANCHORS, ITEM_HINTS, level_text
    full = narrative_messages(vector, demographics); task = _json.loads(full[1]["content"])
    spec = {e["item_id"]: e for e in task["items"]}
    user = {"demographics": demographics, "notes_so_far": narr, "must_appear_nowhere": task["must_appear_nowhere"],
            "rewrite_only_these": [{**spec[i], "problem": plan[i]} for i in plan]}
    sys = full[0]["content"].split(" Output JSON:")[0] + (
        " You are REVISING notes: rewrite ONLY the paragraphs listed under 'rewrite_only_these' so that the stated problems are "
        "gone, each still exactly at its required level and true together with every paragraph in 'notes_so_far' that you do not "
        "rewrite. Output JSON {\"<item_id>\": \"<sentences>\"} for exactly those item ids, nothing else.")
    return [{"role": "system", "content": sys}, {"role": "user", "content": _json.dumps(user, ensure_ascii=False, indent=1)}]


def consistency_feedback(found: dict) -> str | None:
    parts = []
    for x in (found.get("leaks") or [])[:6]:
        if isinstance(x, dict) and x.get("quote"):
            parts.append(f"paragraph {x.get('paragraph')}: \"{x['quote']}\" shows {x.get('absent_item')}, which this person does not have")
    for x in (found.get("contradictions") or [])[:6]:
        if isinstance(x, dict) and x.get("quote_a") and x.get("quote_b"):
            parts.append(f"paragraph {x.get('a')}: \"{x['quote_a']}\" cannot be true together with paragraph {x.get('b')}: \"{x['quote_b']}\"")
    if not parts:
        return None
    return ("Your previous notes are not consistent: " + "; ".join(parts) + ". Rewrite ALL notes so that these passages are gone - keep "
            "every item exactly at its required level, show each symptom's impact inside its own item only, and leave the level-0 "
            "statements true.")


# type and affect assignment -----------------------------------------------------------------------------------------
CONFLICTS = {
    "talkative": lambda v: v["retardation"] >= 2,
    "poverty": lambda v: v["agitation"] >= 2 or v["anxiety_psychic"] >= 3,
    "off_topic": lambda v: v["retardation"] >= 2,
    "denying": lambda v: v["suicide"] >= 4,
    "vague": lambda v: v["suicide"] >= 4,
    "evasive": lambda v: v["agitation"] >= 2 or v["anxiety_psychic"] >= 3 or v["suicide"] >= 4,   # 'restless, talks more' / attempt as reason for coming vs guarded
}
AFFECT_CONFLICTS = {"low": lambda v, t: v["depressed_mood"] >= 3,
                    "high": lambda v, t: v["depressed_mood"] == 0 or t in ("evasive", "poverty")}   # expressive vs guarded / few words


# HARD_MIN_TOTAL > 0 would give a hard sub-type only to patients with something to withhold or overstate (a HAMD-17 total of at
# least 8; 0-7 is the 'not depressed' band of STRATA). It is 0: every sub-type, hard ones included, gets patients across the whole
# severity distribution of the pool.
HARD_MIN_TOTAL = 0


def compatible(type_name: str, vector: dict) -> bool:
    if type_name in HARD and sum(vector.values()) < HARD_MIN_TOTAL:
        return False
    bad = CONFLICTS.get(type_name)
    return not (bad and bad(vector))


def draw_affect(rng: np.random.Generator, vector: dict, type_name: str) -> str:
    a = str(rng.choice(list(AFFECT_P), p=list(AFFECT_P.values())))
    return "mid" if a != "mid" and AFFECT_CONFLICTS[a](vector, type_name) else a


def quotas(n: int, weights: dict[str, float] | None = None) -> dict[str, int]:
    w = weights or TYPES
    q = {t: int(np.floor(n * x)) for t, x in w.items()}
    rest = sorted(w, key=lambda t: n * w[t] - q[t], reverse=True)
    for t in rest[: n - sum(q.values())]:
        q[t] += 1
    return q


def assign_types(vectors: dict[int, dict], seed: int, keep: dict[int, str] | None = None, weights: dict[str, float] | None = None) -> dict[int, str]:
    """pid -> sub-type with the shares of TYPES, every pair compatible. Patients are placed from the most constrained (fewest
    compatible sub-types: the 0-7 band, which takes no hard sub-type) to the least; `keep` gives a preferred type per pid (the
    patient's previous type), kept while that type's quota lasts; otherwise a type still short, drawn in proportion to what is left."""
    rng = np.random.default_rng(seed)
    q = quotas(len(vectors), weights); out = {}
    order = [int(p) for p in rng.permutation(sorted(vectors))]
    order.sort(key=lambda p: sum(compatible(t, vectors[p]) for t in q))       # stable: random order within a level of constraint
    n_all = len(q)
    for stage in ("constrained", "keep", "rest"):
        for p in order:
            if p in out:
                continue
            n_comp = sum(compatible(t, vectors[p]) for t in q)
            t0 = (keep or {}).get(p)
            if stage == "constrained" and n_comp == n_all:
                continue
            if stage == "keep" and not (t0 in q and q[t0] > 0 and compatible(t0, vectors[p])):
                continue
            if stage != "rest" and t0 in q and q[t0] > 0 and compatible(t0, vectors[p]):
                out[p] = t0; q[t0] -= 1; continue
            opts = [t for t in q if q[t] > 0 and compatible(t, vectors[p])] or [t for t in q if compatible(t, vectors[p])]
            w = np.array([max(q[t], 1e-6) for t in opts], dtype=float)
            t1 = opts[int(rng.choice(len(opts), p=w / w.sum()))]
            out[p] = t1; q[t1] -= 1
    return out
