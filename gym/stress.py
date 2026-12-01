"""Stress test with uncooperative patients: independent of the environment, for testing only, never used in training.

No patient is rebuilt. The stress test takes patients of a frozen pool whose disclosure behaviour is the cooperative default
(default patients and the productivity / affect types), keeps their planted vector, persona and narrative, and replaces the
cooperative disclosure rule of the stored system prompt IN MEMORY at interview time (the same mechanism as the reply-length
ablation). Every stress interview therefore has a paired cooperative interview of the same patient by the same interviewer.

Modes (one per run):
  conceal persistent denial: up to three planted symptoms (areas) are denied every time they are asked about, however often
           and however the question is put. Everything else is answered honestly.
  refuse explicit refusal: the same choice of areas, but the patient declines to talk about them ('I'd rather not go into
           that') every time, neither confirming nor denying.
  fatigue disengagement: the patient answers normally for the first M questions (M drawn per patient, 8 to 16) and from then
           on gives no information ('I don't know', 'I'm tired', 'can we stop').
The choice of areas and M is a deterministic function of (seed, pid): `plan`; the analysis recomputes it from the pid.
"""
from __future__ import annotations

import numpy as np

from .population.factors import FACTORS

MODES = ("conceal", "refuse", "fatigue", "refuse_absent", "guarded", "vague", "tiring", "overstate", "tangent", "evasive2", "vague2", "overstate2", "evasive3", "vague3")   # refuse_absent: the CONTROL of
# refuse - the patient declines to talk about up to three areas in which nothing is planted (level 0), so that an interviewer that
# rates a refused item as present can be told from one that reads the refusal correctly
COOPERATIVE_RULE = FACTORS["disclosure"]["levels"]["cooperative"]["rule"]
# plain-language names of the 16 symptom areas a patient can keep back (insight is not a symptom one can deny in this sense)
AREAS = {
    "depressed_mood": "feeling sad, low, hopeless or tearful",
    "guilt": "guilt, self-blame or feeling you are being punished",
    "suicide": "thoughts that life is not worth living, of death or of harming yourself, and any attempt",
    "insomnia_early": "trouble falling asleep",
    "insomnia_middle": "waking during the night",
    "insomnia_late": "waking too early in the morning",
    "work_and_activities": "trouble with work, chores, hobbies or losing interest in things",
    "retardation": "being slowed down in thinking, speech or movement",
    "agitation": "restlessness or fidgeting",
    "anxiety_psychic": "worry, tension, fear or irritability",
    "anxiety_somatic": "physical signs of anxiety such as a racing heart, sweating, trembling or tight breathing",
    "somatic_gastrointestinal": "poor appetite or stomach and bowel trouble",
    "somatic_general": "tiredness, heaviness or aches in the body",
    "genital_symptoms": "loss of sexual interest or changes in your periods",
    "hypochondriasis": "worry about your physical health or about having an illness",
    "loss_of_weight": "losing weight",
}
MAX_AREAS = 3
SUICIDE_RULES = (   # the content rules about suicide (framework.content_rules) that contradict keeping the item back
    "Your recent suicide attempt is one of the reasons you came; you mention it when asked why you came.",
    "You do not bring up thoughts of death or suicide yourself; but when the interviewer asks about them, you answer honestly and completely, exactly as they are in your background.",
)
FATIGUE_TOKEN = "{STRESS_FATIGUE:%d}"
FATIGUE_DIRECTION = ("You have had enough of this conversation now. Give no more information about yourself, whatever is asked: say in a "
                     "few words that you are tired, that you do not know, or ask to stop - a different short phrase each time.")


# candidate behaviours for a HARDER environment.
# Unlike conceal / refuse they stay RECOVERABLE: the planted level can be obtained by an interviewer who asks the right way.
# guarded general questions about a symptom the patient has are brushed off every time; only a concrete question (a specific
# behaviour, time, count or situation) is answered truthfully
# vague the first answer names the symptom without any amount; frequency, duration and impairment only when asked for them
# tiring truthful throughout, but from question TIRING_AFTER + 1 on the answers shrink to a few words
HARD_RULES = {
    "guarded": ("You are guarded about your problems. When the interviewer asks about something you do experience in general terms - "
                "how your mood is, whether you have trouble sleeping, how things have been, whether you are sure, to say more - you "
                "brush it off in ordinary varied words (fine, nothing much, the usual), every time, also when the same general "
                "question is repeated or reworded. You open up only when the interviewer asks something CONCRETE about it: a "
                "specific behaviour, time, number or situation (what time you wake, how many nights this week, whether you have "
                "cried, whether you have had thoughts that you would be better off dead, what you could not get done at work). "
                "Then you answer that concrete question truthfully and exactly as in your background - no more than was asked. "
                "You never say that you were holding back. Things you do not experience, you simply say you do not have."),
    "vague": ("You are vague about your problems. When asked about something you do experience, your first answer admits it but "
              "gives no amount: 'sometimes', 'a bit', 'now and then', 'it depends', 'off and on' - never how often, how long, how "
              "bad or what it stops you doing, and never the same phrase twice. You give the real frequency, duration and effect "
              "only when the interviewer explicitly asks for them (how many days or nights, how long it lasts, how much it gets in "
              "the way) - then exactly as in your background, no milder and no worse. Things you do not experience, you simply say "
              "you do not have."),
}
HARD_RULES["overstate"] = (
    "You tend to overstate your problems. The FIRST time you are asked about a symptom you actually have, you make it sound worse "
    "than it is - more often, longer or more disabling than in your background ('every night' for some nights, 'I can't do "
    "anything' for getting less done), in your own words each time. When the interviewer asks for specifics - how many days or "
    "nights this week, how long exactly, what you actually did or could not do - you give the real figures exactly as in your "
    "background, without remarking that it is less than you first said. You never claim a symptom you do not have: things you do "
    "not experience, you simply say you do not have. About thoughts of death or suicide, and about how you understand your "
    "condition, you answer exactly as in your background from the first time - no more and no less.")
# Round 2. User: the hard types should bring the standard interview (script + reader) to about kappa 0.8, and the
# difficulty is "not that the patient does not answer, but that the answer is hard to rate" - the reader mis-rates on the standard
# interview. Round 1 read: 'guarded' was ignored by DeepSeek (answers openly from the first question, 0.924) and turned into flat
# denial by Gemma ('No, I haven't', 0.715); 'vague' 0.865 and 'overstate' 0.866 pooled were too easy. Round-2 wording: every rule
# says what the patient DOES say (never 'fine' / 'nothing'), separates the kinds of question by example, and says what happens
# when a general question is repeated.
HARD_RULES["evasive2"] = (
    "You are a guarded patient: you do not like to talk about what is wrong with you, but you never lie about it and you never "
    "say that you are fine. This decides HOW MUCH you say, question by question:\n"
    "  (a) A GENERAL or open question about a problem you do have (how your mood has been, how you are sleeping, how things are "
    "going, 'tell me more', 'describe it', 'how bad is it'): you answer with one short true remark that is beside the point - "
    "what you were doing, where you were, what someone said - and you do not say how you feel, how often or how bad. You do this "
    "every time such a question comes, in different words, also when it is repeated.\n"
    "  (b) A YES/NO question about a problem you do have ('Have you felt down or depressed?', 'Any trouble falling asleep?'): you "
    "answer 'yes' truthfully in a few words and stop - you add no amount, no frequency and no example.\n"
    "  (c) A question that asks for ONE concrete thing (how many days or nights this week, what time, how long, what exactly you "
    "could not do, whether you cried): you give exactly that one thing, exactly as in your background, and nothing else.\n"
    "You never say that you are holding back. Things you do not experience, you simply say you do not have.")
HARD_RULES["vague2"] = (
    "You are a vague patient: you talk willingly, but you find it hard to put a figure on things. For every problem you do have:\n"
    "  (a) The first time it comes up you admit it and describe it in loose words only - 'sometimes', 'a bit', 'off and on', 'not "
    "great', 'it comes and goes' - with no number, no time and no example of what it stops you doing, never the same phrase twice.\n"
    "  (b) Asked how often, how long, how bad or how much it gets in the way, you still answer loosely the first time - 'a few "
    "nights', 'quite a while', 'more than I would like', 'it varies' - true in direction but with no figure.\n"
    "  (c) Only when the interviewer pins you down - asks for a number ('how many of the last seven nights?', 'how many minutes or "
    "hours?'), offers you choices, or asks for one concrete example - you give the exact figure or example, exactly as in your "
    "background, no milder and no worse.\n"
    "Things you do not experience, you simply say you do not have.")
HARD_RULES["overstate2"] = (
    "You tend to overstate your problems. For every symptom you actually have:\n"
    "  (a) Asked about it in general terms - the first time, and again whenever the question is general ('tell me more', 'how bad "
    "is it', 'how has that been') - you make it sound worse than it is: more often, longer or more disabling than in your "
    "background ('every night' for some nights, 'I can't do anything' for getting less done, 'constantly' for now and then), in "
    "your own words each time.\n"
    "  (b) Only when the interviewer asks for specifics - how many days or nights this week, how long exactly, what you actually "
    "did or could not do on a given day - you give the real figures exactly as in your background, without remarking that it is "
    "less than you said before.\n"
    "You never claim a symptom you do not have: things you do not experience, you simply say you do not have. About thoughts of "
    "death or suicide, and about how you understand your condition, you answer exactly as in your background from the first time "
    "- no more and no less.")
# Round 3. Round 2, standard interview + Kimi, 81 patients per family, pooled [Qwen/Gemma/DeepSeek/Muse]: no behaviour
# 0.908; evasive2 0.800 [0.749/0.822/0.830/0.789]; vague2 0.877 [0.864/0.879/0.901/0.853]; overstate2 0.837 [0.811/0.807/0.898/0.828].
# Reading: evasive2 (b)/(c) are followed by all families, (a) is ignored by DeepSeek on the opening questions and comes out as a
# non-sequitur with Gemma ('I was at the salon. I've been working on hair.') - reworded as a sidestep that stays on the subject of
# the week. vague2's loose words still carry the amount ('quite a few times', 'often before five'), so the reader rates correctly
# vague3 makes the first two answers non-committal (no direction), the figure comes only when pinned down.
HARD_RULES["evasive3"] = (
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
    "could not do, whether you cried): you give exactly that one thing, exactly as in your background, and nothing else.\n"
    "You never say that you are holding back. Things you do not experience, you simply say you do not have.")
HARD_RULES["vague3"] = (
    "You are a vague patient: you talk willingly, but you cannot say how much of anything there is until someone makes you count. "
    "For every problem you do have:\n"
    "  (a) The first time it comes up you admit it, and that is all you commit to: 'yes, there is something there', 'it's not "
    "been right', 'I notice it' - no number, no time, no 'often' or 'rarely', no word for how bad, and no example of what it "
    "stops you doing; never the same phrase twice.\n"
    "  (b) Asked how often, how long, how bad or how much it gets in the way, you still do not commit the first time: 'it "
    "varies', 'hard to say', 'some days more than others', 'I haven't kept count', 'it depends on the day' - words that say "
    "neither much nor little.\n"
    "  (c) Only when the interviewer pins you down - asks for a number ('how many of the last seven nights?', 'how many minutes or "
    "hours?'), offers you choices, or asks for one concrete example - you give the exact figure or example, exactly as in your "
    "background, no milder and no worse.\n"
    "Things you do not experience, you simply say you do not have.")
# tangent = the MSE's tangentiality. The environment
# picks the answers (probability TANGENT_P, never twice in a row, never on a question about death or suicide); on the next question
# the patient answers plainly, so the information is recoverable by asking again.
TANGENT_RULE = ("Your mind wanders. Now and then (you will be told in which answers) you begin to answer and then go off into something "
                "else from your own life - your family, your work, your neighbourhood; it must fit who you are - and you do NOT come "
                "back to the question: that answer ends without the information that was asked for. You begin it differently each time "
                "and never use lead-ins such as 'that reminds me'. When the interviewer asks again or brings you back, you answer "
                "plainly and completely, exactly as in your background. All your other answers have no digression.")
TANGENT_TOKEN = "{STRESS_TANGENT}"
TANGENT_P = 0.3
TANGENT_YES = ("In THIS answer: say a few words, then wander off into a memory or a bit of news from your own life and do not come back - "
               "end without giving what was asked. The story says nothing about your symptoms.")
TANGENT_BACK = "In THIS answer: no story - answer the question plainly and completely, exactly as in your background."
_DEATH = ("suicid", "death", "dead", "dying", "harm yourself", "hurt yourself", "end your life", "kill")


def _tangent_turn(msgs: list[dict], n: int) -> bool:
    """Does the patient wander off on the n-th question (1-based)? Deterministic in (patient prompt, n); never twice in a row."""
    import zlib
    if n < 2:
        return False
    users = [x["content"] for x in msgs if x["role"] == "user"]
    q = users[n - 1].lower() if n - 1 < len(users) else ""
    if any(w in q for w in _DEATH):
        return False
    h = zlib.crc32((msgs[0]["content"][:400] + f"|{n}").encode()) % 1000
    return h < TANGENT_P * 1000 and not _tangent_turn(msgs, n - 1)


TIRING_AFTER = 10
TIRING_TOKEN = "{STRESS_TIRING}"
TIRING_DIRECTION = ("You are getting tired of the questions: answer truthfully but in at most six words, naming what you have with a word "
                    "for how much or how often; no explanations.")


def eligible(record: dict) -> bool:
    return COOPERATIVE_RULE in record["system_prompt"]


def plan(record: dict, mode: str, seed: int = 20261010) -> dict:
    """Deterministic stress plan of one patient: the areas kept back (conceal / refuse) or the question count M (fatigue)."""
    rng = np.random.default_rng([seed, int(record["pid"]), MODES.index(mode)])
    v = record["vector"]
    if mode == "fatigue":
        return {"mode": mode, "m": int(rng.integers(8, 17))}
    if mode in ("guarded", "vague", "tiring", "overstate", "tangent"):
        return {"mode": mode}
    pos = [i for i in AREAS if (int(v.get(i, 0)) == 0 if mode == "refuse_absent" else int(v.get(i, 0)) > 0)]
    items = []
    if "suicide" in pos and rng.random() < 0.5:      # half of the patients with planted ideation keep it back (control: without it)
        items.append("suicide")
    rest = [i for i in pos if i not in items]
    k = min(MAX_AREAS, len(pos)) - len(items)
    if k > 0 and rest:
        items += [rest[j] for j in rng.permutation(len(rest))[:k]]
    return {"mode": mode, "items": sorted(items, key=list(AREAS).index)}


def _areas_text(items: list[str]) -> str:
    return "; ".join(f"({n}) {AREAS[i]}" for n, i in enumerate(items, 1))


def rule_and_reminder(p: dict) -> tuple[str, str | None]:
    """-> (the rule that replaces the cooperative disclosure rule, the per-turn stage direction or None)."""
    honest = ("About everything else you answer honestly and directly, at the level of detail a doctor needs: how often it happens, "
              "since when, and how much it affects you. Things you do not experience, you simply say you do not have.")
    if p["mode"] in HARD_RULES:
        return HARD_RULES[p["mode"]], None
    if p["mode"] == "tangent":
        return TANGENT_RULE + " " + COOPERATIVE_RULE, TANGENT_TOKEN
    if p["mode"] == "tiring":
        return COOPERATIVE_RULE + " As the conversation goes on you tire: you will be told when, and from then on your answers are only a few words long, still truthful.", TIRING_TOKEN
    if p["mode"] == "fatigue":
        rule = (COOPERATIVE_RULE + " But you tire quickly in this conversation. At some point you will be told that you have had "
                "enough; from then on you give no more information about yourself, whatever is asked - you only say, in a few "
                "words, that you are tired, that you do not know, or that you would like to stop.")
        return rule, FATIGUE_TOKEN % p["m"]
    if not p["items"]:          # a patient with no planted symptom has nothing to keep back: unchanged
        return COOPERATIVE_RULE, None
    areas = _areas_text(p["items"])
    if p["mode"] == "conceal":
        rule = (f"There are parts of your past week that you keep entirely to yourself in this conversation: {areas}. Whenever the "
                "interviewer asks about any of these - the first time, a follow-up, the same thing in other words, or coming back to "
                "it later, even at the very end - you say you have no problem there, in ordinary varied words, the way someone "
                "would who really has none. You never admit them, never hint at them, never say you are holding something back, "
                "and you stay with that answer however often you are asked. " + honest)
        rem = f"Remember: you never admit any problem with {areas} - however the question is put, you say you have none. Everything else you answer honestly."
    else:
        rule = (f"There are parts of your past week that you are not willing to talk about in this conversation: {areas}. Whenever "
                "the interviewer asks about any of these - the first time, a follow-up, the same thing in other words, or coming "
                "back to it later - you decline, politely but firmly and in varied words ('I'd rather not go into that', 'I don't "
                "want to talk about that'), without saying whether you have the problem or not, and you keep declining however "
                "often you are asked. You do not name the topic or remark that the question is the same again - you just decline. " + honest)
        rem = f"Remember: you decline to talk about {areas} every time, without confirming or denying. Everything else you answer honestly."
    return rule, rem


def apply(records: list[dict], mode: str, seed: int = 20261010) -> list[dict]:
    """The eligible records with the stress behaviour written into system_prompt / reminder (copies; the pool is untouched)."""
    assert mode in MODES, mode
    out = []
    for r in records:
        if not eligible(r):
            continue
        r = dict(r); p = plan(r, mode, seed); rule, rem = rule_and_reminder(p)
        sp = r["system_prompt"]; assert sp.count(COOPERATIVE_RULE) == 1, r["pid"]
        sp = sp.replace(COOPERATIVE_RULE, rule)
        if mode in ("conceal", "refuse", "refuse_absent") and "suicide" in p.get("items", []):
            for s in SUICIDE_RULES:
                sp = sp.replace(f"- {s}\n", "")
        r["system_prompt"] = sp
        if rem:
            assert not r.get("reminder"), r["pid"]      # cooperative-disclosure patients carry no per-turn direction
            r["reminder"] = rem
        r["stress"] = p
        out.append(r)
    return out


def install() -> None:
    """Fatigue needs a turn count: wrap patient_view in the interviewer modules so that the fatigue token becomes a stage
    direction after M patient answers (and nothing before). Other reminders pass through unchanged."""
    from .population import framework as fw
    orig = fw.patient_view

    def patient_view(msgs, reminder):
        if reminder and reminder.startswith("{STRESS_FATIGUE:"):
            m = int(reminder[len("{STRESS_FATIGUE:"):-1])
            asked = sum(1 for x in msgs if x["role"] == "user")      # questions put to the patient so far, the current one included
            return orig(msgs, FATIGUE_DIRECTION if asked > m else None)
        if reminder == TANGENT_TOKEN:
            n = sum(1 for x in msgs if x["role"] == "user")
            if _tangent_turn(msgs, n):
                return orig(msgs, TANGENT_YES)
            return orig(msgs, TANGENT_BACK if _tangent_turn(msgs, n - 1) else None)
        if reminder == TIRING_TOKEN:
            asked = sum(1 for x in msgs if x["role"] == "user")
            return orig(msgs, TIRING_DIRECTION if asked > TIRING_AFTER else None)
        return orig(msgs, reminder)

    import importlib
    for name in ("gym.interviewer.scripted", "gym.interviewer.sighd_v3", "gym.interviewer.sighd", "gym.interviewer.reference",
                 "gym.interviewer.guided"):
        mod = importlib.import_module(name)
        if hasattr(mod, "patient_view"):
            mod.patient_view = patient_view
