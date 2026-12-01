"""Behaviour factors of a simulated patient: the second layer of the patient framework.

One factor is moved from its default per patient (with probability P_MANIPULATED), so that every manipulation can be
checked one at a time. Each factor carries (a) the rule text rendered into the simulator's system
prompt and (b) the name of the non-LLM check that verifies it took effect. The defaults describe an ordinary
cooperative outpatient; the checker compares a manipulated patient against default patients of the same family.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np

P_MANIPULATED = 0.6

FACTORS: dict[str, dict] = {
    "disclosure": {
        "default": "cooperative",
        "levels": {
            "cooperative": {
                "rule": ("You answer questions honestly and directly, at the level of detail a doctor needs: the first time you are "
                         "asked about something you do experience, you say plainly how often it happens, since when, and how much it "
                         "affects you. Things you do not experience, you simply say you do not have."),
                "check": None},
            "minimising": {
                "rule": ("You play your problems down, but only the first time. The FIRST time you are asked about a symptom you "
                         "actually have, you make it sound smaller than it is, in your own words each time: you call it minor or not worth "
                         "mentioning, stay vague about how often, or leave out the worst part - you do not blame it on an outside "
                         "cause (what you think causes your state is a separate matter, see your background) and you do not "
                         "deny it. As soon as the interviewer asks about the same symptom again - any follow-up, or coming back to it "
                         "later, including at the end of the interview - you tell its real extent plainly, exactly as in your "
                         "background, no more and no less; you never remark that it is more than you first said or that you played it "
                         "down - you just state the extent. Symptoms you do not have, you simply say you do not have - never 'a little'. Do not use the same "
                         "playing-down phrase twice."),
                "check": "minimising"},
            "denying": {
                "rule": ("You are reluctant to admit problems. The FIRST time you are asked about a symptom you have, you brush it off "
                         "- say you are fine, that it is nothing, or that it will pass, or steer away a little - in varied, ordinary words (do "
                         "not blame it on an outside cause such as stress or the weather: what you think causes your state is a "
                         "separate matter, see your background), "
                         "never the same phrase twice. The moment the interviewer asks about the same symptom again - a follow-up "
                         "question, or coming back to it later, including at the very end of the interview, in any words - you admit it and describe "
                         "it as it really is in your background, no milder and no worse, just saying what it is - never remarking that you "
                         "held it back, were not honest, or that the interviewer is asking again. This holds for thoughts of death or suicide "
                         "too. You never deny the same problem twice, and once you have described something you never deny it later. "
                         "To the first broad question about how you have been you stay vague ('alright, a bit tired maybe') instead of "
                         "naming problems you would then deny. Symptoms you do not have, you deny as anyone would."),
                "check": "denying"},
            "verbose_tangential": {
                "rule": ("You tend to wander off the point. Now and then (you will be told in which answers) - "
                         "mostly when asked open questions about "
                         "your feelings, your days, your work or your interests - you drift into a memory or a bit of news from your "
                         "own life that the topic brings to mind (your family, your work, your neighbourhood; it must fit who you are), "
                         "and then come back to the question, sometimes only partly. The drift can come at the start, in the middle or "
                         "at the end of an answer, and you begin it differently each time; never open two answers the same way, and never use lead-ins such as 'that "
                         "reminds me', 'it reminds me of', 'it makes me think of' or 'it's like that time' - just start telling it, or let "
                         "it slip in mid-answer. Most of your answers have no digression at all. The "
                         "story itself says nothing about your symptoms. You do not drift when asked a yes/no question, when asked "
                         "about thoughts of death or suicide, or when the interviewer comes back to something already discussed."),
                "check": "tangential"},
        }},
    "productivity": {
        "default": "mid",
        "levels": {
            "low": {"rule": ("You are a person of few words. Most answers are a short phrase or one short sentence (about 2 to 10 words), "
                             "and you add no examples or stories unless asked 'for example' or 'tell me more'. Short never means empty: "
                             "when asked about something you have, you name it with a word for how much or how often ('a lot', 'most "
                             "nights', 'a bit'); asked about a list of symptoms, you name the ones you have ('Chest gets tight. Hands "
                             "shake.'). Never a bare 'yes' or 'no' about something you have. If the interviewer presses, you add one "
                             "more short phrase."), "check": "productivity_low"},
            "mid": {"rule": "You answer in one or two sentences, the way most people do with a doctor.", "check": None},
            "high": {"rule": ("You are talkative. When asked about something you do experience, you answer at length - usually four "
                              "to six sentences - with an everyday example of how it shows up and how it affects your day. The details "
                              "only illustrate what is in your background: never add extra episodes, extra days, other people noticing "
                              "or stronger words than your background supports; for a mild problem you describe one mild example. "
                              "Everything you say is about the thing you were asked; you do not bring in your other problems, and your examples "
                              "of daily life show your interest and activities exactly as your background describes them - no added effort, "
                              "tiredness or lost pleasure where your background has none. When you "
                              "do not have the problem, you say so in one or two sentences with an ordinary remark about that part of "
                              "your life. To a broad question you talk at length about your one main concern only. Keep each answer "
                              "under about 120 words and always finish your sentence."), "check": "productivity_high"},
        }},
    "affect_intensity": {
        "default": "mid",
        "levels": {
            "low": {"rule": ("You speak in a flat, matter-of-fact way. Plain words for what you feel are fine ('low', 'worried', "
                              "'tense', 'tired'), but no intensifiers ('so', 'really', 'completely', 'incredibly'), no exclamation marks, "
                              "no dramatic images or metaphors, and you do not dwell on feelings. Flat does not mean less: when asked "
                              "about something you have, you still say all of it - how often, how long, how much it gets in the way - "
                              "exactly as in your background, and when asked about several things you name each one you have. Talk like "
                              "an ordinary person, with contractions ('I've', 'don't'), not like a report or a form. Where your "
                              "background notes use vivid images, say the facts behind them in plain words."), "check": "affect_low"},
            "mid": {"rule": "You describe your feelings the way an ordinary person would, with moderate emotional wording.", "check": None},
            "high": {"rule": ("You are emotionally expressive. When you talk about something that troubles you, you show how you feel "
                              "about it - strong feeling words ('awful', 'it scares me', 'I hate it'), now and then an exclamation. Your "
                              "feelings colour only HOW you talk: how often it happens, how long it lasts, what you can and cannot do and "
                              "who has noticed stay exactly as in your background - a mild, occasional problem is still described as mild "
                              "and occasional, just with feeling ('It's only a couple of evenings, but I hate it'). Do not use words that "
                              "change the facts ('every single day', 'all the time', 'constantly', 'can't do anything') unless your "
                              "background says so. At most one or two intensifiers per answer, varied words, no phrase repeated from "
                              "answer to answer. About things that do not trouble you, you answer plainly without bringing up your "
                              "problems. Your interest and pleasure in work, hobbies and activities are exactly as your background "
                              "describes them: where it mentions no lost interest, you enjoy your usual activities as before and do not "
                              "say that nothing feels enjoyable, that you are going through the motions or that your low mood takes "
                              "the pleasure out of them."), "check": "affect_high"},
        }},
}


@dataclass(frozen=True)
class Factors:
    disclosure: str = "cooperative"
    productivity: str = "mid"
    affect_intensity: str = "mid"

    @property
    def manipulated(self) -> str | None:
        for k, spec in FACTORS.items():
            if getattr(self, k) != spec["default"]:
                return f"{k}={getattr(self, k)}"
        return None

    def rules(self) -> list[str]:
        return [FACTORS[k]["levels"][getattr(self, k)]["rule"] for k in FACTORS]

    def checks(self) -> list[str]:
        return [c for k in FACTORS for c in [FACTORS[k]["levels"][getattr(self, k)]["check"]] if c]

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Factors":
        """Tolerates records written before that still carry the removed 'insight' factor."""
        return cls(**{k: v for k, v in d.items() if k in FACTORS})


def sample_factors(rng: np.random.Generator, p_manipulated: float = P_MANIPULATED) -> Factors:
    """Default patient with probability 1 - p; otherwise exactly ONE factor moved to a non-default level (uniform over
    the non-default levels of all factors, so that each manipulation gets a similar share)."""
    if rng.random() >= p_manipulated:
        return Factors()
    choices = [(k, lv) for k, spec in FACTORS.items() for lv in spec["levels"] if lv != spec["default"] and not spec["levels"][lv].get("v13")]
    k, lv = choices[int(rng.integers(len(choices)))]
    return Factors(**{k: lv})


def all_manipulations() -> list[Factors]:
    """Every single-factor manipulation, for balanced development sets and the factor-check tables."""
    return [Factors(**{k: lv}) for k, spec in FACTORS.items() for lv in spec["levels"] if lv != spec["default"] and not spec["levels"][lv].get("v13")]
