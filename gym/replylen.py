"""Candidate reply-length rules.
In-memory edit of a stored patient prompt, like --reply-words N: the sentence rule of the constraints is replaced, the
duplicate 'one or two sentences' line of the default productivity rule is removed, and the talkative type gets a matching
(shorter) definition. Nothing frozen changes.

  c one or two sentences, no more than 20 words
  d c + when asked to describe or give an example, one or two sentences more about that one thing 
  e usually one short sentence, at most 20 words; when asked to describe or give an example, two or three sentences
  f d + the same limit as a per-turn reminder (record['reminder']; the patient model sees it with every question)
  g d worded as a hard limit that comes before the other instructions (system prompt only)
Result of c / d / e: share of replies over 20 words under d -
Gemma 1.5%, Muse 8%, Qwen 19%, DeepSeek 47% (frozen rule: 39 / 27 / 45 / 70%); f and g test whether DeepSeek can be held.
"""
from __future__ import annotations

import re

from .population.factors import FACTORS

SENT = re.compile(r"^- Keep each reply to at most \d+ sentences unless your background says you talk at length\.$", re.M)
MID = FACTORS["productivity"]["levels"]["mid"]["rule"]
RULES = {
    "c": "Keep each reply to one or two sentences and no more than 20 words.",
    "d": ("Keep each reply to one or two sentences and no more than 20 words. When the interviewer asks you to describe something "
          "or to give an example, you may add one or two sentences about that one thing."),
    "e": ("Usually answer in one short sentence of at most 20 words. When the interviewer asks you to describe something or to give "
          "an example, answer in two or three sentences about that one thing."),
}
RULES["f"] = RULES["d"]
RULES["g"] = ("HARD LIMIT, before every other instruction: each reply is one or two sentences and never more than 20 words - count them "
              "and cut the reply short rather than go over. Only when the interviewer asks you to describe something or to give an "
              "example may you add one or two sentences about that one thing.")
REMIND = "Remember: one or two sentences, no more than 20 words - unless you were just asked to describe something or give an example."
# h: result of f / g on the same patients - share of replies over 20 / over 30 words, DeepSeek / Gemma / Muse / Qwen:
# d 47/23, 1/0, 8/3, 19/2; g 28/9, 1/0, 7/2, 9/1; f 5/1, 0/0, 5/0, 17/0 - but under f the median rose (Muse 10 -> 14, Qwen 12 -> 18):
# 'one or two sentences, no more than 20 words' repeated every turn reads as a length to fill. h = hard-limit wording (g) + a
# per-turn direction that is a cap only.
RULES["h"] = RULES["g"]
REMIND_H = "Remember the limit: 20 words at most - fewer is fine, a few words are often enough."
TALK = "Keep each reply to three or four sentences and under about 60 words."


def apply(records: list[dict], variant: str) -> list[dict]:
    out = []
    for r in records:
        r = dict(r); sp = r["system_prompt"]; m = str(r.get("manipulated"))
        assert SENT.search(sp), r["pid"]
        if m == "productivity=high":
            sp = SENT.sub("- " + TALK, sp)
            sp = sp.replace("you answer at length - usually four to six sentences - with", "you answer at length - usually three or four sentences - with")
            sp = sp.replace("Keep each answer under about 120 words and always finish your sentence.", "Keep each answer under about 60 words and always finish your sentence.")
        elif m == "productivity=low":
            sp = SENT.sub("- Keep each reply to a few words, as described above.", sp)
        else:
            sp = SENT.sub("- " + RULES[variant], sp)
            sp = sp.replace(f"- {MID}\n", "")       # the default 'one or two sentences' line, now part of the rule above
            if variant in ("f", "h"):
                r["reminder"] = (r.get("reminder") + " " if r.get("reminder") else "") + (REMIND if variant == "f" else REMIND_H)
        r["system_prompt"] = sp
        out.append(r)
    return out
