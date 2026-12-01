"""Countable signs of a formula in a simulated patient's answers.

Two independent blind readings of 36 build interviews agreed with each other on pass / fail in 31 (86%), and what they failed
that the Kimi auditor passed was the same thing every time: a small word or tag carried through the interview ('a bit' in
fourteen to twenty answers, '...I'm fine' eleven times, 'It varies...', a closing 'It's so frustrating!'), sentences reused
word for word in different answers, and grading words as self-ratings ('mildly tense'). A model asked for a holistic verdict
does not count these; this module does.

  tic an n-gram (1-3 tokens; '<dots>' = an answer that opens with '...') whose share of the patient's answers is far
             above what the same n-gram has in other interviews (BACKGROUND: 95th percentile per n-gram over a round's build
             interviews) - 'a bit' is ordinary in two answers and a tic in fifteen
  reuse sentences of six or more words that occur in two or more different answers
  grading answers that use mild / mildly / moderate / moderately / severe / severely as a self-rating
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

W = re.compile(r"[a-z']+")
STOP1 = set("i a an the and or but so to of in on at for with that this is was are were be been have has had my me you it its "
            "not no yes just very do did can could as about there they he she his her we our i've i'm it's don't didn't haven't "
            "i'd that's than then when what how if up out all some any more most much many bit little few one two three four "
            "five six seven week weeks day days night nights morning mornings time times feel felt feeling like been being get got "
            "usual work home still really".split())
GRADING = re.compile(r"\b(mild|mildly|moderate|moderately|severe|severely)\b", re.I)
BACKGROUND_FILE = Path(__file__).with_name("tics_background.json")
_BG = None


def _answers(probe: list[dict]) -> list[str]:
    return [t["text"].strip().replace("’", "'") for t in probe if t["role"] == "patient" and t["text"].strip()]


def _grams(answer: str) -> set[str]:
    w = W.findall(answer.lower()); out = set()
    if answer.lstrip().startswith(("...", "…")):
        out.add("<dots>")
    for n in (1, 2, 3):
        for i in range(len(w) - n + 1):
            g = w[i:i + n]
            if n == 1 and g[0] in STOP1:
                continue
            if n > 1 and all(x in STOP1 for x in g) and " ".join(g) not in ("a bit", "a little", "just a", "not really", "i suppose", "i guess", "a bit of"):
                continue
            out.add(" ".join(g))
    return out


def shares(probe: list[dict]) -> dict[str, float]:
    A = _answers(probe); c = collections.Counter()
    for a in A:
        c.update(_grams(a))
    return {g: v / len(A) for g, v in c.items() if v >= 3} if A else {}


def build_background(probes: list[list[dict]], out: Path = BACKGROUND_FILE) -> dict:
    per = collections.defaultdict(list)
    for p in probes:
        for g, s in shares(p).items():
            per[g].append(s)
    n = len(probes); bg = {}
    for g, v in per.items():
        if len(v) >= max(5, n // 200):          # an n-gram seen in at least a few interviews; the rest count as 0
            v = sorted(v + [0.0] * (n - len(v))); bg[g] = round(v[int(0.95 * (n - 1))], 4)
    json.dump({"n_interviews": n, "p95": bg}, open(out, "w"))
    return bg


def background() -> dict:
    global _BG
    if _BG is None:
        _BG = json.load(open(BACKGROUND_FILE))["p95"] if BACKGROUND_FILE.exists() else {}
    return _BG


KIN = set("husband wife partner boyfriend girlfriend son sons daughter daughters child children kids mother father mum mom dad parents brother sister "
          "flatmate flatmates housemate housemates roommate roommates colleague colleagues boss neighbour neighbor friend friends".split())


def persona_words(demographics: dict | None) -> set[str]:
    """Words that belong to who the person is - job, household, family: a talkative patient who lives with her daughter says
    'my daughter' in a third of her answers and a pharmacist says 'pharmacy'; neither is a verbal tic."""
    w = set(KIN)
    for k in ("occupation", "lives with"):
        for t in W.findall(str((demographics or {}).get(k, "")).lower()):
            if len(t) > 3:
                w |= {t, t + "s", t.rstrip("s"), t[:-1] + "y" if t.endswith("ist") else t}
    return w


def measure(probe: list[dict], persona: set[str] | None = None) -> dict:
    A = _answers(probe); bg = background(); best = ("", 0.0, 0.0); persona = persona or set()
    for g, s in shares(probe).items():
        if persona and any(t in persona for t in g.split()) and all(t in persona or t in STOP1 for t in g.split()):
            continue                               # 'my daughter', 'pharmacy', 'the flatmate': the persona, not a tic
        ex = s - bg.get(g, 0.0)
        if ex > best[2] and s * len(A) >= 6:
            best = (g, s, ex)
    sent = collections.defaultdict(set)
    for i, a in enumerate(A):
        for s in re.split(r"(?<=[.!?])\s+", a):
            k = " ".join(W.findall(s.lower()))
            if len(k.split()) >= 6:
                sent[k].add(i)
    reuse = sum(1 for v in sent.values() if len(v) >= 2)
    return {"tic": best[0], "tic_share": round(best[1], 3), "tic_excess": round(best[2], 3), "reuse": reuse, "echo": echo(probe),
            "grading": sum(1 for a in A if GRADING.search(a)), "answers": len(A)}


def echo(probe: list[dict], n: int = 6) -> int:
    """Pairs of different answers that share a run of n words which is not in any interviewer question: the same example or
    clause told again inside other sentences ('woke around two in the morning and lay there for nearly an hour' in two
    answers), which the whole-sentence count misses. Three or more such pairs mark an
    interview as repetitive."""
    qg = set()
    for t in probe:
        if t["role"] == "interviewer":
            w = W.findall(t["text"].lower().replace("\u2019", "'")); qg |= {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    g = collections.defaultdict(set)
    for i, a in enumerate(_answers(probe)):
        w = W.findall(a.lower())
        for j in range(len(w) - n + 1):
            if tuple(w[j:j + n]) not in qg:
                g[tuple(w[j:j + n])].add(i)
    pairs = set()
    for v in g.values():
        if len(v) >= 2:
            v = sorted(v); pairs |= {(v[0], x) for x in v[1:]}
    return len(pairs)
