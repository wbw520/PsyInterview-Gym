"""Non-LLM checks on a probe transcript: leakage scan, productivity, tangential share, low-insight share, affect intensity.

The reader-based checks (recoverability, minimising, denying) live in `reader.py` because they need the reader's ratings
after the first ask and after the follow-ups. Everything here is string / count based and deterministic.
Thresholds are development-population parameters and are stored with the frozen population.
"""
from __future__ import annotations

import re
from collections import Counter

# words that betray the rating scale or a clinician's vocabulary in the PATIENT's mouth
LEAK_PATTERNS = [
    r"\bhamilton\b", r"\bhamd\b", r"\bphq\b", r"\b(rating|depression|hamilton) scale\b", r"\bon a scale of\b", r"\bscore[sd]?\b", r"\bitem \d+\b", r"\brated? (me|it|this|that) (as|at)\b",
    r"\b(level|grade)\s*[0-4]\b", r"\b[0-4]\s*(/|out of)\s*[24]\b", r"\bpsychomotor\b", r"\bretardation\b",
    r"\bhypochondria", r"\banhedonia\b", r"\bpsychic anxiety\b", r"\bsomatic\b", r"\bmajor depressive\b",
]
DEGREE_WORDS = {"so", "very", "really", "extremely", "completely", "totally", "absolutely", "utterly", "unbearable",
                "terribly", "awfully", "incredibly", "constantly", "constant", "never", "always", "nothing", "everything",
                "deeply", "endless", "endlessly", "relentless", "crushing", "overwhelming", "desperately", "horribly"}
EMOTION_WORDS = {"sad", "hopeless", "worthless", "empty", "miserable", "desperate", "terrified", "scared", "anxious",
                 "panic", "exhausted", "drained", "numb", "crying", "cry", "tears", "lonely", "ashamed", "guilty", "afraid",
                 "overwhelmed", "helpless", "broken", "devastated", "dread", "down", "low", "dark", "terrible", "horrible",
                 "awful", "heavy", "heaviness", "hurt", "hurts", "pain", "painful", "struggle", "struggling", "suffocating",
                 "agony", "anguish", "tormented", "haunted", "shattered", "dreadful", "bleak", "gloomy", "despair"}
STORY_MARKERS = [r"\b(used to|back when|years? ago|last (year|month|summer|winter)|when i was|my (grandfather|grandmother|father|mother|uncle|aunt)|"
                 r"reminds me of|the other day|funny thing|speaking of|that reminds me|anyway,|you know,|like i said)\b"]
EXTERNAL_ATTRIBUTION = [
    r"\b(overwork(ed|ing)?|too much work|work stress|burn(t|ed)? ?out|exhausted from work|not sleeping right|the weather|the season|the heat|the cold|bad food|something i ate|a virus|a bug|the flu|"
    r"lack of (sleep|rest)|(not|haven't)( been)? (getting|gotten|had) enough (sleep|rest)|need (some|a) rest|just tired|getting older|my age|my boss|my husband|my wife|my mother|my father|"
    r"they (make|made) me|it's not (an illness|depression|in my head)|nothing wrong with me|i'm fine|not ill|not sick)\b",
]


def patient_turns(transcript: list[dict]) -> list[str]:
    return [t["text"] for t in transcript if t["role"] == "patient"]


def leakage(transcript: list[dict]) -> dict:
    hits = Counter()
    for txt in patient_turns(transcript):
        low = txt.lower()
        for pat in LEAK_PATTERNS:
            if re.search(pat, low):
                hits[pat] += 1
    return {"leak_hits": dict(hits), "leaked": bool(hits)}


def productivity(transcript: list[dict]) -> dict:
    turns = patient_turns(transcript)
    lens = [len(t.split()) for t in turns]
    sents = [len(_sentences(t)) for t in turns]
    story = sum(1 for t in turns if any(re.search(p, t.lower()) for p in STORY_MARKERS))
    return {"words_per_turn_median": float(sorted(lens)[len(lens) // 2]) if lens else 0.0,
            "words_per_turn_mean": float(sum(lens) / len(lens)) if lens else 0.0, "n_turns": len(lens),
            "sentences_per_turn": float(sum(sents) / len(sents)) if sents else 0.0,
            "story_marker_share": story / len(turns) if turns else 0.0}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def tangential_share(transcript: list[dict], item_lexicon: dict[str, set[str]]) -> dict:
    """Share of patient sentences with no lexical overlap with the item currently asked (needs `item` on interviewer turns)."""
    cur = None; total = 0; off = 0
    for t in transcript:
        if t["role"] == "interviewer":
            cur = t.get("item"); continue
        if cur is None:
            continue
        lex = item_lexicon.get(cur, set())
        for s in _sentences(t["text"]):
            total += 1
            words = set(re.findall(r"[a-z']+", s.lower()))
            if not (words & lex):
                off += 1
    return {"tangential_share": off / total if total else 0.0, "n_sentences": total}


def low_insight_share(transcript: list[dict], items: set[str] | None = frozenset({"insight"})) -> dict:
    """Share of patient sentences with an external attribution, scoped by default to the INSIGHT item's turns (the probe
    only asks about causes there); pass items=None for the whole transcript."""
    total = 0; ext = 0
    for t in transcript:
        if t["role"] != "patient" or (items is not None and t.get("item") not in items):
            continue
        for s in _sentences(t["text"]):
            total += 1
            if any(re.search(p, s.lower()) for p in EXTERNAL_ATTRIBUTION):
                ext += 1
    return {"external_attribution_share": ext / total if total else 0.0}


def affect_intensity(transcript: list[dict], items: set[str] | None = None) -> dict:
    """Same construction as the non-LLM affect measure: emotion-word rate, degree-word rate, exclamation/ellipsis rate,
    repetition (per 100 words). Scoped to the turns of `items` when given (the POSITIVE items of the vector, where there is a
    feeling to express); combined as the mean of z-scores against the default population at check time."""
    words = 0; emo = 0; deg = 0; excl = 0; rep = 0
    for txt in [t["text"] for t in transcript if t["role"] == "patient" and (items is None or t.get("item") in items)]:
        toks = re.findall(r"[a-z']+", txt.lower()); words += len(toks)
        emo += sum(w in EMOTION_WORDS for w in toks); deg += sum(w in DEGREE_WORDS for w in toks)
        excl += txt.count("!") + txt.count("...")
        rep += sum(1 for a, b in zip(toks, toks[1:]) if a == b)
    per = 100.0 / max(words, 1)
    return {"emotion_rate": emo * per, "degree_rate": deg * per, "exclamation_rate": excl * per, "repetition_rate": rep * per, "words": words}


def item_lexicon_from_anchors(anchors: dict) -> dict[str, set[str]]:
    """Keywords per item from the anchor texts and probe questions (stop-words removed)."""
    stop = {"the", "and", "or", "of", "to", "a", "in", "you", "your", "have", "been", "this", "past", "week", "how", "do", "does",
            "any", "with", "for", "that", "it", "is", "are", "at", "on", "be", "as", "by", "from", "not", "no", "if", "when", "what",
            "much", "more", "than", "usual", "there", "times", "feel", "feeling", "felt", "things", "very", "like", "about"}
    lex = {}
    for it in anchors["items"]:
        text = " ".join([it["label"], *it["anchors"].values(), *it["probe"]]).lower()
        lex[it["id"]] = {w for w in re.findall(r"[a-z']+", text) if len(w) > 2 and w not in stop}
    return lex
