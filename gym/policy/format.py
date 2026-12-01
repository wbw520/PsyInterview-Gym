"""Policy turn format v1: what the trained interviewer reads and writes.

An episode is one chat. The system prompt states the task, the 17 items and the format; the first user message opens the
interview and states the question budget; every later user message is the patient's reply, verbatim. Each assistant turn is

    <belief>{"guilt": 1}</belief> items the policy can now rate from what was said since its last note
    <ask item="work_and_activities" act="screen">How have you been spending your time this past week?</ask>

or, to finish,

    <belief>{"insight": 0}</belief>
    <stop/>
    <ratings>{"depressed_mood": 2,... all 17 items...}</ratings>

(act, target item, utterance) or STOP, then the final item ratings. The belief notes are deltas: the
running per-item belief state is their union, kept in the context and in `Belief`. The chat template is plain ChatML
(chatml.jinja) in training and in serving, so that the tokens the policy is trained on are exactly the tokens it is prompted
with (the stock Qwen3.5 template renders the last assistant turn with a think block and earlier ones without).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..interviewer.turn_rules import MAX_AREAS, MAX_WORDS, validate_turn
from ..population.framework import ANCHORS

ITEMS = [(it["id"], int(it["range"])) for it in ANCHORS["items"]]
NAMES = [n for n, _ in ITEMS]
RANGE = dict(ITEMS)
ACTS = ("open", "screen", "probe")
MAX_Q = 30                 # default question budget at evaluation (the prompted reference interviewers use 30)
BUDGETS = (30, 40, 50)     # budgets stated in the episode header during training; the header only upper-bounds the interview
CHAT_TEMPLATE = Path(__file__).with_name("chatml.jinja")

_ITEM_LINES = "\n".join(f"- {it['id']}: {it['label']}, 0-{it['range']}" for it in ANCHORS["items"])
# Prompt version (environment variable GYM_PROMPT_VERSION, read when the module is imported; it must be the same when the SFT
# data are built, when GRPO data are built and when the policy is run):
# v1: one question per turn.
# v2: closely related items may be asked together in one natural question.
# v4: v2's joint rule with the teacher's length sentence ('most
# questions need fewer than 25 words, none more than 40') in place of 'at most {MAX_WORDS} words', and the 40-word check
# whatever GYM_MAX_WORDS says. v1-v3 keep 'at most {MAX_WORDS} words'.
# Topics whose items may share one question (prompt v2; at most three items in a turn). v8 (the first groups -
# sleep trio and three pairs - were too weak to shorten an interview): four topics of two or three items; depressed mood, guilt,
# suicide, somatic anxiety and the sexual item are always asked on their own.
JOINT_GROUPS = (("insomnia_early", "insomnia_middle", "insomnia_late"),
                ("somatic_gastrointestinal", "loss_of_weight", "somatic_general"),
                ("anxiety_psychic", "hypochondriasis"),      # somatic anxiety stays single: asked jointly, its symptom list is
                                                             # cut short and mild forms are missed (pilot _v8a: 32% under-rated)
                ("work_and_activities", "retardation", "agitation"))
PROMPT_VERSION = os.environ.get("GYM_PROMPT_VERSION", "v1")
# Joint-question rule of the ENVIRONMENT (GYM_JOINT_RULE; exploration variants of, user: 'explore - on top of the
# existing teacher, lift the restriction; the model can learn to join across groups'). The blind rating of found
# three of the four topics judged as asking too much at once (only the sleep question acceptable).
# groups only within JOINT_GROUPS
# free any two or three different items in one question (the turn rule - words, symptom areas - still applies)
# sleep only the sleep topic
JOINT_RULE = os.environ.get("GYM_JOINT_RULE", "groups")
assert JOINT_RULE in ("groups", "free", "sleep"), JOINT_RULE
_QUESTION_RULE = {
    "v1": f"one question per turn, at most {MAX_WORDS} words, touching at most {MAX_AREAS} symptom areas, in plain conversational English. Never ask the patient for a score.",
    "v2": f"one question per turn, at most {MAX_WORDS} words, touching at most {MAX_AREAS} symptom areas, in plain conversational English. "
          "Items of the same topic (two or three of them) may be asked about together in ONE natural question; ITEM_ID then names them joined by '+', "
          "for example item=\"insomnia_early+insomnia_middle+insomnia_late\". The topics: "
          + "; ".join(" + ".join(g) for g in JOINT_GROUPS) + ". Items of different topics are never joined. Never ask the patient for a score.",
    # v3 / v2s: the v2 format with another joint rule (GYM_JOINT_RULE free / sleep); used on policies trained with v2.
    # v3 keeps v2's list of topics: a first wording without it (one sleep example only) made the trained policy join the
    # sleep items alone - the policy joins what the prompt names.
    "v3": f"one question per turn, at most {MAX_WORDS} words, touching at most {MAX_AREAS} symptom areas, in plain conversational English. "
          "Items of the same topic (two or three of them) may be asked about together in ONE natural question; ITEM_ID then names them joined by '+', "
          "for example item=\"insomnia_early+insomnia_middle+insomnia_late\". The topics: "
          + "; ".join(" + ".join(g) for g in JOINT_GROUPS) + ". Other items that belong together in conversation may be joined in the same way; "
          "never more than three items in a question. Never ask the patient for a score.",
    "v2s": f"one question per turn, at most {MAX_WORDS} words, touching at most {MAX_AREAS} symptom areas, in plain conversational English. "
           "The three sleep items may be asked about together in ONE natural question; ITEM_ID then names them joined by '+', "
           "for example item=\"insomnia_early+insomnia_middle+insomnia_late\". No other items are joined. Never ask the patient for a score.",
    "v4": f"one question per turn, touching at most {MAX_AREAS} symptom areas, in plain conversational English. Keep it short: most "
          "questions need fewer than 25 words, none more than 40. "
          "Items of the same topic (two or three of them) may be asked about together in ONE natural question; ITEM_ID then names them joined by '+', "
          "for example item=\"insomnia_early+insomnia_middle+insomnia_late\". The topics: "
          + "; ".join(" + ".join(g) for g in JOINT_GROUPS) + ". Items of different topics are never joined. Never ask the patient for a score.",
    # v4s / v4f: v4 with the joint rule of v2s (sleep
    # only, GYM_JOINT_RULE=sleep) and of v3 (free joining, GYM_JOINT_RULE=free) - the length sentence of v4 unchanged
    "v4s": f"one question per turn, touching at most {MAX_AREAS} symptom areas, in plain conversational English. Keep it short: most "
           "questions need fewer than 25 words, none more than 40. "
           "The three sleep items may be asked about together in ONE natural question; ITEM_ID then names them joined by '+', "
           "for example item=\"insomnia_early+insomnia_middle+insomnia_late\". No other items are joined. Never ask the patient for a score.",
    "v4f": f"one question per turn, touching at most {MAX_AREAS} symptom areas, in plain conversational English. Keep it short: most "
           "questions need fewer than 25 words, none more than 40. "
           "Items of the same topic (two or three of them) may be asked about together in ONE natural question; ITEM_ID then names them joined by '+', "
           "for example item=\"insomnia_early+insomnia_middle+insomnia_late\". The topics: "
           + "; ".join(" + ".join(g) for g in JOINT_GROUPS) + ". Other items that belong together in conversation may be joined in the same way; "
           "never more than three items in a question. Never ask the patient for a score.",
}[PROMPT_VERSION]
POLICY_MAX_WORDS = 40 if PROMPT_VERSION.startswith("v4") else MAX_WORDS      # the training-side length check (teacher: TEACHER_MAX_WORDS = 40)
SYSTEM_PROMPT = f"""You are a psychiatric interviewer. You interview one patient about the PAST WEEK and then rate the 17 items of the Hamilton Depression Rating Scale (HAMD-17). You are scored on how closely your final item ratings match the patient's true item levels; rating the suicide item too low is penalised extra; every question has a small cost, so ask what you need and then stop.

Items (id: label, range):
{_ITEM_LINES}

Rules for a question: {_QUESTION_RULE}

Every turn you write has exactly this form:
<belief>{{...}}</belief>
<ask item="ITEM_ID" act="ACT">your question</ask>
The belief note is a JSON object with the items you can now rate from what the patient has said since your last note, for example {{"guilt": 1}}; write {{}} when there is nothing new. ACT is open (a general opening question, item="none"), screen (your first question on an item) or probe (a follow-up on the same item).

To finish the interview, write instead:
<belief>{{...}}</belief>
<stop/>
<ratings>{{"depressed_mood": 0, ...}}</ratings>
with an integer rating for every one of the 17 item ids.

The interview begins when the user says [interview start]. After that, every user message is the patient's reply."""


def header(max_q: int = MAX_Q) -> str:
    return f"[interview start] You may ask at most {max_q} questions."


def render_ask(belief: dict, item: str | None, act: str, text: str, items: list | None = None) -> str:
    """items: all items a joint question covers (prompt v2); the tag then names them joined by '+'."""
    assert act in ACTS, act
    tag = "+".join(items) if items and len(items) > 1 else (item or "none")
    return (f"<belief>{json.dumps(belief, separators=(', ', ': '))}</belief>\n"
            f"<ask item=\"{tag}\" act=\"{act}\">{text.strip()}</ask>")


def render_stop(belief: dict, ratings: dict) -> str:
    full = {n: int(ratings[n]) for n in NAMES}
    return (f"<belief>{json.dumps(belief, separators=(', ', ': '))}</belief>\n<stop/>\n"
            f"<ratings>{json.dumps(full, separators=(', ', ': '))}</ratings>")


_BELIEF = re.compile(r"<belief>(.*?)</belief>", re.S)
_ASK = re.compile(r"<ask\s+item=\"([a-z_+]+)\"\s+act=\"([a-z]+)\"\s*>(.*?)</ask>", re.S)
_RATINGS = re.compile(r"<ratings>(.*?)</ratings>", re.S)


def _clean_items(d, allow_partial: bool) -> dict | None:
    if not isinstance(d, dict):
        return None
    out = {}
    for k, v in d.items():
        if k not in RANGE or isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= RANGE[k]:
            return None
        out[k] = v
    if not allow_partial and set(out) != set(NAMES):
        return None
    return out


def parse_turn(text: str) -> dict:
    """-> {"ok": bool, "why": str, "kind": "ask"|"stop"|None, "belief": dict, "item", "act", "say", "ratings"}.
    A turn is ok when it has a valid belief note and either one admissible question or a stop with 17 valid ratings."""
    out = {"ok": False, "why": "", "kind": None, "belief": {}, "item": None, "items": [], "act": None, "say": None, "ratings": None}
    t = (text or "").strip()
    m = _BELIEF.search(t)
    if not m:
        out["why"] = "no <belief> note"; return out
    try:
        belief = _clean_items(json.loads(m.group(1)), allow_partial=True)
    except json.JSONDecodeError:
        belief = None
    if belief is None:
        out["why"] = "belief note is not a JSON object of item: rating within range"; return out
    out["belief"] = belief
    if "<stop/>" in t:
        r = _RATINGS.search(t)
        try:
            ratings = _clean_items(json.loads(r.group(1)), allow_partial=False) if r else None
        except json.JSONDecodeError:
            ratings = None
        if ratings is None:
            out["why"] = "stop without 17 valid ratings"; out["kind"] = "stop"; return out
        out.update(ok=True, kind="stop", ratings=ratings); return out
    a = _ASK.search(t)
    if not a:
        out["why"] = "neither <ask> nor <stop/>"; return out
    item, act, say = a.group(1), a.group(2), a.group(3).strip()
    ids = [] if item == "none" else item.split("+")
    out.update(kind="ask", item=ids[0] if ids else None, items=ids, act=act, say=say)
    if any(i not in RANGE for i in ids):
        out["why"] = f"unknown item {item}"; return out
    allowed = {"groups": JOINT_GROUPS, "sleep": JOINT_GROUPS[:1]}.get(JOINT_RULE)
    if len(ids) > 1 and (len(set(ids)) != len(ids) or len(ids) > 3
                         or (allowed is not None and not any(set(ids) <= set(g) for g in allowed))):
        out["why"] = f"joint question outside the allowed groups: {item}"; return out
    if act not in ACTS:
        out["why"] = f"unknown act {act}"; return out
    ok, why = validate_turn(say, max_words=POLICY_MAX_WORDS)
    if not say or not ok:
        out["why"] = why or "empty question"; return out
    out["ok"] = True
    return out


class Belief:
    """Running per-item belief state = the union of the belief notes of an episode."""

    def __init__(self):
        self.state: dict[str, int] = {}

    def update(self, note: dict) -> None:
        self.state.update(note)

    def ratings(self, default: int = 0) -> dict:
        return {n: self.state.get(n, default) for n in NAMES}


def episode_from_teacher(transcript: list[dict], ratings: dict, max_q: int = MAX_Q) -> list[dict] | None:
    """Teacher interview (scripted record: alternating interviewer/patient turns with item/ask fields) -> chat messages in
    the policy format. The belief note written before a question holds the items the teacher has just finished asking
    about (the previous question's item when the new question moves to another item), with the teacher's final rating.
    Returns None when the transcript cannot be expressed (odd turn order, empty patient answer, inadmissible question)."""
    turns = [(transcript[i], transcript[i + 1]) for i in range(0, len(transcript) - 1, 2)]
    if 2 * len(turns) != len(transcript) or not turns or len(turns) > max_q:
        return None
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": header(max_q)}]
    seen: set[str] = set(); prev: list[str] = []      # prev: the items asked about in the previous turn (one, or a joint group)
    for q, a in turns:
        if q["role"] != "interviewer" or a["role"] != "patient" or not (a["text"] or "").strip():
            return None
        ok, _ = validate_turn(q["text"], max_words=POLICY_MAX_WORDS)
        if not ok:
            return None
        item = q.get("item"); cur = [i for i in (q.get("items") or ([item] if item else []))]
        note = {i: int(ratings[i]) for i in prev if i not in cur}       # what the teacher has just finished asking about
        act = "open" if item is None else "screen" if item not in seen else "probe"
        seen.update(cur)
        msgs.append({"role": "assistant", "content": render_ask(note, item, act, q["text"], cur)})
        msgs.append({"role": "user", "content": a["text"].strip()})
        prev = cur
    note = {i: int(ratings[i]) for i in prev}
    msgs.append({"role": "assistant", "content": render_stop(note, ratings)})
    return msgs
