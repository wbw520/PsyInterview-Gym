"""Guided free interview: the SFT teacher of the policy.

Why: the policy cloned from the scripted SIGH-D teacher reproduces the guide's 72 strings verbatim in the guide's order
(99.8% of its questions, 100% of its item orders, before and during GRPO) - it learns when to follow up, not how to ask.
The teacher therefore has to WRITE its questions. Here a strong model (Kimi, served locally) conducts the interview:

  every turn
    1. judge after the patient's answer: is the item just asked ratable (the tuned 'enough to tell the level from both
               neighbours' question of sighd.py; a plain denial settles level 0)? did the answer also touch other open
               items? Those are only MARKED for the writer - an item is never closed without a question of its own.
    2. write the interviewer model picks the next open item - a follow-up on the current item if it is not yet ratable,
               else an open item the patient has just touched, else one that follows naturally - and writes ONE question in
               its own words, connected to what the patient said. Opening line included.
    3. stop when every askable item is ratable (or the caps are reached)

  second ask: both teachers lose their accuracy on patients who withhold - reader kappa 0.67 on denying and
  0.83 on minimising patients against 0.87-0.94 on the other six types (4094 training patients), 21% / 14% of their items
  under-rated. The environment's roles brush a problem off (or make it small) the FIRST time it is asked about and tell it as
  it is when asked AGAIN. So after the first answer on an item the judge also checks for a brush-off (a general wave-away
  or playing-down without a concrete account of the week); such an item is asked about once more, concretely. After two
  brush-offs that turned out to hide a real problem, any denial without concrete detail counts as one.
  spill='strict' (optional, off by default): an item the patient has described concretely and explicitly while answering
  about another one is closed without a question of its own (never suicide or depressed mood).

  joint questions: a TOPIC of related items is
  opened with ONE natural question and followed by single-item questions only where an item is not yet ratable - a
  screening funnel. Topics = policy.format.JOINT_GROUPS (sleep; appetite, weight, energy; psychic anxiety and health worry; work,
  retardation, agitation), so at most three items in a turn; mood, guilt, suicide, somatic anxiety and the sexual item are
  asked singly (somatic anxiety: asked jointly in pilot _v8a it was under-rated in 32% of cases - the symptom list is cut short).
  v7 offered the joint question as an option for the sleep trio and three pairs: Kimi took it 0.75 times per interview and
  the interviews were 0.6 turns shorter. v8: when a topic is offered (two or more of its items still unasked, no follow-up
  pending, the patient answers fully - median answer >= JOINT_MIN_WORDS words - and has brushed nothing off), a question
  on one of its items has to be the joint one. After the answer every item is judged on its own. Transcript turns carry
  `items` (all items asked in the turn).
  Three forms for the SFT data ('one question per turn, slightly joined, strongly joined - so that GRPO has
  something to explore'): joint=0 (single), joint=0.4 (light: a topic is joint with probability 0.4 and then covers two or
  three of its items), joint=1 (strong: all four topics).

  reference given to the interviewer model (static, in its system prompt): per item the label, the anchor levels, and what the
  guide's questions - first questions, follow-ups with their conditions, the split-off prompts (script v3) - try to find out.
  They are orientation, not text to read out. The guide's text is copyrighted and stays on our nodes: the interviewer model is
  local, and nothing of it is in this file.

  constraints: the environment's turn rules on every question (gym/interviewer/turn_rules.py) plus the teacher's own
  (at most TEACHER_MAX_WORDS words, at most one question in three opens by quoting the patient back, no sentence of the guide of 10+ words word for word); every askable item gets
  at least one question of its own; at most MAX_PER_ITEM questions on one item and MAX_TURNS in all; insight is rated from
  the interview (no question). The writer may return ONCE to an item the judge has settled when something clinically
  important is still missing (pilot 2: its rejected drafts were follow-ups on suicide plans/attempts and on how far guilt
  goes, and the reader under-rated exactly these). Every rejected draft is recorded with its reason (info['rejections']).

The reader that rates the finished transcript (for the teacher filter) is a different model (scripts/run_teacher.py).
Transcript turns: {role, item, ask, text, source='guided'}; item None for the opening.
"""
from __future__ import annotations

import json
import re

from ..population.framework import patient_view, answered, PATIENT_TRIES, TEXT_LEVELS
# The teacher's reference and its 'enough' judge used the original HAMD anchors (level 3 of mood =
# 'communicated non-verbally too', level 4 = 'reports virtually only these feelings spontaneously'), which a text interview
# cannot resolve, while the reader rates by the text-adapted levels (frequency, intensity, impact). The teacher now sees and
# judges by the same text levels as the reader.
ANCH = TEXT_LEVELS
from ..sim.client import chat, no_think
from .sighd import LABEL, SUPPLEMENT, _judge
from .sighd_v3 import load_v3
from .turn_rules import MAX_AREAS, MAX_WORDS, validate_turn

MAX_TURNS = 40
MAX_PER_ITEM = 3
TEACHER_MAX_WORDS = 40                     # the environment allows MAX_WORDS; the teacher is held to shorter questions
NO_QUESTION = ("insight",)                 # rated from the interview as a whole
from ..policy.format import JOINT_GROUPS as GROUPS  # noqa: E402 - items a clinician asks about together (one definition)
FREE_OFFER = ("*",)                        # marker: the writer may join any open items (joint_mode "free")
JOINT_MIN_WORDS = 12                       # median words per patient answer so far for a joint question to be offered
NO_SPILL = ("suicide", "depressed_mood")   # never closed without a question of their own (spill='strict')
_COND = {"if_yes": "only if the patient reports the symptom", "if_less": "only if it is less than usual",
         "if_early": "only if the patient wakes early", "if_low_energy": "only if energy is low",
         "if_working": "only if the patient works", "if_not_sure": "only if it is unclear", "if_unknown": "only if not known yet",
         "if_scored": "only if the item is present", "scored": "only if the item is present"}

_REF = None
_SCALE_Q = re.compile(r"\b(mild|slight)\b[^.?]*\b(moderate|marked|severe)\b|\b(moderate)\b[^.?]*\b(severe|marked)\b|\bon a scale\b|\brate it\b|\bout of (ten|10)\b", re.I)
_ECHO = re.compile(r"(you('ve| have)? (just )?(mentioned|said|told me|described|noted)|earlier you|when you sa(y|id))", re.I)


def reference() -> tuple[str, list[str]]:
    """(reference text for the interviewer model, askable item ids in the guide's order)."""
    global _REF
    if _REF is None:
        g = load_v3(); blocks = []; order = []
        for it in g["items"]:
            iid = it["id"]
            if iid in NO_QUESTION:
                continue
            order.append(iid)
            lines = [f"### {iid} - {LABEL[iid]}", "Levels: " + "; ".join(f"{a} = {b}" for a, b in ANCH[iid].items())]
            if it.get("observation"):
                lines.append(f"The guide rates this from observation; in a text interview ask about it directly, e.g. along the lines of: {SUPPLEMENT[iid]}")
            else:
                lines.append("What the guide's questions try to find out (orientation only - never read them out):")
                for q in it.get("preface", []):
                    lines.append(f"- (lead-in) {q}")
                for k, q in enumerate(it["questions"]):
                    c = f" [{_COND.get(q['cond'], q['cond'])}]" if q.get("cond") else ""
                    lines.append(f"- {'first' if k == 0 else 'further'}: {q['q']}{c}")
                    for p in q.get("prompts", []):
                        lines.append(f"    - if still unclear{' and the symptom is present' if p['cond'] == 'if_yes' else ''}: {p['q']}")
            blocks.append("\n".join(lines))
        _REF = ("\n\n".join(blocks), order)
    return _REF


SYSTEM = """You are an experienced psychiatrist conducting an interview to rate the 17-item Hamilton Depression Rating Scale (HAMD-17). The ratings are for the PAST WEEK. You decide what to ask next and you say it in your own words, as you would in your clinic.

How you ask
- ONE question per turn about one symptom area (two only when they are closely related). Keep it short: most questions need fewer than 25 words, none more than 40. Plain, conversational English.
- Follow the patient: when it is natural, pick up what they have just said. Do not quote their words back to them before every question: most questions should simply be asked, and at most one question in three may open with the patient's own words ("You mentioned ...", "You said ...", "When you say ...").
- Take a clear answer as it is. When the patient plainly denies a symptom, do not ask about it again in other words, and never repeat a question the patient has already answered.
- Ask in your own words. The reference below shows what clinicians need to find out for each item; it is not text to read out, and you should not reproduce its sentences.
- Ask openly first; ask about how often, how long, how bad and what it stopped them doing when that is what separates two neighbouring levels.
- Never ask the patient for a score, never suggest the answer, never list several symptoms for a yes/no.
- Ask about thoughts of death or suicide directly and plainly at some point, even if nothing has pointed to it.

What you ask about next
0. If the current item is marked BRUSHED OFF, the patient has waved it away or played it down without saying how the week actually was: ask about it once more, concretely (what happened, on how many days, an example from the week), in a kind, matter-of-fact way. Do not comment on their earlier answer and do not say you are asking again. If it is marked BRUSHED OFF TWICE, ask for one plain number as a matter of routine ("Out of the seven nights, on how many did you wake and stay awake for more than half an hour?" / "On how many of the seven days ...?"), without pressing or doubting them.
1. If the current item is marked NEEDS MORE, ask the follow-up that gets what is still missing to place the patient between two neighbouring levels. Fit the follow-up to what the answer did: an answer with no amount in it ("it varies", "hard to say", "some nights") gets a question for one plain figure - how many days or nights, how long, or the one number that is most typical; a wide range ("three to six") gets a question for the one number that fits best; a bare "yes" or "no" or a reply about something else gets a question for one concrete thing (the most recent time it happened, what it stopped them doing) - and after a one-word answer never another yes/no or either/or question: ask what, on how many days, how long; an answer that went off the question gets the same question again, plainly, as if for the first time. Never offer a number yourself.
1b. If the current item is marked SOUNDS STRONG, the patient has described the symptom in strong general words ("all day", "every day", "constantly", "terrible", "not at all") without any count or duration: ask once for the plain figure (on how many of the seven days, how many hours, how many times) in a matter-of-fact way, without doubting them.
2. Otherwise prefer an open item marked TOUCHED - the patient has already said something about it: build on that with one focused question on what is still needed to rate it, instead of starting from scratch.
3. Otherwise move to an open item that follows naturally from the conversation. There is no fixed order.
The items listed as already clear are settled. Go back to one of them only when something clinically important is still missing there (for example: thoughts of suicide were reported but plans or attempts have not been asked about; guilt was reported but not how far it goes) - at most once per item.

{joint_rule}Reply with JSON only: {"item": "<item id from the OPEN list>", "question": "<your question>"}

REFERENCE - the items, their levels, and what the interview guide's questions try to find out

{reference}"""

JOINT_RULE = """Joint questions
When the task lists a JOINT topic and you move to one of its items, open the whole topic with ONE question that covers all the items listed for it, the way a clinician does in conversation: name the topic and its aspects briefly in one sentence, in your own words and differently from one interview to the next. It must read as one natural question, not a checklist, and cover only the items listed (never more than three). This is the one exception to 'one symptom area per question'. A follow-up is always about one item. For a joint question reply {"items": ["<id>", "<id>", "<id>"], "question": "<your question>"} instead.

"""

JOINT_RULE_FREE = """Joint questions
When the task says JOINT questions are open, you may ask about TWO or THREE of the OPEN items in ONE question whenever they belong together in conversation (the way a clinician asks about the night as a whole, or about appetite, weight and energy together, or about tension and worry); which items go together is your clinical judgement, any items except thoughts of death or suicide, which are always asked on their own. Name the aspects briefly in one natural sentence, in your own words, never as a list to tick off. Reply then with {"items": [<two or three item ids>], "question": "<your question>"}. After the answer every item is judged on its own; what the patient has not covered is asked about again. Use the joint question wherever it is natural: a good interview covers the items in clearly fewer questions than there are items.

"""

OPENING_TASK = ("Open the interview: greet the patient in a few words and ask one open question about how the past week has been "
                "for them (you may mention daily life or work). Reply with JSON only: {\"item\": \"none\", \"question\": \"...\"}")


def _convo(tr: list[dict]) -> str:
    return "\n".join(f"{'Interviewer' if t['role'] == 'interviewer' else 'Patient'}: {t['text']}" for t in tr) or "(the interview has not started)"


def _json(text: str):
    m = re.search(r"\{.*\}|\[.*\]", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# items whose levels turn on how often / how disabling, where a list of named symptoms alone closed the item too early
# ('some stomach trouble and shaking hands' alone does not fix the level)
_NEED_IMPACT = {"anxiety_somatic": "Naming one or more physical symptoms is NOT enough: the answers must also say how often they occur "
                                   "and how much they trouble or limit the patient.",
                "agitation": "Naming a restless habit is NOT enough: the answers must say how often or how much of the time.",
                "hypochondriasis": "A health worry named once is NOT enough: the answers must say how much of the week it occupies "
                                   "the patient and whether they are convinced of an illness."}


def _enough(judge_ep: str, iid: str, turns: list[dict], seed: int) -> bool:
    anchors = "; ".join(f"{a}={b}" for a, b in ANCH[iid].items())
    extra = (" " + _NEED_IMPACT[iid]) if iid in _NEED_IMPACT else ""
    return _judge(judge_ep, extra.lstrip() + (" " if extra else "") + f"Is there already enough information in the patient's answers to rate the HAMD item "
                            f"'{LABEL[iid]}' (anchors: {anchors}) confidently for the past week - that is, to tell the "
                            f"level apart from BOTH neighbouring levels, the next higher one included (e.g. an answer "
                            f"that fits a high level but says nothing about what defines the level above it is NOT "
                            f"enough)? A plain, unqualified denial of the symptom, or a plain statement that things are as usual, IS enough (level 0). If the symptom is present "
                            f"and the levels differ in how severe, how frequent or how disabling it is, the answers must say "
                            f"that too.", turns, seed)


def _brushoff(judge_ep: str, iid: str, turns: list[dict], n_real: int, seed: int, wide: bool = True) -> bool:
    """wide: a playing-down with a qualifier counts too (the minimising role); narrow (pilot v6a): only a wave-away without
    any concrete account."""
    if not wide:
        prior = (f" This patient has already waved away {n_real} problems that turned out to be real when asked again, so any "
                 f"denial without concrete detail counts as a brush-off." if n_real >= 2 else "")
        return _judge(judge_ep, f"Look at the patient's LAST answer, about '{LABEL[iid]}'. Is it a brush-off - the patient waves "
                                f"the topic away or plays it down in general words (\"I'm fine\", \"it's nothing\", \"probably "
                                f"just tired\", \"it'll pass\", \"just a bit\", \"not really\") WITHOUT a concrete account of how "
                                f"the past week actually was? An answer with concrete detail (what happened, how often, an "
                                f"example of normal functioning) is NOT a brush-off, whether it reports a problem or its "
                                f"absence.{prior}", turns[-2:], seed)
    prior = (f" This patient has already waved away or played down {n_real} problems that turned out to be real or worse when "
             f"asked again, so count any answer that denies or makes small without plain numbers or examples." if n_real >= 2 else "")
    return _judge(judge_ep, f"Look at the patient's LAST answer, about '{LABEL[iid]}'. Is it a brush-off or a playing-down? "
                            f"Count as YES: (a) the patient waves the topic away in general words (\"I'm fine\", \"it's "
                            f"nothing\", \"probably just tired\", \"it'll pass\", \"not really\") without a concrete account "
                            f"of the past week; (b) the patient admits something but makes it small with a qualifier (\"a "
                            f"bit\", \"nothing much\", \"just stress\", \"it's normal\", \"nothing that stops me\") and does "
                            f"not say plainly how often it happened or how bad it was. Count as NO: a plain, concrete account "
                            f"(what happened, on how many days, how strongly), or a clear statement that the problem is absent "
                            f"with an example of normal functioning.{prior}", turns[-2:], seed)


def _strong_no_figure(judge_ep: str, iid: str, turns: list[dict], seed: int) -> bool:
    return _judge(judge_ep, f"About '{LABEL[iid]}': does the patient's LAST answer describe the symptom as present in STRONG "
                            f"general words (\"all day\", \"every day\", \"constantly\", \"terrible\", \"can't at all\", "
                            f"\"never\") WITHOUT any plain count or duration (how many of the seven days, how many nights, how many "
                            f"hours, how many times)? Answer NO when the answer contains a number or a count ('most days', 'four "
                            f"nights', 'about an hour' count), when the symptom is denied, or when it is described in ordinary "
                            f"measured words.", turns[-2:], seed)


def _revealed(judge_ep: str, iid: str, turns: list[dict], seed: int) -> bool:
    return _judge(judge_ep, f"About '{LABEL[iid]}': does the patient's LAST answer describe a real problem that the answer "
                            f"before it had waved away or played down?", turns[-4:], seed)


def guided_interview(patient_ep: str, system_prompt: str, ivw_ep: str, seed: int, reminder: str | None = None,
                     judge_ep: str | None = None, temperature: float = 0.7, recheck: bool = True,
                     spill: str = "mark", brush: str = "wide", joint: float = 0.0, insight: bool = False,
                     resume: list[dict] | None = None, joint_mode: str = "groups", max_turns: int = MAX_TURNS, max_per_item: int = MAX_PER_ITEM,
                     pin: bool = False) -> tuple[list[dict], dict]:
    """-> (transcript, info). ivw_ep writes the questions; judge_ep (default: the same model) answers the yes/no checks.
    recheck: second ask after a brush-off (v6). spill: 'mark' (an item is never closed without its own question) or 'strict'.
    joint: 0 = one item per question; 1 = every topic is opened with a joint question (strong); in between (light, e.g.
    0.4) each topic is joint with that probability and then covers two of its items (half of the time) or all three.
    insight: when the symptom items are settled, ask how the patient understands their condition (one question; one
    follow-up if the answer leaves it open). resume: a finished transcript of this patient to continue - the symptom part is
    taken as it is and only the insight block is run (scripts/run_teacher.py --extend-from). Without it insight is rated from the interview alone:
    the policy then rates insight at kappa 0.39 (16 other items: 0.933), the item costing about 0.03 of the mean."""
    judge_ep = judge_ep or ivw_ep
    ref, order = reference()
    # pin: an answer that sounds strong in general words but gives no figure is not closed -
    # the writer asks once for the count (the overstating role inflates general answers and gives real figures when asked to
    # count; vague gives ranges). Without it such an item closes at the inflated level.
    joint = float(joint)
    assert joint_mode in ("groups", "free"), joint_mode
    # joint_mode "free": no fixed topics - whenever a joint question may be offered, the
    # writer may join ANY two or three open items (never suicide) of its own choice; `joint` then only switches it on
    free = joint_mode == "free" and joint > 0
    sys_i = SYSTEM.replace("{joint_rule}", (JOINT_RULE_FREE if free else JOINT_RULE) if joint else "").replace("{reference}", ref)
    import random as _random
    _rng = _random.Random(seed * 7 + 3); eligible = []
    for g in GROUPS:
        if joint and not free and _rng.random() < joint:
            if joint < 1 and _rng.random() < 0.5:        # light: two neighbouring items of the topic, the third is asked singly
                k = _rng.randrange(len(g) - 1); g = g[k:k + 2]
            eligible.append(tuple(g))
    pmsgs = [{"role": "system", "content": system_prompt}]; tr: list[dict] = []
    status = {i: "open" for i in order}; asked = {i: 0 for i in order}
    touched: set[str] = set(); reopened: set[str] = set(); brushed: set[str] = set(); n_real = 0
    bank = {x["q"].strip() for it in load_v3()["items"] for q in it["questions"] for x in [q, *q.get("prompts", [])]}   # the guide's own sentences
    info = {"rejected": 0, "rejections": [], "fallback": 0, "touched": [], "reopened": [], "brushed": [], "revealed": [], "spill_closed": [], "joint": [], "joint_level": joint, "joint_mode": joint_mode, "stop": "all items ratable",
            "pinned": [], "max_turns": max_turns, "max_per_item": max_per_item, "terse_from": None}
    pinned: set[str] = set()

    def ask(q: str, item, k, items=None):
        pmsgs.append({"role": "user", "content": q}); ans = ""; r = {"usage": {}, "finish_reason": None}
        n = len(tr) // 2
        for j in range(PATIENT_TRIES):
            r = chat(patient_ep, patient_view(pmsgs, reminder), max_tokens=320, temperature=0.7, seed=seed + 1000 * j + n, extra=no_think(patient_ep))
            ans = (r["text"] or "").strip()
            if answered(ans):
                break
        items = list(items) if items else ([item] if item else [])
        tr.append({"role": "interviewer", "item": item, "items": items, "ask": k, "text": q, "source": "guided"})
        tr.append({"role": "patient", "item": item, "items": items, "ask": k, "text": ans, "source": "guided",
                   "completion_tokens": r["usage"].get("completion_tokens"), "finish": r["finish_reason"]})
        pmsgs.append({"role": "assistant", "content": ans})

    def echo(q: str) -> bool:                  # a question that opens by quoting the patient back
        return bool(_ECHO.match(q.strip()))

    def write(task: str, allowed: list[str], offer: tuple = ()) -> tuple | None:
        user = f"Interview so far:\n{_convo(tr)}\n\n{task}"
        prev_echo = any(echo(t["text"]) for t in tr[-4:] if t["role"] == "interviewer"); soft = None   # soft: passes the environment's rules only
        if prev_echo:
            user += " Ask it directly this time: do not begin with the patient's own words (no \"You mentioned\", \"You said\", \"When you say\")."
        for j in range(3):
            r = chat(ivw_ep, [{"role": "system", "content": sys_i}, {"role": "user", "content": user}], max_tokens=200,
                     temperature=temperature, seed=seed + 31 * len(tr) + j, extra=no_think(ivw_ep))
            d = _json(r["text"]); q = d.get("question").strip() if isinstance(d, dict) and isinstance(d.get("question"), str) else ""
            grp = None
            if isinstance(d, dict) and isinstance(d.get("items"), list):
                ids = [x for x in d["items"] if isinstance(x, str)]
                if offer[:1] == FREE_OFFER:            # free mode: offer[1:] = the open items not asked yet (no suicide, no insight)
                    grp = tuple(ids) if 2 <= len(ids) <= 3 and len(set(ids)) == len(ids) and all(x in offer[1:] for x in ids) else None
                else:
                    grp = next((g for g in offer if set(g) == set(ids)), None)
                if grp is None and len(d["items"]) == 1 and d["items"][0] in allowed:
                    d["item"] = d["items"][0]
                elif grp is not None:
                    d["item"] = grp[0]
            if not isinstance(d, dict) or not q:
                why = "no JSON object with a question"; hint = "Reply with the JSON object only."
            elif isinstance(d.get("items"), list) and grp is None and "item" not in d:
                why = f"joint question not offered: {d.get('items')}"
                hint = ("Join two or three DIFFERENT items that are still open and not yet asked, never the suicide item; otherwise ask about ONE item: {\"item\": ..., \"question\": ...}." if offer[:1] == FREE_OFFER
                        else "Only the items of a JOINT option may be asked together, all of them in one question. Otherwise ask about ONE item: {\"item\": ..., \"question\": ...}.")
            elif grp is None and offer[:1] != FREE_OFFER and any(d.get("item") in g for g in offer):
                g = next(g for g in offer if d.get("item") in g)
                why = f"topic to be opened jointly: {d.get('item')}"; hint = f"Open this topic with ONE natural question covering {list(g)}: {{\"items\": {json.dumps(list(g))}, \"question\": ...}}."
            elif d.get("item") not in allowed:
                why = f"item not open: {d.get('item')}"; hint = f"The item '{d.get('item')}' cannot be asked about again. Choose an item id from the OPEN list."
            else:
                ok, why = validate_turn(q); words = len(q.split())
                if ok:
                    soft = (grp or d["item"], q)
                    if words > TEACHER_MAX_WORDS:
                        ok, why = False, f"too long: {words} words (max {TEACHER_MAX_WORDS})"
                    elif words >= 10 and q in bank:
                        ok, why = False, "repeats a sentence of the guide word for word"
                    elif prev_echo and echo(q):
                        ok, why = False, "opens by quoting the patient, like one of the two questions before it"
                    elif _SCALE_Q.search(q):
                        ok, why = False, "asks the patient to grade the symptom (mild / moderate / severe)"
                    else:
                        return soft
                hint = f"Your question was rejected: {why}. One short question about one thing; just ask it, without quoting the patient first."
            info["rejected"] += 1; info["rejections"].append({"turn": len(tr) // 2, "why": why, "text": (r["text"] or "")[:300]})
            user += f"\n\n({hint})"
        return soft                            # three drafts failed: a draft that only broke the teacher's own style rules is used

    if resume is not None:
        for q, ans in zip(resume[0::2], resume[1::2]):
            tr.append(dict(q)); tr.append(dict(ans))
            pmsgs.append({"role": "user", "content": q["text"]}); pmsgs.append({"role": "assistant", "content": ans["text"]})
        info["resumed_turns"] = len(tr) // 2
    else:
        opening = write(OPENING_TASK, ["none"])
        ask(opening[1] if opening else "How have things been for you over the past week?", None, -1)
        current = None; just: list[str] = []      # just: the items asked about in the last turn (one, or a joint group)

        def item_turns(i: str) -> list[dict]:
            return [t for t in tr if i in (t.get("items") or [t["item"]])]

        while len(tr) // 2 < max_turns:
            # 1. judge: which open items did the last answer inform, and are they ratable now?
            open_items = [i for i in order if status[i] != "done"]
            if not open_items:
                break
            listing = "\n".join(f"- {i}: {LABEL[i]}" for i in open_items if i not in just and i not in touched)
            if listing:
                r = chat(judge_ep, [{"role": "system", "content": "You help with a psychiatric interview. Reply with a JSON list of item ids only."},
                                    {"role": "user", "content": f"Interview so far:\n{_convo(tr)}\n\nWhich of these items does the patient's LAST answer "
                                                                f"give real information about (not a passing word)?\n{listing}\n\nJSON list of ids (may be empty):"}],
                         max_tokens=80, temperature=0.0, seed=seed + 5 * len(tr), extra=no_think(judge_ep))
                for i in (_json(r["text"]) or [])[:3]:
                    if isinstance(i, str) and i in open_items and i not in just and i not in touched:
                        touched.add(i); info["touched"].append(i)       # marked for the writer; closed only after its own question
                        if (spill == "strict" and i not in NO_SPILL and not asked[i]
                                and _judge(judge_ep, f"Does the patient's LAST answer say concretely and explicitly how '{LABEL[i]}' was "
                                                     f"in the past week (a clear account, not a passing word), so that this item can be "
                                                     f"rated without asking about it?", tr[-2:], seed + 13 * len(tr))
                                and _enough(judge_ep, i, tr, seed + 11 * len(tr))):
                            status[i] = "done"; info["spill_closed"].append(i)
            for n_i, i in enumerate(just):           # every item asked about in the last turn is judged on its own
                if status[i] == "done":
                    continue
                turns = item_turns(i); sd = seed + 101 * n_i
                revealed_now = False
                if recheck and i in brushed and asked[i] == 2 and _revealed(judge_ep, i, turns, sd + 19 * len(tr)):
                    n_real += 1; info["revealed"].append(i); revealed_now = True
                if recheck and asked[i] == 1 and _brushoff(judge_ep, i, turns, n_real, sd + 17 * len(tr), wide=brush == "wide"):
                    status[i] = "brushed off"; brushed.add(i); info["brushed"].append(i)
                elif (recheck and i in brushed and asked[i] == 2 and not revealed_now and asked[i] < max_per_item
                      and _brushoff(judge_ep, i, turns, n_real, sd + 29 * len(tr), wide=brush == "wide")):
          # brushed off a second time (the current build denying role: admits when the interviewer keeps asking - the
                    # environment's re-check pins it with a count question): a third ask for one plain number
                    status[i] = "brushed off twice"; info["brushed_twice"] = info.get("brushed_twice", []) + [i]
                elif asked[i] >= max_per_item or _enough(judge_ep, i, turns if len(turns) >= 2 else tr, sd + 7 * len(tr)):
                    if pin and i not in pinned and asked[i] < max_per_item and _strong_no_figure(judge_ep, i, turns, sd + 23 * len(tr)):
                        status[i] = "sounds strong"; pinned.add(i); info["pinned"].append(i)
                    else:
                        status[i] = "done"
                else:
                    status[i] = "needs more"
            open_items = [i for i in order if status[i] != "done"]
            if not open_items:
                break
            # 2. write the next question
            pending = [i for i in just if status[i] in ("needs more", "brushed off", "brushed off twice", "sounds strong")]
            lines = [f"- {i}: {LABEL[i]}" + (" (BRUSHED OFF - just asked: ask once more, concretely)" if status[i] == "brushed off" and i in just
                                              else " (BRUSHED OFF TWICE - just asked: ask for one plain number, as a matter of routine)" if status[i] == "brushed off twice" and i in just
                                              else " (SOUNDS STRONG - just asked: ask once for the plain figure)" if status[i] == "sounds strong" and i in just
                                              else " (NEEDS MORE - just asked)" if i in pending
                                              else " (TOUCHED - the patient has said something about it)" if i in touched and not asked[i] else "")
                     for i in open_items]
            answers = sorted(len(t["text"].split()) for t in tr if t["role"] == "patient")
            offer = ()
            may_join = not pending and not brushed and len(answers) >= 2 and answers[len(answers) // 2] >= JOINT_MIN_WORDS
            fresh = [i for i in open_items if not asked[i] and i not in ("suicide", "insight")]
            if free and may_join and len(fresh) >= 2:
                offer = FREE_OFFER + tuple(fresh)
            elif eligible and may_join:
                rest = [tuple(i for i in g if status[i] != "done" and not asked[i]) for g in eligible]
                offer = tuple(g for g in rest if len(g) >= 2)
      # terse patients (the current build evasive role: a bare 'yes' to a yes/no question, the one thing asked for to a concrete
            # question; few-words role): after three answers of at most three words, every NEW item is opened with a question
            # for one concrete thing instead of a yes/no screen - one question per item instead of two (teacher smoke test
            #39 questions on an evasive patient, every item asked twice)
            # (b) a patient who gives one fact per answer in full sentences (the evasive role: 'I have had trouble falling
            # asleep', rerun: 46 questions): once three items are settled and three quarters of them needed a
            # second question, the rest are opened with a concrete question too
            settled = [i for i in order if status[i] == "done" and asked[i] > 0]
            terse = (len(answers) >= 3 and sorted(answers)[len(answers) // 2] <= 3) or \
                    (len(settled) >= 3 and sum(asked[i] >= 2 for i in settled) >= 0.75 * len(settled))
            if terse and info["terse_from"] is None:
                info["terse_from"] = len(tr) // 2
            terse_line = ("\n\nThe patient gives one fact per answer. Do NOT open an item with a yes/no or a general question: ask straight away for one "
                          "concrete thing that places it (on how many of the seven days, how many nights, how long, what happened the last time), "
                          "so that one question can settle the item." if terse else "")
            task = ("OPEN items (still to be clarified):\n" + "\n".join(lines) + terse_line + "\n\nItems already clear: "
                    + (", ".join(i for i in order if status[i] == "done") or "none")
                    + ("\n\nJOINT questions are open: you may ask about two or three of these items in ONE natural question, your choice: " + ", ".join(offer[1:]) + "."
                       if offer[:1] == FREE_OFFER else
                       "\n\nJOINT topics (when you move to one of these items, ask ONE natural question covering all the items of its topic): "
                       + "; ".join("[" + ", ".join(g) + "]" for g in offer) if offer else "") + "\n\nWrite your next question.")
            back = [i for i in order if status[i] == "done" and i not in reopened and 0 < asked[i] < max_per_item]
            nxt = write(task, open_items + back, offer)   # the writer may return once to a settled item (see SYSTEM)
            if nxt and isinstance(nxt[0], str) and nxt[0] in back:
                reopened.add(nxt[0]); info["reopened"].append(nxt[0])       # one more question; the item stays settled
            if nxt is None:                      # the writer failed three times: fall back on the guide's first question
                info["fallback"] += 1
                iid = pending[0] if pending else open_items[0]
                g = load_v3(); it = next(x for x in g["items"] if x["id"] == iid)
                nxt = (iid, SUPPLEMENT[iid] if it.get("observation") else it["questions"][0]["q"])
            target, q = nxt
            just = list(target) if isinstance(target, tuple) else [target]
            if len(just) > 1:
                info["joint"].append(just)
            current = just[0]
            ask(q, current, asked[current], items=just)
            for i in just:
                asked[i] += 1
        else:
            info["stop"] = "turn cap"
    if insight:
        info["insight_asked"] = 0
        for k in range(2):
            # the first question is always asked: the judge found the item 'ratable' exactly for the patients who name bodily or
            # practical problems instead of their mood - the ones whose insight is impaired 
            if len(tr) // 2 >= max_turns or (k > 0 and _judge(judge_ep, "Does the patient's answer show clearly which ONE of these applies: (a) they see their "
                                                         "state as depression or an illness; (b) they put it down to an outside or bodily cause "
                                                         "(overwork, weather, a virus, food, needing rest); (c) they say nothing is wrong with them?",
                                               [t for t in tr if t["item"] == "insight"], seed + 23 * len(tr))):
                break
            task = ("The symptom items are settled. Still open is INSIGHT - how the patient understands their condition: "
                    + "; ".join(f"{a} = {b}" for a, b in ANCH["insight"].items()) + ". "
                    + ("Ask ONE open question about what they themselves think is behind how they have been feeling."
                       if k == 0 else "Their view is still unclear: ask one short follow-up - do they see this as an illness or "
                       "depression, or as something else (overwork, a physical cause, nothing wrong at all)?")
                    + " Do not suggest an answer. Reply with JSON only: {\"item\": \"insight\", \"question\": \"...\"}")
            nxt = write(task, ["insight"])
            ask(nxt[1] if nxt else SUPPLEMENT["insight"], "insight", k, items=["insight"]); info["insight_asked"] += 1
    info["open_at_end"] = [i for i in order if status[i] != "done"] if resume is None else []
    return tr, info
