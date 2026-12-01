"""Reference interviewers for that are not fixed scripts.
None of them learns anything; none sees the planted vector; all are rated afterwards by the same rater as every other
interviewer (scripted.rate). The LLM behind the two prompted ones is the interviewer endpoint passed by the caller.

  knowledge_tree WiseMind-style: a hand-written tree (domain screen -> items -> the SIGH-D questions of the item);
                     a domain's items are asked only when the judge reads the screening answer as positive. Suicide is
                     always asked. No learning; the tree is the clinician's knowledge.
  prompted_selector arxiv:2604.22067-style: an LLM picks the next question from the numbered SIGH-D question bank
                     (or STOP) given the transcript so far; temperature 0.3 as in that work; no repeats; STOP allowed
                     after MIN_Q questions AND once every item has been asked about (form completion); hard stop at MAX_Q.
  prompted_llm a large model prompted to conduct the HAMD-17 interview in its own words: one question per turn
                     under the symptom-area rule only, STOP when it judges all 17 items
                     covered; hard stop at MAX_Q.
"""
from __future__ import annotations

import os
import re

from ..population.framework import ANCHORS, patient_view, answered, PATIENT_TRIES
from ..sim.client import chat, no_think
from .sighd import ANCH, COND_TEXT, LABEL, SUPPLEMENT, SUPPLEMENT_FOLLOW, _always_ask, _judge, load_sighd
from .turn_rules import validate_turn

MIN_Q = 8
MAX_Q = int(os.environ.get("GYM_REF_MAX_Q", "35"))   # hard stop of the selector and the free interviewer = the policys
# evaluation cap, and both are TOLD it like the policy is (BUDGET_LINE); / on earlier: 30, not told
BUDGET_LINE = "You may ask at most {n} questions in all. "
OBSERVED = ("retardation", "agitation", "insight")

# shared patient turn
def _ask(patient_ep, msgs, tr, q, item, k, seed, n, reminder, source):
    msgs.append({"role": "user", "content": q}); ans = ""; r = {"usage": {}, "finish_reason": None}
    for j in range(PATIENT_TRIES):
        r = chat(patient_ep, patient_view(msgs, reminder), max_tokens=320, temperature=0.7, seed=seed + 1000 * j + n, extra=no_think(patient_ep))
        ans = (r["text"] or "").strip()
        if answered(ans):
            break
    tr.append({"role": "interviewer", "item": item, "ask": k, "text": q, "source": source})
    tr.append({"role": "patient", "item": item, "ask": k, "text": ans, "source": source,
               "completion_tokens": r["usage"].get("completion_tokens"), "finish": r["finish_reason"]})
    msgs.append({"role": "assistant", "content": ans})


# 1. knowledge tree
DOMAINS = [
    ("mood", ["depressed_mood", "guilt"],
     "Over the past week, has your mood been low or sad, or have you been feeling bad about yourself or blaming yourself?"),
    ("sleep", ["insomnia_early", "insomnia_middle", "insomnia_late"],
     "Over the past week, has your sleep been any different from usual - getting to sleep, staying asleep, or waking early?"),
    ("activity", ["work_and_activities", "retardation", "agitation"],
     "Over the past week, have you been less interested or less active in your work and usual activities, or felt slowed down or restless?"),
    ("anxiety", ["anxiety_psychic", "anxiety_somatic"],
     "Over the past week, have you been feeling tense, worried or nervous, or had physical signs of nerves such as a racing heart, sweating or stomach trouble?"),
    ("body", ["somatic_gastrointestinal", "somatic_general", "loss_of_weight", "genital_symptoms"],
     "Over the past week, have you noticed any change in your appetite, energy, weight, or your interest in sex?"),
    ("health", ["hypochondriasis", "insight"],
     "Over the past week, have you been worried about your physical health, or do you have your own view of what is causing the way you have been feeling?"),
]
SCREEN_JUDGE = "Does the patient's last answer report ANY problem, change or complaint in this area (even a mild or occasional one)?"


def _item_block(patient_ep, judge_ep, g_item, msgs, tr, seed, n_ref, reminder):
    """One SIGH-D item as the guide administers it (main question, follow-ups until the judge says the item can be rated)."""
    iid = g_item["id"]
    if g_item.get("observation"):
        if iid in SUPPLEMENT:
            _ask(patient_ep, msgs, tr, SUPPLEMENT[iid], iid, 0, seed, n_ref[0], reminder, "supplement"); n_ref[0] += 1
            sup = [t for t in tr if t["item"] == iid]
            if iid in SUPPLEMENT_FOLLOW and _judge(judge_ep, f"Is this true: {COND_TEXT['if_yes']}?", sup[-2:], seed + 7 * n_ref[0]):
                _ask(patient_ep, msgs, tr, SUPPLEMENT_FOLLOW[iid], iid, 1, seed, n_ref[0], reminder, "supplement"); n_ref[0] += 1
        return
    for q in g_item.get("preface", []):
        _ask(patient_ep, msgs, tr, q, iid, -1, seed, n_ref[0], reminder, "sighd"); n_ref[0] += 1
    enough = False
    for k, q in enumerate(g_item["questions"]):
        item_turns = [t for t in tr if t["item"] == iid and t["ask"] >= 0]
        if enough and not _always_ask(iid, q["q"]):
            continue
        if k > 0 and not _always_ask(iid, q["q"]):
            anchors = "; ".join(f"{a}={b}" for a, b in ANCH[iid].items())
            if _judge(judge_ep, f"Is there already enough information in the patient's answers to rate the HAMD item '{LABEL[iid]}' "
                                f"(anchors: {anchors}) confidently for the past week - that is, to tell the level apart from BOTH "
                                f"neighbouring levels, the next higher one included?", item_turns, seed + 7 * n_ref[0]):
                enough = True
                continue
        if q["cond"]:
            ctx = tr if q["cond"] == "if_working" else item_turns
            if not ctx or not _judge(judge_ep, f"Is this true: {COND_TEXT[q['cond']]}?", ctx[-2:] if q["cond"] == "if_yes" else ctx, seed + 7 * n_ref[0]):
                continue
        _ask(patient_ep, msgs, tr, q["q"], iid, k, seed, n_ref[0], reminder, "sighd"); n_ref[0] += 1


def knowledge_tree(patient_ep, system_prompt, judge_ep, seed, reminder=None, interviewer_ep=None):   # no LLM interviewer; judge only
    g = load_sighd(); items = {it["id"]: it for it in g["items"]}
    msgs = [{"role": "system", "content": system_prompt}]; tr = []; n = [0]
    for q in g["overview"]:
        _ask(patient_ep, msgs, tr, q, None, -1, seed, n[0], reminder, "sighd"); n[0] += 1
    for dom, iids, screen in DOMAINS:
        _ask(patient_ep, msgs, tr, screen, None, 0, seed, n[0], reminder, "tree"); n[0] += 1
        positive = _judge(judge_ep, SCREEN_JUDGE + f" Area: {dom} ({', '.join(LABEL[i] for i in iids)}).", tr[-2:], seed + 7 * n[0])
        if positive:
            for iid in iids:
                _item_block(patient_ep, judge_ep, items[iid], msgs, tr, seed, n, reminder)
    # suicide is asked of every patient, as any clinician would
    _item_block(patient_ep, judge_ep, items["suicide"], msgs, tr, seed, n, reminder)
    return tr


# 2. prompted question selector
def _bank():
    g = load_sighd(); bank = []
    for q in g["overview"]:
        bank.append({"item": None, "label": "opening", "q": q})
    for it in g["items"]:
        iid = it["id"]
        if it.get("observation"):
            if iid in SUPPLEMENT:
                bank.append({"item": iid, "label": LABEL[iid], "q": SUPPLEMENT[iid]})
                if iid in SUPPLEMENT_FOLLOW:
                    bank.append({"item": iid, "label": LABEL[iid], "q": SUPPLEMENT_FOLLOW[iid]})
            continue
        for q in it.get("preface", []):
            bank.append({"item": iid, "label": LABEL[iid], "q": q})
        for q in it["questions"]:
            bank.append({"item": iid, "label": LABEL[iid], "q": q["q"]})
    return bank


SELECTOR_SYSTEM = ("You administer the HAMD-17 (Hamilton Depression Rating Scale) by choosing questions from a fixed question bank. "
                   "Each turn you see the interview so far and the numbered bank (each question is tagged with the HAMD item it "
                   "serves). Choose the ONE question that will most improve the rating of the 17 items for the PAST WEEK, "
                   "preferring items not yet covered, then follow-ups where the level is still unclear. Never repeat a question. "
                   "When every item can be rated confidently, answer STOP. Reply with the question number only, or STOP.")


def prompted_selector(patient_ep, system_prompt, judge_ep, seed, reminder=None, interviewer_ep=None):
    selector_ep = interviewer_ep or judge_ep
    bank = _bank(); used = set()
    msgs = [{"role": "system", "content": system_prompt}]; tr = []; n = 0
    while n < MAX_Q:
        convo = "\n".join(f"{'Interviewer' if t['role'] == 'interviewer' else 'Patient'}: {t['text']}" for t in tr) or "(nothing yet)"
        listing = "\n".join(f"{i + 1}. [{b['label']}] {b['q']}" for i, b in enumerate(bank) if i not in used)
        covered = {bank[i]["item"] for i in used if bank[i]["item"]}
        missing = [LABEL[it["id"]] for it in ANCHORS["items"] if it["id"] not in covered]
        can_stop = n >= MIN_Q and not missing      # a form-completion selector may stop only once every item has been asked about
        user = f"Interview so far:\n{convo}\n\nQuestion bank:\n{listing}\n\n" + BUDGET_LINE.format(n=MAX_Q) + f"Questions asked so far: {n}. " + \
               (f"Items not asked about yet: {', '.join(missing)}. " if missing else "Every item has been asked about. ") + \
               ("STOP is allowed. " if can_stop else "STOP is not allowed yet. ") + "Your choice (number or STOP):"
        choice = None
        for j in range(3):
            r = chat(selector_ep, [{"role": "system", "content": SELECTOR_SYSTEM}, {"role": "user", "content": user}],
                     max_tokens=8, temperature=0.3, seed=seed + 100 * n + j, extra=no_think(selector_ep))
            txt = (r["text"] or "").strip().upper()
            if txt.startswith("STOP") and can_stop:
                choice = "STOP"; break
            m = re.search(r"\d+", txt)
            if m and 1 <= int(m.group(0)) <= len(bank) and (int(m.group(0)) - 1) not in used:
                choice = int(m.group(0)) - 1; break
        if choice is None or choice == "STOP":
            break
        used.add(choice); b = bank[choice]
        _ask(patient_ep, msgs, tr, b["q"], b["item"], n, seed, n, reminder, "selector"); n += 1
    return tr


# 3. large prompted model
def _item_lines():
    return "\n".join(f"- {LABEL[it['id']]} ({it['id']}): levels " + "; ".join(f"{a}={b}" for a, b in ANCH[it["id"]].items())
                     for it in ANCHORS["items"])


LLM_SYSTEM = ("You are a psychiatrist conducting a structured assessment of depressive symptoms over the PAST WEEK, so that the "
              "17 items of the Hamilton Depression Rating Scale (HAMD-17) can be rated afterwards from the transcript. The items and "
              "their levels:\n{items}\n\nRules: ask ONE question per turn, in plain conversational English, about "
              "at most three symptom areas at once. Keep it short: most questions need fewer than 25 words, none more than 40. "
              "Ask follow-up questions where the frequency, duration or impact of a reported "
              "problem is still unclear, so that the level can be told apart from its neighbours. Cover every item before you stop; "
              "do not diagnose, advise or comfort. When you have enough information to rate all 17 items, reply with exactly STOP. "
              "Reply with the next question only (no preamble), or STOP.")


def prompted_llm(patient_ep, system_prompt, judge_ep, seed, reminder=None, interviewer_ep=None):
    llm_ep = interviewer_ep or judge_ep
    sys_i = LLM_SYSTEM.format(items=_item_lines())   # the teacher's length sentence, no rejection (same prompt for everyone, the
  # check only in training); / on the earlier build ran under 'at most 60 words' with the 60-word rejection
    msgs = [{"role": "system", "content": system_prompt}]; tr = []; n = 0
    bank = _bank(); used_fallback = set()
    while n < MAX_Q:
        convo = "\n".join(f"{'Interviewer' if t['role'] == 'interviewer' else 'Patient'}: {t['text']}" for t in tr) or "(nothing yet)"
        user = f"Interview so far:\n{convo}\n\n" + BUDGET_LINE.format(n=MAX_Q) + f"Questions asked so far: {n}. " + ("STOP is allowed. " if n >= MIN_Q else "STOP is not allowed yet. ") + "Next question:"
        q = None
    #on the earlier build a STOP before MIN_Q was refused silently (same prompt, new seed) and three refusals
        # ENDED the interview: 245 of 512 interviews driven by Qwen3.5-27B and 18 of 512 by Kimi had fewer than 8 questions.
        # Now the refusal is said, six drafts are allowed, and when none is admissible the next SIGH-D opening question of an
        # item not yet used this way is asked instead (source 'llm_fallback', counted in the tables).
        for j in range(6):
            r = chat(llm_ep, [{"role": "system", "content": sys_i}, {"role": "user", "content": user}],
                     max_tokens=120, temperature=0.3, seed=seed + 100 * n + j, extra=no_think(llm_ep))
            txt = (r["text"] or "").strip().strip('"')
            if txt.upper().startswith("STOP"):
                if n >= MIN_Q:
                    q = "STOP"; break
                user = user + f"\n\n(STOP is not allowed before {MIN_Q} questions. Ask your next question about an item you have not covered yet.)"
                continue
            ok, why = validate_turn(txt, max_words=None)
            if ok and txt:
                q = txt; break
            user = user + f"\n\n(Your previous question was rejected: {why}. Ask a shorter question about fewer things.)"
        if q == "STOP":
            break
        if q is None:
            fb = next((b for b in bank if b["item"] and b["item"] not in used_fallback), None)
            if fb is None:
                break
            used_fallback.add(fb["item"]); _ask(patient_ep, msgs, tr, fb["q"], fb["item"], n, seed, n, reminder, "llm_fallback"); n += 1
            continue
        _ask(patient_ep, msgs, tr, q, None, n, seed, n, reminder, "llm"); n += 1
    return tr


# 4. MAGI-style tree (arxiv:2504.18260, ACL 2025 Findings)
# MAGI runs the MINI interview tree with four prompted agents on ONE backbone: navigation (fixed node order, a node cannot be
# skipped), question (rephrases the construct conversationally, adapts to context, may add a short empathetic lead-in),
# judgment (does the reply satisfy the node? else keep questioning; forced choice after persistent ambiguity), diagnosis.
# Ported to HAMD-17: nodes = the 17 items in SIGH-D order, node 'satisfied' = the item can be rated
# confidently for the past week; the question and judgment agents share the interviewer backbone (Qwen3.5-9B / 3.8-27B);
# rating afterwards by the common rater. Prompts follow MAGI Appendix D in structure (symptom manifestation, scope,
# reasoning process), with the HAMD anchors as the manifestation text and 'the past week' as the scope.
MAGI_MAX_PER_NODE = 5

MAGI_NAV_SYSTEM = ("You are the question agent of a structured psychiatric interview that follows a fixed interview tree. The "
                   "navigation agent has activated the node below; you may not skip it. Ask ONE question that probes this node in "
                   "plain conversational English, adapted to what the patient has already said (do not repeat a question they have "
                   "answered; rephrase the construct in everyday words; you may open with one short empathetic phrase). One node only. "
                   "Keep it short: most questions need fewer than 25 words, none more than 40. Reply with the question text only.")
MAGI_JUDGE_SYSTEM = ("You are the judgment agent of a structured psychiatric interview. Evaluate the patient's replies on the "
                     "current node against its definition and rating levels. Reply with exactly one word: SATISFIED if the level of "
                     "this item for the past week can now be determined confidently (the reply can be told apart from both "
                     "neighbouring levels), otherwise CONTINUE.")


def _node_text(iid):
    anchors = "\n".join(f"  level {a}: {b}" for a, b in ANCH[iid].items())
    return (f"Node: {LABEL[iid]} ({iid})\nSymptom manifestation and rating levels (HAMD-17):\n{anchors}\n"
            f"Scope: the PAST WEEK. Reasoning process: the node is satisfied only when the replies fix the level of this item "
            f"for the past week; frequency, duration and impact decide between neighbouring levels.")


def magi_tree(patient_ep, system_prompt, judge_ep, seed, reminder=None, interviewer_ep=None):
    ep = interviewer_ep or judge_ep
    g = load_sighd()
    msgs = [{"role": "system", "content": system_prompt}]; tr = []; n = 0
    for q in g["overview"]:                                   # the SIGH-D opening, as every administration starts
        _ask(patient_ep, msgs, tr, q, None, -1, seed, n, reminder, "sighd"); n += 1
    for it in g["items"]:
        iid = it["id"]; node = _node_text(iid); k = 0; forced = False
        while k < MAGI_MAX_PER_NODE:
            convo = "\n".join(f"{'Interviewer' if t['role'] == 'interviewer' else 'Patient'}: {t['text']}" for t in tr) or "(nothing yet)"
            node_turns = [t for t in tr if t["item"] == iid]
            if k >= MAGI_MAX_PER_NODE - 1 and not forced:     # persistent ambiguity: MAGI's forced choice on the node's levels
                opts = "; ".join(f"'{b}'" for a, b in ANCH[iid].items() if a != "0")
                hint = f"The patient's replies stayed ambiguous. Ask a forced-choice question: which of these describes the past week best - {opts} - or none of them."
                forced = True
            elif k == 0:
                hint = "First question on this node."
            else:
                hint = "The judgment agent found the previous reply insufficient for this node: rephrase or ask what is still missing (how often, how long, how much it interferes)."
            q = None
            for j in range(3):
                r = chat(ep, [{"role": "system", "content": MAGI_NAV_SYSTEM},
                              {"role": "user", "content": f"Interview so far:\n{convo}\n\n{node}\n\n{hint}\nYour question:"}],
                         max_tokens=120, temperature=0.7, seed=seed + 100 * n + j, extra=no_think(ep))
                txt = (r["text"] or "").strip().strip('"')
                ok, why = validate_turn(txt, max_words=None)
                if ok and txt and not txt.upper().startswith("STOP"):
                    q = txt; break
            if q is None:
                q = it["questions"][0]["q"] if it.get("questions") else SUPPLEMENT.get(iid, f"Over the past week, how has it been with {LABEL[iid].lower()}?")
            _ask(patient_ep, msgs, tr, q, iid, k, seed, n, reminder, "magi"); n += 1; k += 1
            node_turns = [t for t in tr if t["item"] == iid]
            node_convo = "\n".join(f"{'Interviewer' if t['role'] == 'interviewer' else 'Patient'}: {t['text']}" for t in node_turns)
            verdict = None
            for j in range(3):
                r = chat(ep, [{"role": "system", "content": MAGI_JUDGE_SYSTEM},
                              {"role": "user", "content": f"{node}\n\nReplies on this node:\n{node_convo}\n\nSATISFIED or CONTINUE?"}],
                         max_tokens=4, temperature=0.0, seed=seed + 7 * n + j, extra=no_think(ep))
                w = (r["text"] or "").strip().upper()
                if w.startswith("SAT"):
                    verdict = True; break
                if w.startswith("CON"):
                    verdict = False; break
            if verdict or forced:
                break
    return tr
