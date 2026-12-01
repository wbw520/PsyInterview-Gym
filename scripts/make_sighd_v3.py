"""Build SIGH-D script version 3 from version 2: the fixed template for parenthetical prompts.

    python3 scripts/make_sighd_v3.py # data/sighd/sighd17_v2.json -> data/sighd/sighd17_v3.json (outside the repository)

Version 2 keeps a prompt printed in parentheses after a question in the same string, so both are always asked together.
Version 3 splits it off: the question is asked alone and each parenthetical prompt becomes its own follow-up
(`prompts: [{q, cond}]` on the question). A parenthesis is a prompt when it contains a question or the instruction
'Tell me...'; in-sentence qualifiers and explanations to the patient stay in the question, written as they are
spoken - without the parentheses. cond:
  as_needed asked unless the item can already be rated, or the patient has already given what the prompt asks for
  if_yes additionally only when the answer to its question affirms the symptom (IF_YES below: the prompts that
             presuppose it), addressed by item id, question index and prompt index - no guide text in this file.
The template (13 questions, 14 prompts) is listed in the research log for the physicians' review.
"""
from __future__ import annotations
IG_ROOT = __import__("os").environ.get("IG_ROOT", ".")

import json
import re
from pathlib import Path

SRC = Path(IG_ROOT + "/data/sighd/sighd17_v2.json")
DST = SRC.with_name("sighd17_v3.json")
IF_YES = {("insomnia_middle", 3, 0), ("loss_of_weight", 1, 0), ("somatic_general", 1, 0), ("somatic_general", 2, 1), ("guilt", 7, 0)}
_PAREN = re.compile(r"\s*\(([^()]*)\)")


def split_paren(q: str) -> tuple[str, list[str]]:
    prompts: list[str] = []

    def repl(m: re.Match) -> str:
        inner = m.group(1).strip()
        if "?" in inner or inner.startswith("Tell me"):
            prompts.append(inner); return ""
        return m.group(0)

    return spoken(re.sub(r"\s{2,}", " ", _PAREN.sub(repl, q)).strip()), [spoken(p) for p in prompts]


def spoken(q: str) -> str:
    """The remaining parentheses are typography for the reader of the guide; an interviewer says the words without them:
    '... this past week (compared to when you feel OK)?' -> '... this past week, compared to when you feel OK?';
    'as much (work) done' -> 'as much work done'; a parenthesised sentence after a question keeps its words."""
    q = re.sub(r"\s*\(([^()]*)\)\?", lambda m: ", " + m.group(1).strip() + "?", q)        # qualifier closing a question
    q = re.sub(r"\(([^()]*[.!])\)", lambda m: m.group(1).strip(), q)                      # a whole sentence in parentheses
    q = re.sub(r"\(([^()]*)\)", lambda m: m.group(1).strip(), q)                          # an inline word or phrase
    return re.sub(r"\s{2,}", " ", q).strip()


def main():
    d = json.load(open(SRC)); n = 0
    for it in d["items"]:
        for k, q in enumerate(it["questions"]):
            main_q, prompts = split_paren(q["q"])
            q["q"] = main_q
            q["prompts"] = [{"q": p, "cond": "if_yes" if (it["id"], k, j) in IF_YES else "as_needed"} for j, p in enumerate(prompts)]
            n += len(prompts)
    d["_version"] = ("v3: parenthetical prompts split from their question and asked as follow-ups under a fixed "
                     "template (scripts/make_sighd_v3.py); everything else as v2")
    json.dump(d, open(DST, "w"), indent=1, ensure_ascii=False)
    print(f"wrote {DST}: {n} prompts split off; if_yes on {len(IF_YES)}")


if __name__ == "__main__":
    main()
