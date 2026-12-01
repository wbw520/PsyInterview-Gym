"""Fast wording test: take the KEPT patients of some sub-types from a finished build (narrative, vector,
persona as they are), render their prompt again with a candidate rule for the sub-type, and write them as a pool on which
run_baselines.py runs the standard interview (no build, no screening - 20 minutes instead of a build). The full build
confirms what a variant shows.
    v13_variant.py --src <round dir> --out <dir> --variant <name> (pools pop_dev_<fam> -> <out>/pop_dev_<fam>)
Variants: gym/population/v13_variants.py {name: {type: rule text}}; 'current' = the rules of v13.py as they are now.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.population import v13  # noqa: E402
from gym.population.v13_variants import VARIANTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--variant", required=True)
    ap.add_argument("--families", nargs="+", default=["qwen", "gemma", "deepseek", "muse"])
    ap.add_argument("--style-line", action="store_true", help="per-turn style line for the hard sub-types (v13.STYLE_LINE) - a test, not the frozen mechanism")
    ap.add_argument("--sys2", action="store_true", help="system-prompt-only strengthening (v13.sys2): no contradicting lines, example exchanges")
    ap.add_argument("--style-p", default=None, help="share of turns that carry the style line: one number, or type=p pairs separated by commas")
    a = ap.parse_args()
    rules = VARIANTS[a.variant]
    for t, text in rules.items():
        v13.RULES[v13.FACTOR_OF[t]["disclosure"]] = text
        if t != "minimising":
            v13.FACTORS["disclosure"]["levels"][v13.FACTOR_OF[t]["disclosure"]]["rule"] = text
    types = set(rules) if rules else set(v13.HARD) - {"denying"}
    for fam in a.families:
        d = Path(a.src) / f"pop_dev_{fam}"
        if not (d / "failed_pids.json").exists():
            continue
        failed = set(json.load(open(d / "failed_pids.json"))); last = {}
        for l in open(d / "patients.jsonl"):
            r = json.loads(l); last[r["pid"]] = r
        o = Path(a.out) / f"pop_dev_{fam}"; o.mkdir(parents=True, exist_ok=True); n = 0
        with open(o / "patients.jsonl", "w") as fh:
            for pid, r in sorted(last.items()):
                if r.get("status") != "probed" or pid in failed or r["type"] not in types:
                    continue
                r = dict(r); r["system_prompt"], r["reminder"] = v13.render(r["demographics"], r["narrative"], r["vector"], r["type"], r["affect"])
                if a.sys2 and not v13.SYS2:      # since render applies it itself
                    r["system_prompt"] = v13.sys2(r["system_prompt"], r["type"])
                if a.style_line and r["type"] in v13.STYLE_LINE:
                    p = None if not a.style_p else (dict(x.split("=") for x in a.style_p.split(",")).get(r["type"]) if "=" in a.style_p else a.style_p)
                    r["reminder"] = "{V13:style:%s}" % (r["type"] if p is None else f"{r['type']}:{p}")
                r.pop("probe", None); r["variant"] = a.variant + ("+line" if a.style_line else "") + ("+sys2" if a.sys2 else ""); fh.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
        json.dump([], open(o / "failed_pids.json", "w"))
        print(f"[variant {a.variant}] {fam}: {n} patients of {sorted(types)} -> {o}")


if __name__ == "__main__":
    main()
