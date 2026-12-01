"""Population build with every patient on its own chain. The round-by-round scripts build ALL patients, then read all, audit all, check all, and
only then start the next attempt: every stage waits for its slowest patient, five times over. Here one worker takes one
patient through narrative -> probe interview (SIGH-D v3 + re-check) -> reader and audit (side by side) -> the per-patient
acceptance rule and starts that patient's next attempt at once (same persona and vector, new narrative and seeds), up to
--attempts. The acceptance rule is the one of check_population.py, which depends on that patient alone (prompt / thinking
leak, recoverable, audit pass, style present at the first ask); check_population.py is run afterwards on the finished files
and writes failed_pids.json and the tables as before. Records, file names and seeds are those of the round-by-round build.

    python scripts/v13_chain.py --out <pool with prepared 'typed' lines> --n <N> --seed <pool seed> --generator kimi-k26-ep8 \
        --judge kimi-k26-ep8 --reader kimi-k26-ep8 --auditor kimi-k26-ep8 --simulators <ready replicas> --workers 96 [--attempts 5] [--pids...]
"""
from __future__ import annotations

import argparse, copy, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_population as bp  # noqa: E402
import read_population as rdp  # noqa: E402
import audit_roleplay as ar  # noqa: E402
import check_population as cp  # noqa: E402
from gym.check.nonllm import leakage  # noqa: E402
from gym.population.framework import ANCHORS  # noqa: E402


def fails(rec: dict, rd: dict | None, au: dict | None) -> list[str]:
    """check_population.py's regeneration rule for ONE patient."""
    why = []
    if rec.get("status") != "probed":
        return [str(rec.get("status"))[:40]]
    if leakage(rec["probe"]).get("leaked"):
        why.append("leak")
    if not rd or "pid" not in rd:
        why.append("no reading")
    else:
        if rd.get("recoverable") is False:
            why.append("not recoverable")
        key = rec.get("manipulated")
        if key in ("disclosure=denying", "disclosure=minimising") and rd.get("first_ask_under_share") is not None \
                and rd["first_ask_under_share"] < cp.STYLE_PRESENT_MIN:
            why.append("style absent at the first ask")
        if rec.get("v13") and key in cp.STYLE_MIN_V13 and (rd.get("n_positive") or 0) >= cp.MIN_POS_V13:
            stat, cut = cp.STYLE_MIN_V13[key]
            if rd.get(stat) is not None and rd[stat] < cut:
                why.append("style absent at the first ask")
    if not au or au.get("pass") is False:
        why.append("audit")
    return why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--generator", required=True); ap.add_argument("--judge", required=True); ap.add_argument("--reader", required=True)
    ap.add_argument("--auditor", required=True); ap.add_argument("--simulators", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=96); ap.add_argument("--attempts", type=int, default=5)
    ap.add_argument("--keep-narratives", action="store_true", help="every attempt keeps the patient's narrative (take-over of an existing pool); a replacement patient still gets its own")
    ap.add_argument("--pids", nargs="*", type=int, default=None, help="default: every prepared pid that is not accepted yet")
    ap.add_argument("--replace", type=int, default=0, help="final pools: a patient still failing after its attempts is replaced AT ONCE by a new "
                    "patient of the same sub-type and family (new vector and persona, its own attempts), at most this many times in a row "
                    "(a place still unfilled then stays empty and is reported)")
    a = ap.parse_args()
    out = Path(a.out)
    args = argparse.Namespace(out=a.out, n=a.n, scale="hamd17", generator=a.generator, simulators=a.simulators, seed=a.seed, workers=a.workers,
                              temperature=0.7, balanced_factors=False, only_manipulations=None, framework="full", narratives_from=None,
                              severity_strata=False, probe="sighd3", observe="supplement_ra", judge=a.judge, probe_mode="as_needed",
                              recheck=True, attempt=1, redo_pids=[], keep_narratives=a.keep_narratives)
    model_file = Path(os.environ.get("IG_ITEM_MODEL", str(bp.ROOT / "gym/population/item_models.json")))
    model = bp.ItemModel.from_json(json.load(open(model_file))["hamd17"]); lex = bp.item_lexicon_from_anchors(ANCHORS)
    bp.NARR_SRC = {}; bp.PREV = {}
    files = {k: out / f for k, f in (("p", "patients.jsonl"), ("r", "readings.jsonl"), ("a", "audits.jsonl"))}
    for l in open(files["p"]):
        r = json.loads(l)
        if r.get("family") and r.get("factors"):
            bp.PREV[r["pid"]] = r
    R, A = {}, {}
    for k, store in (("r", R), ("a", A)):
        if files[k].exists():
            for l in open(files[k]):
                x = json.loads(l)
                if "pid" in x:
                    store[x["pid"], x.get("attempt", 1)] = x
    todo = []
    for pid, r in sorted(bp.PREV.items()):
        if a.pids is not None and pid not in a.pids:
            continue
        att = int(r.get("attempt", 0) or 0) if r.get("status") != "typed" else 0
        if r.get("status") == "probed" and (pid, att) in R and (pid, att) in A and not fails(r, R[pid, att], A[pid, att]):
            continue                                   # accepted already (a resumed build)
        if att < a.attempts or r.get("status") == "typed":
            todo.append((pid, att))
        elif a.replace and pid not in {(x.get("origin") or {}).get("replaces") for x in bp.PREV.values()}:
            todo.append((pid, att))                    # attempts used up, no replacement yet (a resumed final build)
    print(f"[chain] {len(todo)} patients, up to {a.attempts} attempts each, {a.workers} at a time -> {out}", flush=True)
    lock = threading.Lock(); fh = {k: open(f, "a") for k, f in files.items()}; t0 = time.time(); side = ThreadPoolExecutor(2 * a.workers)

    def put(k, rec):
        with lock:
            fh[k].write(json.dumps(rec, ensure_ascii=False) + "\n"); fh[k].flush()

    import v13_prepare as vp
    nxt = [max(bp.PREV) + 1]

    def replacement(pid):
        """A new typed patient that replaces pid (as v13_prepare.py --replace-dropped): same sub-type and family."""
        old = bp.PREV[pid]
        with lock:
            q = nxt[0]; nxt[0] += 1
        p = vp.new_patient(model, q, old["seed"], old["family"], old["type"], None); p["origin"] = {"new": True, "replaces": pid}
        line = vp.typed_line(p); put("p", line); bp.PREV[q] = line
        return q

    def depth(pid):
        d = 0
        while (bp.PREV[pid].get("origin") or {}).get("replaces") is not None and not bp.PREV[pid]["origin"].get("why") \
                and not bp.PREV[pid]["origin"].get("as_is"):   # 'why': replaced at prepare (excluded vector), not a dropped patient; 'as_is': a
            # patient taken over from an earlier pool keeps that pool's 'replaces' (a pid that does not exist here) - it is a root
            pid = bp.PREV[pid]["origin"]["replaces"]; d += 1
        return d

    def chain(pid, done_att):
        pid, att, why = one_chain(pid, done_att)
        while why and depth(pid) < a.replace:
            pid, att, why = one_chain(replacement(pid), 0)
        return pid, att, why

    def one_chain(pid, done_att):
        why = ["not started"]; att = done_att
        for att in range(done_att + 1, a.attempts + 1):
            a2 = copy.copy(args); a2.attempt = att; a2.redo_pids = [pid]
            try:
                rec = bp.build_one(pid, a2, model, lex, a.simulators)
            except Exception as e:  # noqa: BLE001
                rec = {"pid": pid, "status": f"error: {type(e).__name__}: {e}"[:300]}
            put("p", rec)
            if rec.get("family") and rec.get("factors"):
                bp.PREV[pid] = rec
            if rec.get("status") != "probed":
                why = fails(rec, None, None); continue
            f1 = side.submit(rdp.read_one, rec, a.reader); f2 = side.submit(ar.audit_one, rec, a.auditor); rd = au = None
            try:
                rd = f1.result(); put("r", rd)
            except Exception as e:  # noqa: BLE001
                put("r", {"error": f"{type(e).__name__}: {e}"[:300]})
            try:
                au = f2.result(); put("a", au)
            except Exception as e:  # noqa: BLE001
                print(f"[chain] audit error pid {pid}: {type(e).__name__}: {e}"[:200], flush=True)
            why = fails(rec, rd, au)
            if not why:
                break
        return pid, att, why

    n_ok = 0; by_att = {}
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(chain, pid, att) for pid, att in todo]
        for k, f in enumerate(as_completed(futs), 1):
            pid, att, why = f.result(); n_ok += not why; by_att[att] = by_att.get(att, 0) + (not why)
            if k % 10 == 0 or k == len(todo):
                print(f"[chain] {k}/{len(todo)} finished ({time.time() - t0:.0f}s), accepted {n_ok} (by attempt {dict(sorted(by_att.items()))}); last pid {pid}: "
                      f"{'accepted at attempt ' + str(att) if not why else 'dropped: ' + ', '.join(why)}", flush=True)
    print(f"[chain] done in {time.time() - t0:.0f}s: accepted {n_ok} of {len(todo)}", flush=True)


if __name__ == "__main__":
    main()
