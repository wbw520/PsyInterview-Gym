"""Extract only the transcript CSVs from the E-DAIC participant tarballs (EULA data: stays under data/, never committed,
never sent to a hosted model). The transcript is the last tar member, so each archive is streamed once.

    python scripts/edaic_transcripts.py [--workers 32]
Writes data/edaic/transcripts/<id>_Transcript.csv and prints a one-line summary.
"""
from __future__ import annotations
IG_ROOT = __import__("os").environ.get("IG_ROOT", ".")

import argparse
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(IG_ROOT + "")
SRC = ROOT / "data/edaic/data"
DST = ROOT / "data/edaic/transcripts"


def one(tgz: str) -> str:
    pid = Path(tgz).name.split("_")[0]
    out = DST / f"{pid}_Transcript.csv"
    if out.exists() and out.stat().st_size > 0:
        return "skip"
    with tarfile.open(tgz, "r|gz") as tf:                  # streaming mode: one pass over the archive
        for m in tf:
            if m.name.endswith("_Transcript.csv"):
                data = tf.extractfile(m).read()
                out.write_bytes(data)
                return "ok"
    return "missing"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=32); a = ap.parse_args()
    DST.mkdir(parents=True, exist_ok=True)
    files = sorted(str(p) for p in SRC.glob("*_P.tar.gz"))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, files))
    print({k: res.count(k) for k in set(res)}, "->", DST)


if __name__ == "__main__":
    main()
