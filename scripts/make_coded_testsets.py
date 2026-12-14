"""Build Test E: coded / telephone copies of an evaluation manifest.

    python scripts/make_coded_testsets.py --manifest manifests/itw.csv --split eval \
        --out_dir data/coded/itw --codecs mp3_32k opus_16k tel8k --max_files 4000

Writes one manifest per codec (next to the audio) with `group` set to the codec
name, so evaluate.py can break results down by codec. --max_files takes a
balanced random sample to keep Colab runs short.
"""
from __future__ import annotations

import argparse
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsd import SAMPLE_RATE  # noqa: E402
from vsd.augment import apply_codec, supported_codecs  # noqa: E402
from vsd.data import load_audio, read_manifest, write_manifest  # noqa: E402


def _one(job):
    src, dst, codec = job
    if not Path(dst).exists():
        sf.write(dst, apply_codec(load_audio(src), codec), SAMPLE_RATE)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--codecs", nargs="+", default=None)
    ap.add_argument("--max_files", type=int, default=0, help="0 = all; else a balanced random sample")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    available = supported_codecs()
    codecs = a.codecs or available
    for c in codecs:
        if c not in available:
            sys.exit(f"Codec {c} not supported by this ffmpeg (available: {available})")
    rows = read_manifest(a.manifest, split=a.split)
    if a.max_files and len(rows) > a.max_files:
        rng = random.Random(0)
        bona = [r for r in rows if r["label"] == 1]
        spoof = [r for r in rows if r["label"] == 0]
        half = a.max_files // 2
        rows = rng.sample(bona, min(half, len(bona))) + rng.sample(spoof, min(half, len(spoof)))
    for codec in codecs:
        d = (a.out_dir / codec).resolve()
        d.mkdir(parents=True, exist_ok=True)
        jobs = [(r["path"], str(d / f"{i:07d}.wav"), codec) for i, r in enumerate(rows)]
        with ProcessPoolExecutor(a.workers) as ex:
            outs = list(ex.map(_one, jobs, chunksize=32))
        coded = [{**r, "path": o, "group": codec} for r, o in zip(rows, outs)]
        write_manifest(coded, d / "manifest.csv")
        print(f"{codec}: {len(coded)} files -> {d / 'manifest.csv'}")


if __name__ == "__main__":
    main()
