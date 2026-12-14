"""Generate a tiny synthetic 'dataset' to smoke-test the pipeline end to end.

NOT speech and NOT a benchmark: 'bona fide' = harmonic tones with jitter and
breath-like noise; 'spoof' = cleaner tones with a vocoder-like spectral notch.
The point is only that train.py / evaluate.py run and the model can learn.

    python scripts/make_synthetic_data.py --out data/synthetic --n 120
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsd import SAMPLE_RATE  # noqa: E402
from vsd.data import write_manifest  # noqa: E402


def _voice(rng, spoof: bool, dur: float):
    t = np.arange(int(dur * SAMPLE_RATE)) / SAMPLE_RATE
    f0 = rng.uniform(90, 250) * (1 + (0 if spoof else 0.03) * np.sin(2 * np.pi * rng.uniform(3, 7) * t))
    phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
    x = sum(np.sin(k * phase) / k for k in range(1, 12))
    x = x * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(1, 4) * t) ** 2)
    if spoof:
        sos = signal.butter(4, [3800, 4400], btype="bandstop", fs=SAMPLE_RATE, output="sos")
        x = signal.sosfilt(sos, x)
    else:
        x = x + 0.05 * rng.standard_normal(len(t))
    return (0.3 * x / np.abs(x).max()).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--n", type=int, default=120, help="utterances per split")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for split in ["train", "dev", "eval"]:
        d = a.out / split
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.n):
            spoof = i % 2 == 1
            p = d / f"{split}_{i:05d}.wav"
            sf.write(p, _voice(rng, spoof, rng.uniform(2, 5)), SAMPLE_RATE)
            rows.append({"path": str(p.resolve()), "label": int(not spoof), "dataset": "synthetic",
                         "split": split, "attack": f"S{i % 6 // 2}" if spoof else "-",
                         "group": "clean"})
    write_manifest(rows, a.out / "manifest.csv")
    print(f"Wrote {len(rows)} files and {a.out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
