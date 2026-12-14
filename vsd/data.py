"""Manifest-based audio datasets.

Every dataset (ASVspoof 5, In-the-Wild, MLAAD, ...) is first converted to a
CSV manifest by `scripts/prepare_manifests.py`, so training and evaluation
code never needs to know a dataset's folder layout.

Manifest columns:
    path      absolute or manifest-relative path to the audio file
    label     1 = bona fide, 0 = spoof
    dataset   e.g. asvspoof5, itw, mlaad
    split     train / dev / eval
    attack    attack ID or generator name ('-' for bona fide)
    group     free grouping key: language, codec, TTS family, speaker ...
"""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset

from . import SAMPLE_RATE, DEFAULT_NUM_SAMPLES

MANIFEST_FIELDS = ["path", "label", "dataset", "split", "attack", "group"]


def read_manifest(path: str | Path, split: str | None = None) -> list[dict]:
    path = Path(path)
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if split and r.get("split") != split:
                continue
            p = Path(r["path"])
            if not p.is_absolute():
                p = (path.parent / p).resolve()
            r["path"] = str(p)
            r["label"] = int(r["label"])
            rows.append(r)
    if not rows:
        raise ValueError(f"No rows read from {path} (split={split!r}).")
    return rows


def write_manifest(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "-") for k in MANIFEST_FIELDS})


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load mono float32 audio at `sr` Hz."""
    wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if file_sr != sr:
        wav = AF.resample(torch.from_numpy(wav), file_sr, sr).numpy()
    return wav


def fix_length(wav: np.ndarray, n: int, random_crop: bool) -> np.ndarray:
    """Crop or repeat-pad to exactly n samples (repeat padding as in AASIST)."""
    if len(wav) == 0:
        return np.zeros(n, dtype=np.float32)
    if len(wav) >= n:
        start = random.randint(0, len(wav) - n) if random_crop else 0
        return wav[start:start + n]
    reps = int(np.ceil(n / len(wav)))
    return np.tile(wav, reps)[:n]


class SpoofDataset(Dataset):
    def __init__(self, rows: list[dict], num_samples: int = DEFAULT_NUM_SAMPLES,
                 train: bool = False, augment: Callable[[np.ndarray], np.ndarray] | None = None):
        self.rows = rows
        self.num_samples = num_samples
        self.train = train
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        wav = load_audio(r["path"])
        if self.train and self.augment is not None:
            wav = self.augment(wav)
        wav = fix_length(wav, self.num_samples, random_crop=self.train)
        return torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)), r["label"], i


def balanced_sampler_weights(rows: list[dict]) -> torch.Tensor:
    """Per-sample weights giving bona fide and spoof equal total weight."""
    labels = np.array([r["label"] for r in rows])
    n1, n0 = labels.sum(), len(labels) - labels.sum()
    w = np.where(labels == 1, 0.5 / max(n1, 1), 0.5 / max(n0, 1))
    return torch.tensor(w, dtype=torch.double)


def stratified_subset(rows: list[dict], fraction: float, seed: int = 0) -> list[dict]:
    """Keep `fraction` of rows per (label, attack) stratum."""
    rng = random.Random(seed)
    buckets: dict[tuple, list] = {}
    for r in rows:
        buckets.setdefault((r["label"], r["attack"]), []).append(r)
    out = []
    for items in buckets.values():
        k = max(1, round(len(items) * fraction))
        out.extend(rng.sample(items, k))
    rng.shuffle(out)
    return out
