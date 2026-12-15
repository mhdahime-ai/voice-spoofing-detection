"""Shared inference code for the web app and the REST API.

Loads a checkpoint folder (best.pt + optional calibration.json and
ood_threshold.json written by evaluate.py) and scores one clip.
Long clips are split into ~4-second windows; window scores are averaged.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF

from . import SAMPLE_RATE
from .calibration import LogisticCalibrator, energy_score
from .data import fix_length
from .models import SpoofDetector, build_model, load_weights


@dataclass
class Verdict:
    decision: str              # "Real", "Fake" or "Not sure"
    bona_fide_probability: float
    llr: float
    trusted: bool | None       # None when no OOD threshold is available
    segments: int
    duration_s: float

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


class Detector:
    def __init__(self, ckpt_path: str | Path, device: str | None = None):
        ckpt_path = Path(ckpt_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model = build_model(ck["config"]["model"])
        load_weights(self.model, ck["model"])
        self.model.to(self.device).eval()
        self.n = ck["config"]["model"].get("num_samples", 64_600)
        self.name = ck["config"].get("run_name", ckpt_path.parent.name)
        cal, ood = ckpt_path.parent / "calibration.json", ckpt_path.parent / "ood_threshold.json"
        self.cal = LogisticCalibrator.load(cal) if cal.exists() else None
        self.ood = json.loads(ood.read_text())["threshold"] if ood.exists() else None

    @torch.no_grad()
    def score(self, wav: np.ndarray, sr: int, margin: float = 1.0) -> Verdict:
        """Score one clip. `margin` = |LLR| below which the answer is 'Not sure'."""
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim == 2:
            wav = wav.mean(axis=1) if wav.shape[1] <= 2 else wav.mean(axis=0)
        if np.abs(wav).max() > 1.5:          # int16 audio from a browser mic
            wav = wav / 32768.0
        if sr != SAMPLE_RATE:
            wav = AF.resample(torch.from_numpy(wav), sr, SAMPLE_RATE).numpy()
        if len(wav) < SAMPLE_RATE // 2:
            raise ValueError("Clip is shorter than 0.5 seconds.")
        starts = range(0, max(len(wav) - self.n, 0) + 1, self.n)
        batch = torch.from_numpy(np.stack([fix_length(wav[i:i + self.n], self.n, False) for i in starts]))
        logits = self.model(batch.to(self.device))
        raw = float(SpoofDetector.score(logits).mean())
        energy = float(energy_score(logits.float()).mean())
        llr = float(self.cal.transform(raw)) if self.cal else raw
        trusted = None if self.ood is None else bool(energy >= self.ood)
        if trusted is False or abs(llr) < margin:
            decision = "Not sure"
        else:
            decision = "Real" if llr > 0 else "Fake"
        return Verdict(decision, float(1 / (1 + np.exp(-llr))), llr, trusted, len(batch),
                       len(wav) / SAMPLE_RATE)
