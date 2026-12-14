"""Channel-aware augmentation (RQ2).

* RawBoost-style perturbations (after Tak et al., ICASSP 2022), simplified:
    - convolutive noise: random band filters + mild non-linearity
    - impulsive noise: sparse random spikes
    - stationary coloured additive noise at a random SNR
* Codec simulation through ffmpeg: MP3, Opus, AMR-NB and 8 kHz telephone band.

For the official RawBoost algorithms, port them from the authors' repository
and keep this module's interface (`np.ndarray -> np.ndarray` at 16 kHz).
"""
from __future__ import annotations

import os
import random
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy import signal

from . import SAMPLE_RATE


# ---------------------------------------------------------------- RawBoost-lite
def convolutive_noise(x: np.ndarray, n_bands: int = 5) -> np.ndarray:
    y = np.zeros_like(x)
    for _ in range(random.randint(1, n_bands)):
        lo = random.uniform(20, 3000)
        hi = min(lo + random.uniform(100, 3000), SAMPLE_RATE / 2 - 100)
        sos = signal.butter(random.choice([2, 4]), [lo, hi], btype="band", fs=SAMPLE_RATE, output="sos")
        y += random.uniform(0.3, 1.0) * signal.sosfilt(sos, x)
    y = y + 0.1 * random.uniform(0, 1) * np.tanh(3 * y)
    return _norm_like(y, x)


def impulsive_noise(x: np.ndarray, density: float = 0.01, max_gain: float = 0.5) -> np.ndarray:
    y = x.copy()
    n = int(len(x) * random.uniform(0, density))
    if n:
        idx = np.random.randint(0, len(x), n)
        y[idx] += np.random.uniform(-max_gain, max_gain, n) * np.abs(x).max()
    return y


def coloured_noise(x: np.ndarray, snr_db: tuple[float, float] = (10, 40)) -> np.ndarray:
    noise = np.random.randn(len(x))
    lo, hi = sorted(random.uniform(50, 7000) for _ in range(2))
    sos = signal.butter(2, [lo, max(hi, lo + 200)], btype="band", fs=SAMPLE_RATE, output="sos")
    noise = signal.sosfilt(sos, noise)
    p_x = np.mean(x ** 2) + 1e-12
    p_n = np.mean(noise ** 2) + 1e-12
    snr = random.uniform(*snr_db)
    return x + noise * np.sqrt(p_x / (p_n * 10 ** (snr / 10)))


def rawboost(x: np.ndarray, algos: tuple[str, ...] = ("conv", "imp", "noise")) -> np.ndarray:
    fns = {"conv": convolutive_noise, "imp": impulsive_noise, "noise": coloured_noise}
    for a in algos:
        x = fns[a](x)
    return x.astype(np.float32)


def _norm_like(y, ref):
    peak = np.abs(y).max() + 1e-9
    return y / peak * (np.abs(ref).max() + 1e-9)


# ---------------------------------------------------------------- codecs
CODECS = {
    # name: (ffmpeg encode args, container extension)
    "mp3_32k": (["-c:a", "libmp3lame", "-b:a", "32k"], "mp3"),
    "mp3_128k": (["-c:a", "libmp3lame", "-b:a", "128k"], "mp3"),
    "opus_16k": (["-c:a", "libopus", "-b:a", "16k"], "ogg"),
    "amrnb": (["-ar", "8000", "-c:a", "libopencore_amrnb", "-b:a", "12.2k"], "amr"),
    "tel8k": (["-ar", "8000", "-af", "highpass=f=300,lowpass=f=3400", "-c:a", "pcm_mulaw"], "wav"),
}


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def apply_codec(x: np.ndarray, codec: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Encode then decode `x` with `codec`; returns audio at `sr`, same length."""
    if codec not in CODECS:
        raise KeyError(f"Unknown codec {codec!r}; choose from {list(CODECS)}")
    args, ext = CODECS[codec]
    with tempfile.TemporaryDirectory() as d:
        src, enc, dec = (os.path.join(d, n) for n in ("in.wav", f"enc.{ext}", "out.wav"))
        sf.write(src, x, sr)
        run = lambda cmd: subprocess.run(cmd, check=True, capture_output=True)
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, *args, enc])
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", enc, "-ar", str(sr), "-ac", "1", dec])
        y, _ = sf.read(dec, dtype="float32")
    if len(y) >= len(x):
        return y[:len(x)]
    return np.pad(y, (0, len(x) - len(y)))


_SUPPORTED: list[str] | None = None


def supported_codecs() -> list[str]:
    """Codecs this machine's ffmpeg can actually run (AMR/Opus need extra libs). Cached."""
    global _SUPPORTED
    if _SUPPORTED is not None:
        return _SUPPORTED
    if not ffmpeg_available():
        _SUPPORTED = []
        return _SUPPORTED
    ok, probe = [], np.random.randn(SAMPLE_RATE // 2).astype(np.float32) * 0.1
    for c in CODECS:
        try:
            apply_codec(probe, c)
            ok.append(c)
        except (subprocess.CalledProcessError, OSError):
            pass
    _SUPPORTED = ok
    return ok


class Augmenter:
    """Callable used by SpoofDataset in training.

    p_rawboost / p_codec are applied independently; codec choice is uniform
    over the requested codecs that this machine's ffmpeg supports.
    """

    def __init__(self, p_rawboost: float = 0.5, p_codec: float = 0.0,
                 codecs: list[str] | None = None, rawboost_algos=("conv", "imp", "noise")):
        self.p_rawboost = p_rawboost
        self.p_codec = p_codec
        self.rawboost_algos = tuple(rawboost_algos)
        self.codecs = []
        if p_codec > 0:
            available = supported_codecs()
            wanted = codecs if codecs is not None else available
            self.codecs = [c for c in wanted if c in available]
            dropped = sorted(set(wanted) - set(self.codecs))
            if dropped:
                print(f"[augment] skipping codecs this ffmpeg can't run: {dropped}")
        if p_codec > 0 and not self.codecs:
            raise RuntimeError("Codec augmentation requested but no codec works with this ffmpeg.")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if random.random() < self.p_rawboost:
            x = rawboost(x, self.rawboost_algos)
        if self.codecs and random.random() < self.p_codec:
            x = apply_codec(x, random.choice(self.codecs))
        return x.astype(np.float32)
