"""Evaluation metrics for spoofing countermeasures.

All functions take `scores` (higher = more bona fide) and `labels`
(1 = bona fide, 0 = spoof) as 1-D numpy arrays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ASVspoof 5 Track 1 cost parameters (check against the official
# evaluation package before reporting final numbers).
P_SPOOF = 0.05
C_MISS = 1.0
C_FA = 10.0


def _split(scores: np.ndarray, labels: np.ndarray):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    bona, spoof = scores[labels == 1], scores[labels == 0]
    if len(bona) == 0 or len(spoof) == 0:
        raise ValueError("Need at least one bona fide and one spoof score.")
    return bona, spoof


def det_curve(scores, labels):
    """Return (thresholds, P_miss, P_fa) over every candidate threshold.

    P_miss = bona fide rejected (score < t); P_fa = spoof accepted (score >= t).
    """
    bona, spoof = _split(scores, labels)
    all_scores = np.concatenate([bona, spoof])
    is_bona = np.concatenate([np.ones_like(bona), np.zeros_like(spoof)])
    order = np.argsort(all_scores, kind="mergesort")
    sorted_scores, is_bona = all_scores[order], is_bona[order]
    miss = np.concatenate([[0], np.cumsum(is_bona)]) / len(bona)
    fa = 1 - np.concatenate([[0], np.cumsum(1 - is_bona)]) / len(spoof)
    thresholds = np.concatenate([[sorted_scores[0] - 1e-6], sorted_scores + 1e-6])
    return thresholds, miss, fa


def compute_eer(scores, labels) -> tuple[float, float]:
    """Equal Error Rate (as a fraction) and its threshold."""
    thr, miss, fa = det_curve(scores, labels)
    idx = np.nanargmin(np.abs(miss - fa))
    return float((miss[idx] + fa[idx]) / 2), float(thr[idx])


def _dcf(miss, fa, p_spoof=P_SPOOF, c_miss=C_MISS, c_fa=C_FA):
    raw = c_miss * (1 - p_spoof) * miss + c_fa * p_spoof * fa
    default = min(c_miss * (1 - p_spoof), c_fa * p_spoof)
    return raw / default


def min_dcf(scores, labels, **kw) -> float:
    """Normalised minimum detection cost over all thresholds."""
    _, miss, fa = det_curve(scores, labels)
    return float(np.min(_dcf(miss, fa, **kw)))


def act_dcf(scores, labels, p_spoof=P_SPOOF, c_miss=C_MISS, c_fa=C_FA) -> float:
    """Actual DCF assuming scores are calibrated log-likelihood ratios."""
    bona, spoof = _split(scores, labels)
    thr = np.log((c_fa * p_spoof) / (c_miss * (1 - p_spoof)))
    miss = np.mean(bona < thr)
    fa = np.mean(spoof >= thr)
    return float(_dcf(miss, fa, p_spoof, c_miss, c_fa))


def cllr(scores, labels) -> float:
    """Log-likelihood-ratio cost (bits). Assumes scores are natural-log LLRs."""
    bona, spoof = _split(scores, labels)
    c_b = np.mean(np.logaddexp(0, -bona)) / np.log(2)
    c_s = np.mean(np.logaddexp(0, spoof)) / np.log(2)
    return float(0.5 * (c_b + c_s))


def bootstrap_eer_ci(scores, labels, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for EER, resampling bona fide and spoof separately."""
    bona, spoof = _split(scores, labels)
    rng = np.random.default_rng(seed)
    eers = np.empty(n_boot)
    for i in range(n_boot):
        b = rng.choice(bona, len(bona), replace=True)
        s = rng.choice(spoof, len(spoof), replace=True)
        eers[i] = compute_eer(np.concatenate([b, s]),
                              np.concatenate([np.ones(len(b)), np.zeros(len(s))]))[0]
    return float(np.quantile(eers, alpha / 2)), float(np.quantile(eers, 1 - alpha / 2))


@dataclass
class Report:
    n_bona: int
    n_spoof: int
    eer: float
    eer_ci: tuple[float, float]
    min_dcf: float
    act_dcf: float
    cllr: float

    def as_row(self) -> dict:
        return {
            "n_bona": self.n_bona, "n_spoof": self.n_spoof,
            "EER_%": round(100 * self.eer, 3),
            "EER_CI_%": f"[{100 * self.eer_ci[0]:.2f}, {100 * self.eer_ci[1]:.2f}]",
            "minDCF": round(self.min_dcf, 4), "actDCF": round(self.act_dcf, 4),
            "Cllr": round(self.cllr, 4),
        }


def full_report(scores, labels, n_boot: int = 1000) -> Report:
    bona, spoof = _split(scores, labels)
    return Report(
        n_bona=len(bona), n_spoof=len(spoof),
        eer=compute_eer(scores, labels)[0],
        eer_ci=bootstrap_eer_ci(scores, labels, n_boot=n_boot) if n_boot else (float("nan"),) * 2,
        min_dcf=min_dcf(scores, labels),
        act_dcf=act_dcf(scores, labels),
        cllr=cllr(scores, labels),
    )
