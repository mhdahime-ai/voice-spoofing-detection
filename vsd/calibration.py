"""Score calibration and out-of-distribution (OOD) flagging (RQ4)."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import numpy as np
import torch


@dataclass
class LogisticCalibrator:
    """Affine map  llr = a * score + b, fitted on a dev set.

    Fitted with prior-weighted logistic regression so the output behaves
    like a log-likelihood ratio (target prior removed), which is what
    actDCF and Cllr assume.
    """
    a: float = 1.0
    b: float = 0.0

    def fit(self, scores, labels, prior: float = 0.5, iters: int = 200):
        s = torch.tensor(np.asarray(scores), dtype=torch.float64)
        y = torch.tensor(np.asarray(labels), dtype=torch.float64)
        n1, n0 = y.sum(), (1 - y).sum()
        w = torch.where(y == 1, prior / n1, (1 - prior) / n0)
        logit_prior = float(np.log(prior / (1 - prior)))
        a = torch.ones(1, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([a, b], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = a * s + b + logit_prior
            loss = (w * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.a, self.b = a.item(), b.item()
        return self

    def transform(self, scores):
        return self.a * np.asarray(scores) + self.b

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


def energy_score(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Negative free energy; LOW values suggest out-of-distribution input.

    logits: (batch, 2) classifier outputs.
    """
    return temperature * torch.logsumexp(logits / temperature, dim=-1)


def ood_threshold(dev_energy, coverage: float = 0.95) -> float:
    """Threshold that keeps `coverage` of in-domain dev utterances as 'trusted'."""
    return float(np.quantile(np.asarray(dev_energy), 1 - coverage))
