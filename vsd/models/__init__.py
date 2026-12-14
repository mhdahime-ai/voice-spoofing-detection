"""Model factory.  A model = front-end (waveform -> 2-D map) + back-end (map -> logits)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .backends import AASISTLite, LCNN
from .frontends import LFCCFrontend, SincFrontend, SSLFrontend


class SpoofDetector(nn.Module):
    def __init__(self, frontend: nn.Module, backend: nn.Module):
        super().__init__()
        self.frontend = frontend
        self.backend = backend

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.backend(self.frontend(wav))

    @staticmethod
    def score(logits: torch.Tensor) -> torch.Tensor:
        """Bona fide log-odds: higher = more likely genuine."""
        logits = logits.float()
        return logits[:, 1] - logits[:, 0]


def build_model(cfg: dict) -> SpoofDetector:
    """cfg example: {"frontend": {"name": "ssl", "freeze": true}, "backend": {"name": "aasist_lite"}}"""
    fe_cfg = dict(cfg.get("frontend", {}))
    be_cfg = dict(cfg.get("backend", {}))
    fe_name, be_name = fe_cfg.pop("name"), be_cfg.pop("name")
    frontends = {"lfcc": LFCCFrontend, "sinc": SincFrontend, "ssl": SSLFrontend}
    backends = {"lcnn": LCNN, "aasist_lite": AASISTLite}
    if fe_name not in frontends or be_name not in backends:
        raise KeyError(f"Unknown model parts: frontend={fe_name}, backend={be_name}")
    model = SpoofDetector(frontends[fe_name](**fe_cfg), backends[be_name](**be_cfg))
    # Materialise lazy layers with a dummy pass so optimisers see all parameters.
    with torch.no_grad():
        model.eval()
        model(torch.zeros(2, cfg.get("num_samples", 64_600)))
        model.train()
    return model


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
