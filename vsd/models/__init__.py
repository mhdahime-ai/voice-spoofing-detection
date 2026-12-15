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


FROZEN_PREFIX = "frontend.ssl."


def weights_to_save(model: SpoofDetector) -> dict:
    """State dict without a frozen SSL model (it is re-downloaded from Hugging Face),
    so an XLS-R checkpoint is a few MB instead of ~1.2 GB."""
    sd = model.state_dict()
    fe = model.frontend
    if getattr(fe, "freeze", False) and hasattr(fe, "ssl"):
        sd = {k: v for k, v in sd.items() if not k.startswith(FROZEN_PREFIX)}
    return sd


def load_weights(model: SpoofDetector, sd: dict) -> None:
    """Load weights saved by weights_to_save (or a full state dict)."""
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith(FROZEN_PREFIX)]
    if bad or unexpected:
        raise RuntimeError(f"Checkpoint does not match the model: missing={bad[:5]} unexpected={unexpected[:5]}")


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
