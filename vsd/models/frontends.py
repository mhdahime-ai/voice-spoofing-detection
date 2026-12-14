"""Front-ends: turn a raw 16 kHz waveform (B, N) into a 2-D map (B, 1, F, T)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torchaudio.transforms as T

from .. import SAMPLE_RATE


class LFCCFrontend(nn.Module):
    """Linear-frequency cepstral coefficients + deltas (classic ASVspoof baseline)."""

    def __init__(self, n_lfcc: int = 20, n_fft: int = 512, win_length: int = 320, hop_length: int = 160):
        super().__init__()
        self.lfcc = T.LFCC(sample_rate=SAMPLE_RATE, n_lfcc=n_lfcc,
                           speckwargs={"n_fft": n_fft, "win_length": win_length, "hop_length": hop_length})
        self.delta = T.ComputeDeltas(win_length=3)
        self.out_dim = 3 * n_lfcc

    def forward(self, wav):
        with torch.autocast(device_type=wav.device.type, enabled=False):
            c = self.lfcc(wav.float())             # (B, n_lfcc, T)
            d1 = self.delta(c)
            d2 = self.delta(d1)
            x = torch.cat([c, d1, d2], dim=1)      # (B, 3*n_lfcc, T)
            x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-5)
        return x.unsqueeze(1)


class SincFrontend(nn.Module):
    """Fixed mel-spaced sinc band-pass filterbank on the raw waveform (as in AASIST)."""

    def __init__(self, n_filters: int = 70, kernel_size: int = 129, pool: int = 3):
        super().__init__()
        mel = lambda hz: 2595 * math.log10(1 + hz / 700)
        imel = lambda m: 700 * (10 ** (m / 2595) - 1)
        edges = torch.tensor([imel(m) for m in torch.linspace(mel(0), mel(SAMPLE_RATE / 2), n_filters + 1).tolist()])
        n = torch.arange(kernel_size) - (kernel_size - 1) / 2
        window = torch.hamming_window(kernel_size, periodic=False)
        filt = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            lo, hi = lo / SAMPLE_RATE, hi / SAMPLE_RATE
            h = 2 * hi * torch.sinc(2 * hi * n) - 2 * lo * torch.sinc(2 * lo * n)
            filt.append(h * window)
        self.register_buffer("filters", torch.stack(filt).unsqueeze(1))  # (F, 1, K)
        self.pool = nn.MaxPool2d((pool, pool))
        self.bn = nn.BatchNorm2d(1)
        self.act = nn.SELU()

    def forward(self, wav):
        x = nn.functional.conv1d(wav.unsqueeze(1), self.filters.to(wav.dtype), padding=self.filters.shape[-1] // 2)
        x = torch.abs(x).unsqueeze(1)          # (B, 1, F, N)
        return self.act(self.bn(self.pool(x)))


class SSLFrontend(nn.Module):
    """wav2vec 2.0 / XLS-R with a learned softmax-weighted sum of all hidden layers.

    pretrained: a Hugging Face model id (default facebook/wav2vec2-xls-r-300m),
                or None to build a tiny randomly initialised model (unit tests).
    freeze:     keep SSL weights fixed (fits a 16 GB GPU); only the layer
                weights and the projection are trained.
    """

    def __init__(self, pretrained: str | None = "facebook/wav2vec2-xls-r-300m",
                 freeze: bool = True, proj_dim: int = 128):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        if pretrained:
            self.ssl = Wav2Vec2Model.from_pretrained(pretrained)
        else:
            cfg = Wav2Vec2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                                 intermediate_size=128, conv_dim=(32,) * 7,
                                 num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4)
            self.ssl = Wav2Vec2Model(cfg)
        self.freeze = freeze
        if freeze:
            self.ssl.requires_grad_(False)
            self.ssl.eval()
        n_layers = self.ssl.config.num_hidden_layers + 1
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))
        self.proj = nn.Linear(self.ssl.config.hidden_size, proj_dim)
        self.act = nn.SELU()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.ssl.eval()  # keep dropout / feature-extractor norm stats fixed
        return self

    def forward(self, wav):
        ctx = torch.no_grad() if self.freeze else torch.enable_grad()
        with ctx:
            out = self.ssl(wav, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=0)                # (L, B, T, H)
        w = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        x = self.act(self.proj((w * hs).sum(0)))                  # (B, T, D)
        return x.transpose(1, 2).unsqueeze(1)                     # (B, 1, D, T)

    def layer_importance(self) -> list[float]:
        """Softmax layer weights — which SSL layers the detector relies on."""
        return torch.softmax(self.layer_weights.detach(), 0).tolist()
