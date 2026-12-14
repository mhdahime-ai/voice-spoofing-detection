"""Back-ends: map a 2-D feature map (B, 1, F, T) to logits (B, 2).

Logit index 1 = bona fide. Detection score = logit[1] - logit[0].
"""
from __future__ import annotations

import torch
import torch.nn as nn


# ------------------------------------------------------------------ LCNN
class MaxFeatureMap(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.max(a, b)


class MaxFeatureMapLinear(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=-1)
        return torch.max(a, b)


def _mfm_conv(cin, cout, k, s=1, p=0):
    return nn.Sequential(nn.Conv2d(cin, 2 * cout, k, s, p), MaxFeatureMap())


class LCNN(nn.Module):
    """Light CNN (Lavrentyeva et al., 2019) with global pooling over time."""

    def __init__(self, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            _mfm_conv(1, 32, 5, 1, 2), nn.MaxPool2d(2),
            _mfm_conv(32, 32, 1), nn.BatchNorm2d(32), _mfm_conv(32, 48, 3, 1, 1),
            nn.MaxPool2d(2), nn.BatchNorm2d(48),
            _mfm_conv(48, 48, 1), nn.BatchNorm2d(48), _mfm_conv(48, 64, 3, 1, 1),
            nn.MaxPool2d(2),
            _mfm_conv(64, 64, 1), nn.BatchNorm2d(64), _mfm_conv(64, 32, 3, 1, 1),
            nn.BatchNorm2d(32), _mfm_conv(32, 32, 1), nn.BatchNorm2d(32), _mfm_conv(32, 32, 3, 1, 1),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.LazyLinear(160), MaxFeatureMapLinear(), nn.Linear(80, 2))

    def forward(self, x):
        x = self.net(x)                         # (B, C, F', T')
        x = x.mean(dim=-1).flatten(1)           # average over time
        return self.head(x)


# ------------------------------------------------------------------ AASIST-lite
class ResBlock(nn.Module):
    def __init__(self, cin, cout, first=False):
        super().__init__()
        self.bn1 = None if first else nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, (2, 3), padding=(1, 1))
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, (2, 3), padding=(0, 1))
        self.down = nn.Conv2d(cin, cout, (1, 3), padding=(0, 1)) if cin != cout else None
        self.act = nn.SELU()
        self.pool = nn.MaxPool2d((1, 3))

    def forward(self, x):
        idt = x
        out = x if self.bn1 is None else self.act(self.bn1(x))
        out = self.conv2(self.act(self.bn2(self.conv1(out))))
        if self.down is not None:
            idt = self.down(idt)
        return self.pool(out + idt)


class GraphAttention(nn.Module):
    """Single-head graph attention over a fully connected node set."""

    def __init__(self, d_in, d_out, temp: float = 1.0):
        super().__init__()
        self.att = nn.Linear(d_in, d_in)
        self.att_w = nn.Parameter(torch.randn(d_in, 1) * 0.02)
        self.proj_att = nn.Linear(d_in, d_out)
        self.proj_self = nn.Linear(d_in, d_out)
        self.bn = nn.BatchNorm1d(d_out)
        self.act = nn.SELU()
        self.temp = temp

    def forward(self, x):                      # x: (B, N, D)
        pair = x.unsqueeze(2) * x.unsqueeze(1)  # (B, N, N, D)
        a = torch.tanh(self.att(pair)) @ self.att_w.to(x.dtype)
        a = torch.softmax(a.squeeze(-1) / self.temp, dim=-1)  # (B, N, N)
        out = self.proj_att(a @ x) + self.proj_self(x)
        return self.act(self.bn(out.transpose(1, 2)).transpose(1, 2))


class GraphPool(nn.Module):
    """Keep the top-k scoring nodes (graph pooling)."""

    def __init__(self, d, ratio):
        super().__init__()
        self.score = nn.Linear(d, 1)
        self.ratio = ratio

    def forward(self, x):
        s = torch.sigmoid(self.score(x))       # (B, N, 1)
        k = max(1, int(x.shape[1] * self.ratio))
        idx = s.squeeze(-1).topk(k, dim=1).indices
        x = x * s
        return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


class AASISTLite(nn.Module):
    """Simplified AASIST (Jung et al., 2022).

    Keeps the core idea — separate spectral and temporal graphs from a
    residual encoder, graph attention + pooling on each, then a joint
    heterogeneous graph with a learnable master node — but with fewer
    layers. Port the official clovaai/aasist code for exact reproduction.
    """

    def __init__(self, channels=(32, 32, 64, 64), gat_dim: int = 64, dropout: float = 0.5):
        super().__init__()
        c = channels
        self.encoder = nn.Sequential(
            ResBlock(1, c[0], first=True), ResBlock(c[0], c[1]), ResBlock(c[1], c[2]), ResBlock(c[2], c[3]),
        )
        self.bn = nn.BatchNorm2d(c[3])
        self.act = nn.SELU()
        self.gat_s = GraphAttention(c[3], gat_dim)
        self.gat_t = GraphAttention(c[3], gat_dim)
        self.pool_s = GraphPool(gat_dim, 0.5)
        self.pool_t = GraphPool(gat_dim, 0.5)
        self.gat_st = GraphAttention(gat_dim, gat_dim)
        self.master = nn.Parameter(torch.randn(1, 1, gat_dim) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * gat_dim, 2)

    def embed(self, x):
        x = self.act(self.bn(self.encoder(x)))  # (B, C, F', T')
        spec = x.abs().max(dim=3).values.transpose(1, 2)   # (B, F', C) spectral nodes
        temp = x.abs().max(dim=2).values.transpose(1, 2)   # (B, T', C) temporal nodes
        gs = self.pool_s(self.gat_s(spec))
        gt = self.pool_t(self.gat_t(temp))
        m = self.master.expand(x.shape[0], -1, -1).to(gs.dtype)
        joint = self.gat_st(torch.cat([m, gs, gt], dim=1))
        m_out, rest = joint[:, 0], joint[:, 1:]
        ns = gs.shape[1]
        s_nodes, t_nodes = rest[:, :ns], rest[:, ns:]
        return torch.cat([t_nodes.abs().max(1).values, t_nodes.mean(1),
                          s_nodes.abs().max(1).values, m_out], dim=1)

    def forward(self, x):
        return self.out(self.drop(self.embed(x)))
