"""Learned set verifiers: Set Transformer and DeepSets.

Input per receiver (element features):
  residual around the set median, as r/sigma (clipped) and signed log10(1+|r|)
  receiver noise scale sigma (dev data), range, elevation,
  unit direction claim->receiver in the local east/north/up frame,
  optional RSSI (ablation only).
Global features: receiver count, claimed altitude, horizontal DOP.
Output: one logit per report (attack vs benign).
"""
import numpy as np
import torch
import torch.nn as nn

from features import geometry, local_frame

ELEM_BASE = ["r_over_sigma", "slog_r", "log_sigma", "range", "elev", "u_e", "u_n", "u_u"]


HYBRID = True  # analytic scores as extra global inputs (set before training; recorded in the run report)


def analytic_inputs(b):
    from scores import score_chi2, score_huber, score_mad, score_pos_glrt
    chi = np.clip(score_chi2(b), 0, 300)
    hub = np.clip(score_huber(b), 0, 300)
    glr = np.clip(score_pos_glrt(b), 0, 300)
    mad = np.log10(1.0 + np.nan_to_num(score_mad(b), nan=0.0))
    return np.stack([np.log10(1 + chi), np.log10(1 + hub), np.log10(1 + glr), mad / 3.0], axis=-1)


def featurize(b, use_rssi=False):
    med = np.nanmedian(np.where(b.mask, b.tau, np.nan), axis=1)
    r = np.where(b.mask, b.tau - med[:, None], 0.0)
    rng_km, elev, hdop = geometry(b)
    east, north, up = local_frame(b.claim)
    v = b.rx_xyz - b.claim[:, None, :]
    u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0)
    cols = [
        np.clip(r / b.sigma, -50, 50) / 10.0,
        np.sign(r) * np.log10(1.0 + np.abs(r)) / 3.0,
        np.log10(b.sigma) - 1.5,
        rng_km / 300.0,
        elev / 90.0,
        (u * east[:, None, :]).sum(-1),
        (u * north[:, None, :]).sum(-1),
        (u * up[:, None, :]).sum(-1),
    ]
    if use_rssi:
        cols.append((b.rssi - 100.0) / 50.0)
    x = np.stack(cols, axis=-1) * b.mask[..., None]
    g = np.stack([b.n / 8.0, b.alt_m / 10_000.0, np.log10(hdop + 1e-3) / 2.0], axis=-1)
    if HYBRID:
        g = np.concatenate([g, analytic_inputs(b)], axis=-1)
    return x.astype(np.float32), g.astype(np.float32), b.mask.copy()


class MAB(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, q, k, key_pad):
        h = self.ln1(q + self.att(q, k, k, key_padding_mask=key_pad, need_weights=False)[0])
        return self.ln2(h + self.ff(h))


class SetTransformer(nn.Module):
    """Two self-attention blocks and attention pooling (PMA) with one seed."""

    def __init__(self, d_in, d_glob, d=64, heads=4, blocks=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
        self.sab = nn.ModuleList([MAB(d, heads) for _ in range(blocks)])
        self.seed = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        self.pma = MAB(d, heads)
        self.head = nn.Sequential(nn.Linear(d + d_glob, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x, g, mask):
        pad = ~mask
        h = self.inp(x)
        for blk in self.sab:
            h = blk(h, h, pad)
        z = self.pma(self.seed.expand(len(x), -1, -1), h, pad)[:, 0]
        return self.head(torch.cat([z, g], dim=-1))[:, 0]


class DeepSets(nn.Module):
    def __init__(self, d_in, d_glob, d=64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.rho = nn.Sequential(nn.Linear(2 * d + d_glob, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x, g, mask):
        h = self.phi(x) * mask[..., None]
        n = mask.sum(1, keepdim=True).clamp(min=1)
        mean = h.sum(1) / n
        mx = h.masked_fill(~mask[..., None], -1e4).max(1).values
        return self.rho(torch.cat([mean, mx, g], dim=-1))[:, 0]


def build(name, d_in, d_glob):
    if name == "set_transformer":
        return SetTransformer(d_in, d_glob)
    if name == "deepsets":
        return DeepSets(d_in, d_glob)
    raise ValueError(name)
