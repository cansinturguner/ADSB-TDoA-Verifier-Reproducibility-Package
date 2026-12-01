"""Track-level comparison (protocol section 6b).

Decision unit: a track segment = one aircraft in one 120-s window of a
subset hour, with at least MIN_REPORTS reports. Per-report scores are turned
into ranks with the empirical CDF of benign per-report scores on the
conformal partition, then averaged per segment. B5 (Baege et al. 2023)
scores segments directly. A1T: one fixed airborne transmitter at a point of
the claimed segment sends the whole segment.
"""
import numpy as np

from attacks import ecef_height, radio_horizon_m
from features import local_frame
from sets import C_M_PER_NS

SEG_S = 120.0
MIN_REPORTS = 10


def segment_ids(b, seg_s=SEG_S, min_reports=MIN_REPORTS):
    key = b.aircraft.astype(np.int64) * 1000 + np.floor(b.t_server / seg_s).astype(np.int64)
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= min_reports
    seg = np.where(ok, inv, -1)
    return seg


def rank_transform(benign_scores):
    ref = np.sort(benign_scores[np.isfinite(benign_scores)])

    def f(s):
        r = np.searchsorted(ref, np.nan_to_num(s, nan=-np.inf), side="right") / max(len(ref), 1)
        return np.where(np.isnan(s), np.nan, r)
    return f


def segment_mean(values, seg):
    ok = (seg >= 0) & np.isfinite(values)
    n = seg.max() + 1 if len(seg) else 0
    s = np.bincount(seg[ok], weights=values[ok], minlength=n)
    c = np.bincount(seg[ok], minlength=n)
    out = np.full(n, np.nan)
    out[c > 0] = s[c > 0] / c[c > 0]
    return out


def a1t_attack(b, seg, seed, alt_range=(1000.0, 3000.0)):
    """Replace each segment's timing with one fixed airborne transmitter.

    The transmitter sits above the claimed position of a random report of
    the segment, at 1-3 km altitude (as in the drone case of Baege et al.).
    Receivers outside its radio line of sight are dropped.
    """
    rng = np.random.default_rng(seed)
    out = b.copy()
    nseg = seg.max() + 1
    pick = np.full(nseg, -1)
    for s_ in np.unique(seg[seg >= 0]):
        idx = np.where(seg == s_)[0]
        pick[s_] = rng.choice(idx)
    _, _, up = local_frame(b.claim)
    h = rng.uniform(alt_range[0], alt_range[1], nseg)
    base = b.claim[np.maximum(pick, 0)]
    ground = base - (b.alt_m[np.maximum(pick, 0)])[:, None] * up[np.maximum(pick, 0)]
    p_seg = ground + h[:, None] * up[np.maximum(pick, 0)]
    valid = seg >= 0
    p_att = np.where(valid[:, None], p_seg[np.maximum(seg, 0)], b.claim)
    med = np.nanmedian(np.where(b.mask, b.tau, np.nan), axis=1)
    e = np.where(b.mask, b.tau - med[:, None], 0.0)
    d_att = np.linalg.norm(b.rx_xyz - p_att[:, None, :], axis=-1)
    d_claim = np.linalg.norm(b.rx_xyz - b.claim[:, None, :], axis=-1)
    tau_new = np.where(b.mask, med[:, None] + (d_att - d_claim) / C_M_PER_NS + e, 0.0)
    h_tx = np.where(valid, h[np.maximum(seg, 0)], 0.0)
    los = d_att <= radio_horizon_m(h_tx[:, None], np.maximum(ecef_height(b.rx_xyz), 10.0))
    out.tau = np.where(valid[:, None], tau_new, b.tau)
    out.mask = np.where(valid[:, None], b.mask & los, b.mask)
    return out


def track_offset_attack(b, seg, dist_m, seed):
    """A0 at segment level: every report of a segment moves by the same vector."""
    from features import set_claim
    rng = np.random.default_rng(seed)
    nseg = seg.max() + 1
    ang = rng.uniform(0, 2 * np.pi, nseg)
    east, north, _ = local_frame(b.claim)
    a = np.where(seg >= 0, ang[np.maximum(seg, 0)], 0.0)
    move = dist_m * (np.cos(a)[:, None] * east + np.sin(a)[:, None] * north)
    move[seg < 0] = 0.0
    return set_claim(b.copy(), b.claim + move)
