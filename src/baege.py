"""B5: track-level pairwise-variance test after Baege et al. (2023).

For track f (one aircraft in one subset hour) and receiver pair (i, j):
    x_m = (t_i - t_j) - (|p_m - s_i| - |p_m - s_j|) / c        (their Eq. 9)
over the reports m of f heard by both receivers. The characteristic
variance is the sample variance of x_m. A receiver k is kept if the median
of all its pair variances is at most T_sensor (Eq. 12). A track's score is the
median variance over pairs of kept receivers (Eq. 13); the track is flagged
when the score exceeds T_track.

Raw timestamps are used (no clock model): constant offsets cancel in the
variance. Values the paper does not give (m_pair, d_pair, T_sensor) are
parameters here and are set on development data.
"""
import numpy as np
import pandas as pd

from sets import C_M_PER_NS


def pair_table(b, track_id, raw_tau=None):
    """Long table of (track, i, j, x) for every report and receiver pair.

    b is a Batch; tau in b is calibrated, but a constant per-receiver offset
    and a slow drift do not change the variance much over one track, so
    b.tau can be used directly. raw_tau overrides it.
    """
    tau = b.tau if raw_tau is None else raw_tau
    M, K = b.mask.shape
    rows = []
    iu, ju = np.triu_indices(K, 1)
    both = b.mask[:, iu] & b.mask[:, ju]
    m_idx, p_idx = np.nonzero(both)
    i_slot, j_slot = iu[p_idx], ju[p_idx]
    si, sj = b.sensor[m_idx, i_slot], b.sensor[m_idx, j_slot]
    # order the pair so that si < sj
    swap = si > sj
    x = tau[m_idx, i_slot] - tau[m_idx, j_slot]  # emission-time difference = measured minus expected TDoA
    x = np.where(swap, -x, x)
    lo, hi = np.where(swap, sj, si), np.where(swap, si, sj)
    dist = np.linalg.norm(b.rx_xyz[m_idx, i_slot] - b.rx_xyz[m_idx, j_slot], axis=-1)
    return pd.DataFrame({"track": track_id[m_idx], "i": lo, "j": hi, "x": x, "baseline_km": dist / 1000.0})


def characteristic_variances(pt, m_pair=10, d_pair_km=20.0, robust=False):
    """Sample variance per (track, pair), as published. robust=True (B5r, our
    change) uses (1.4826 * MAD)^2 instead, so single timestamp artefacts
    (e.g. integer-second jumps) do not dominate."""
    pt = pt[pt.baseline_km >= d_pair_km]
    g = pt.groupby(["track", "i", "j"]).x
    n = g.size().rename("n")
    if robust:
        med = g.transform("median")
        dev = (pt.x - med).abs()
        mad = dev.groupby([pt.track, pt.i, pt.j]).median()
        v = ((1.4826 * mad) ** 2).rename("var")
    else:
        v = g.var(ddof=1).rename("var")
    out = pd.concat([v, n], axis=1).reset_index()
    return out[out.n >= m_pair]


def select_sensors(cv, t_sensor):
    both = pd.concat([cv[["i", "var"]].rename(columns={"i": "k"}), cv[["j", "var"]].rename(columns={"j": "k"})])
    med = both.groupby("k")["var"].median()
    return set(med[med <= t_sensor].index.tolist()), med


def track_scores(cv, good):
    ok = cv.i.isin(good) & cv.j.isin(good)
    s = cv[ok].groupby("track")["var"].median()
    return s  # tracks with no eligible pair are absent (no decision)
