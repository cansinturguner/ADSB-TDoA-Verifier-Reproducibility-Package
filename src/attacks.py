"""Attack and stress generators on benign Batches.

Every generator returns a new Batch and leaves the input unchanged. Benign
timing noise is kept: the receiver residuals of the source report are reused,
so each receiver keeps its own measured noise.

A0  offset: the transmitter is the real aircraft; the claimed position is moved
    by a fixed horizontal distance (a manipulated or GNSS-spoofed report).
A1  ground spoofer: the transmitter is on the ground at a random point within
    a radius of the claim; only receivers within radio line of sight remain.
A2  airborne spoofer: as A1 with the transmitter at 1-3 km altitude.
A3  detector-aware: see adaptive.py.
A4  benign stress: receiver drift, integer-second jumps or position errors in a
    share of receivers. These reports stay benign.
"""
import numpy as np

from features import local_frame, set_claim
from sets import C_M_PER_NS

EARTH_R = 6_371_000.0


def _horizontal_move(claim, dist_m, rng):
    e, n, _ = local_frame(claim)
    a = rng.uniform(0, 2 * np.pi, len(claim))
    return claim + dist_m * (np.cos(a)[:, None] * e + np.sin(a)[:, None] * n)


def offset_attack(b, dist_m, seed):
    rng = np.random.default_rng(seed)
    return set_claim(b.copy(), _horizontal_move(b.claim, np.broadcast_to(dist_m, (len(b),))[:, None], rng))


def ecef_height(xyz):
    """Geodetic height (Bowring's method, WGS84)."""
    a, e2 = 6378137.0, 6.69437999014e-3
    b_ = a * np.sqrt(1 - e2)
    ep2 = (a * a - b_ * b_) / (b_ * b_)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    p = np.hypot(x, y)
    th = np.arctan2(z * a, p * b_)
    lat = np.arctan2(z + ep2 * b_ * np.sin(th) ** 3, p - e2 * a * np.cos(th) ** 3)
    n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return p / np.cos(lat) - n


def radio_horizon_m(h1, h2, k=4.0 / 3.0):
    re = k * EARTH_R
    return np.sqrt(2 * re * np.maximum(h1, 0)) + np.sqrt(2 * re * np.maximum(h2, 0))


def spoofer_attack(b, seed, max_radius_m=300_000.0, alt_range=(10.0, 10.0), rx_height_floor=10.0):
    """Ghost report at the real claim, sent from a transmitter elsewhere.

    The claimed position stays the source report's position (a copied real
    track). The transmitter sits at a random point within max_radius_m of the
    claim's ground point. Times are rebuilt as
    tau_i = T + (|p_att - s_i| - |claim - s_i|)/c + e_i, with e_i the source
    receiver residual around the source median.
    """
    rng = np.random.default_rng(seed)
    out = b.copy()
    M = len(b)
    east, north, up = local_frame(b.claim)
    ground = b.claim - (b.alt_m[:, None]) * up
    r = max_radius_m * np.sqrt(rng.random(M))
    a = rng.uniform(0, 2 * np.pi, M)
    h_att = rng.uniform(alt_range[0], alt_range[1], M)
    p_att = ground + r[:, None] * (np.cos(a)[:, None] * east + np.sin(a)[:, None] * north) + h_att[:, None] * up
    med = np.nanmedian(np.where(b.mask, b.tau, np.nan), axis=1)
    e = np.where(b.mask, b.tau - med[:, None], 0.0)
    d_att = np.linalg.norm(b.rx_xyz - p_att[:, None, :], axis=-1)
    d_claim = np.linalg.norm(b.rx_xyz - b.claim[:, None, :], axis=-1)
    out.tau = np.where(b.mask, med[:, None] + (d_att - d_claim) / C_M_PER_NS + e, 0.0)
    h_rx = np.maximum(ecef_height(b.rx_xyz), rx_height_floor)
    los = d_att <= radio_horizon_m(h_att[:, None], h_rx)
    out.mask = b.mask & los
    out.meta = dict(b.meta, attack="spoofer", max_radius_m=max_radius_m, alt_range=alt_range)
    out.meta["p_att"] = p_att
    return out


def stress_receivers(b, share, kind, seed, drift_ns=500.0, pos_err_m=500.0):
    """Corrupt a share of receivers (by sensor id) in every report."""
    rng = np.random.default_rng(seed)
    out = b.copy()
    ids = np.unique(b.sensor[b.mask])
    bad = set(rng.choice(ids, max(1, int(round(share * len(ids)))), replace=False).tolist())
    hit = np.isin(b.sensor, list(bad)) & b.mask
    if kind == "drift":
        sign = rng.choice([-1.0, 1.0], len(ids))
        sgn = dict(zip(ids.tolist(), sign))
        s = np.vectorize(lambda x: sgn.get(int(x), 1.0))(b.sensor)
        out.tau = np.where(hit, b.tau + s * drift_ns, b.tau)
    elif kind == "integer_second":
        out.tau = np.where(hit, b.tau + rng.choice([-1e9, 1e9], size=b.tau.shape), b.tau)
    elif kind == "position":
        # the receiver's stored position is wrong by pos_err_m; the true path is unchanged
        _, _, up = local_frame(b.rx_xyz.reshape(-1, 3))
        e, n, _ = local_frame(b.rx_xyz.reshape(-1, 3))
        a = rng.uniform(0, 2 * np.pi, len(e))
        shift = (pos_err_m * (np.cos(a)[:, None] * e + np.sin(a)[:, None] * n)).reshape(b.rx_xyz.shape)
        new_xyz = np.where(hit[..., None], b.rx_xyz + shift, b.rx_xyz)
        d_old = np.linalg.norm(b.rx_xyz - b.claim[:, None, :], axis=-1)
        d_new = np.linalg.norm(new_xyz - b.claim[:, None, :], axis=-1)
        out.tau = np.where(hit, b.tau + (d_old - d_new) / C_M_PER_NS, b.tau)
        out.rx_xyz = new_xyz
    else:
        raise ValueError(kind)
    out.meta = dict(b.meta, stress=kind, share=share, bad_sensors=sorted(bad))
    return out
