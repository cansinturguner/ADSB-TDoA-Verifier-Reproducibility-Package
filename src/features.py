"""Padded per-report arrays shared by all verifiers.

Each report becomes up to K receivers. Receivers beyond K are dropped at
random with a fixed seed; the count of dropped receivers is kept.
tau holds calibrated emission-time estimates (ns) for the claimed position.
"""
from dataclasses import dataclass, field

import numpy as np

from calib import apply_clock_model
from sets import C_M_PER_NS, up_vector

SIGMA_FLOOR_NS = 15.0


@dataclass
class Batch:
    row_id: np.ndarray      # (M,) LocaRDS report id
    claim: np.ndarray       # (M,3)
    alt_m: np.ndarray       # (M,)
    aircraft: np.ndarray    # (M,)
    t_server: np.ndarray    # (M,)
    rx_xyz: np.ndarray      # (M,K,3)
    sensor: np.ndarray      # (M,K) int, -1 = empty
    tau: np.ndarray         # (M,K) ns, calibrated, at the claim
    sigma: np.ndarray       # (M,K) ns, per-receiver residual scale
    rssi: np.ndarray        # (M,K)
    mask: np.ndarray        # (M,K) bool
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return self.mask.sum(1)

    def __len__(self):
        return len(self.claim)

    def subset(self, idx):
        f = {k: getattr(self, k)[idx] for k in
             ("row_id", "claim", "alt_m", "aircraft", "t_server", "rx_xyz", "sensor", "tau", "sigma", "rssi", "mask")}
        return Batch(**f, meta=dict(self.meta))

    def copy(self):
        return self.subset(np.arange(len(self)))


def to_batch(rs, clock=None, K=16, seed=0, flat=None):
    """Padded batch. Either a single clock model or precomputed flat arrays
    (tau, calibrated mask, noise scale) per reception, e.g. from rolling_clock."""
    if flat is None:
        tau_flat, ok = apply_clock_model(rs, clock)
        rec = clock["receivers"]
        sig_flat = np.array([max(rec[str(i)]["residual_scale_ns"] or SIGMA_FLOOR_NS, SIGMA_FLOOR_NS)
                             if str(i) in rec else np.nan for i in rs.sensor])
    else:
        tau_flat, ok, sig_flat = flat
        sig_flat = np.maximum(np.nan_to_num(sig_flat, nan=SIGMA_FLOOR_NS), SIGMA_FLOOR_NS)
    pos_flat = rs.sensor_positions()
    M = len(rs)
    seg = np.repeat(np.arange(M), rs.n_rx)
    # keep calibrated receivers only
    seg, tau_flat, pos_flat, sig_flat = seg[ok], tau_flat[ok], pos_flat[ok], sig_flat[ok]
    sensor_flat, rssi_flat = rs.sensor[ok], rs.rssi[ok]
    rng = np.random.default_rng(seed)
    key = rng.random(len(seg))
    order = np.lexsort((key, seg))
    seg, tau_flat, pos_flat, sig_flat = seg[order], tau_flat[order], pos_flat[order], sig_flat[order]
    sensor_flat, rssi_flat = sensor_flat[order], rssi_flat[order]
    counts = np.bincount(seg, minlength=M)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    slot = np.arange(len(seg)) - start[seg]
    keep = slot < K
    seg, slot = seg[keep], slot[keep]
    b = Batch(
        row_id=rs.row_id.copy(), claim=rs.claim.copy(), alt_m=rs.alt_m.copy(), aircraft=rs.aircraft.copy(), t_server=rs.t_server.copy(),
        rx_xyz=np.zeros((M, K, 3)), sensor=np.full((M, K), -1, dtype=np.int32),
        tau=np.zeros((M, K)), sigma=np.ones((M, K)), rssi=np.zeros((M, K), dtype=np.float32),
        mask=np.zeros((M, K), dtype=bool), meta={"subset": rs.subset, "K": K, "dropped_receivers": int((~keep).sum())})
    b.rx_xyz[seg, slot] = pos_flat[keep]
    b.sensor[seg, slot] = sensor_flat[keep]
    b.tau[seg, slot] = tau_flat[keep]
    b.sigma[seg, slot] = sig_flat[keep]
    b.rssi[seg, slot] = np.nan_to_num(rssi_flat[keep])
    b.mask[seg, slot] = True
    return b


def set_claim(b, new_claim):
    """Move the claimed position; tau is re-expressed for the new claim."""
    d_old = np.linalg.norm(b.rx_xyz - b.claim[:, None, :], axis=-1)
    d_new = np.linalg.norm(b.rx_xyz - new_claim[:, None, :], axis=-1)
    b.tau = np.where(b.mask, b.tau + (d_old - d_new) / C_M_PER_NS, 0.0)
    b.claim = new_claim
    return b


def local_frame(xyz):
    up = up_vector(xyz)
    east = np.cross(np.array([0.0, 0.0, 1.0]), up)
    east /= np.linalg.norm(east, axis=-1, keepdims=True)
    north = np.cross(up, east)
    return east, north, up


def geometry(b):
    """Range (km), elevation (deg) per receiver; horizontal DOP per report."""
    v = b.rx_xyz - b.claim[:, None, :]
    rng_m = np.linalg.norm(v, axis=-1)
    east, north, up = local_frame(b.claim)
    u = v / np.maximum(rng_m[..., None], 1.0)
    # elevation of the aircraft seen from the receiver
    rx_up = up_vector(b.rx_xyz.reshape(-1, 3)).reshape(b.rx_xyz.shape)
    elev = np.degrees(np.arcsin(np.clip((-u * rx_up).sum(-1), -1, 1)))
    ue, un = (u * east[:, None, :]).sum(-1), (u * north[:, None, :]).sum(-1)
    H = np.stack([ue, un, np.ones_like(ue)], axis=-1) * b.mask[..., None]
    G = np.einsum("mki,mkj->mij", H, H)
    hdop = np.full(len(b), 99.0)
    ok = b.n >= 3
    det = np.linalg.det(G[ok])
    good = np.abs(det) > 1e-9
    inv = np.zeros_like(G[ok])
    inv[good] = np.linalg.inv(G[ok][good])
    h = np.sqrt(np.clip(inv[:, 0, 0] + inv[:, 1, 1], 0, None))
    h[~good] = 99.0
    hdop[ok] = np.minimum(h, 99.0)
    return rng_m / 1000.0, np.where(b.mask, elev, 0.0), hdop
