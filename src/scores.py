"""Analytic verification scores. Higher score = less consistent with the claim.

B_RF  reference-free MAD of emission estimates (the earlier SAM score family)
B1    direct TDoA against one fixed reference receiver per report
B2    chi-square GLRT with per-receiver noise scale
B2b   position GLRT: chi-square at the claim minus chi-square at the fitted point
B3    altitude-fixed multilateration; distance of the fitted position from the claim
B4    Huber M-estimate of the emission time; robust chi-square
"""
import numpy as np
from scipy.stats import chi2

from features import local_frame
from sets import C_M_PER_NS


def _masked_median(x, mask):
    y = np.where(mask, x, np.nan)
    return np.nanmedian(y, axis=1)


def score_mad(b):
    med = _masked_median(b.tau, b.mask)
    return _masked_median(np.abs(b.tau - med[:, None]), b.mask)


def reference_choice(b, degree):
    """Index of the reference receiver per report: highest training degree."""
    deg = np.where(b.mask, np.vectorize(lambda s: degree.get(int(s), 0))(b.sensor), -1)
    return deg.argmax(1)


def score_ref(b, degree):
    ref = reference_choice(b, degree)
    tref = b.tau[np.arange(len(b)), ref]
    d = np.abs(b.tau - tref[:, None])
    m = b.mask.copy()
    m[np.arange(len(b)), ref] = False
    return _masked_median(d, m)


def _chi2_logsf(x, df):
    """-log10 of the chi-square tail. Far in the tail scipy returns -inf;
    there the leading term x/2 of -ln(sf) is used, so the score stays finite
    and keeps its order."""
    out = np.zeros_like(x, dtype=float)
    ok = df > 0
    v = -chi2.logsf(x[ok], df[ok]) / np.log(10.0)
    far = ~np.isfinite(v)
    v[far] = (x[ok][far] / 2.0) / np.log(10.0)
    out[ok] = v
    return out


def score_chi2(b):
    w = np.where(b.mask, 1.0 / b.sigma ** 2, 0.0)
    T = (w * b.tau).sum(1) / w.sum(1)
    x = (w * (b.tau - T[:, None]) ** 2).sum(1)
    return _chi2_logsf(x, b.n - 1.0)


def score_huber(b, k=1.5, iters=10):
    z_w = np.where(b.mask, 1.0 / b.sigma, 0.0)
    T = _masked_median(b.tau, b.mask)
    for _ in range(iters):
        r = (b.tau - T[:, None]) * z_w
        w = np.where(b.mask, np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12)), 0.0) * z_w ** 2
        T = (w * b.tau).sum(1) / np.maximum(w.sum(1), 1e-30)
    r = np.abs((b.tau - T[:, None]) * z_w)
    rho = np.where(r <= k, 0.5 * r ** 2, k * r - 0.5 * k ** 2)
    x = 2.0 * np.where(b.mask, rho, 0.0).sum(1)
    return _chi2_logsf(x, b.n - 1.0)


def mlat_fit(b, iters=8, min_rx=4):
    """Gauss-Newton on (east, north, T) with the claimed altitude held fixed.

    Returns the horizontal distance (m) between the fitted point and the claim
    and the weighted residual RMS (ns). Reports with fewer than min_rx
    receivers get NaN.
    """
    M, K = b.mask.shape
    east, north, _ = local_frame(b.claim)
    ok = b.n >= min_rx
    u = np.zeros((M, 2))
    w = np.where(b.mask, 1.0 / b.sigma ** 2, 0.0)
    d0 = np.linalg.norm(b.rx_xyz - b.claim[:, None, :], axis=-1)
    # emission estimate as a function of the candidate point x:
    # tau_i(x) = tau_i(claim) + (d_i(claim) - d_i(x)) / c ; fit tau_i(x) = T
    T = (w * b.tau).sum(1) / np.maximum(w.sum(1), 1e-30)
    for _ in range(iters):
        x = b.claim + u[:, :1] * east + u[:, 1:] * north
        v = x[:, None, :] - b.rx_xyz
        d = np.linalg.norm(v, axis=-1)
        r = b.tau + (d0 - d) / C_M_PER_NS - T[:, None]
        g = v / np.maximum(d[..., None], 1.0)
        J = np.stack([-(g * east[:, None, :]).sum(-1) / C_M_PER_NS,
                      -(g * north[:, None, :]).sum(-1) / C_M_PER_NS,
                      -np.ones((M, K))], axis=-1)
        J = J * b.mask[..., None]
        A = np.einsum("mki,mk,mkj->mij", J, w, J) + 1e-9 * np.eye(3)
        y = np.einsum("mki,mk,mk->mi", J, w, r)
        step = -np.linalg.solve(A[ok], y[ok][..., None])[..., 0]
        step[:, :2] = np.clip(step[:, :2], -50_000, 50_000)
        u[ok] += step[:, :2]
        T[ok] += step[:, 2]
    x = b.claim + u[:, :1] * east + u[:, 1:] * north
    d = np.linalg.norm(x[:, None, :] - b.rx_xyz, axis=-1)
    r = b.tau + (d0 - d) / C_M_PER_NS - T[:, None]
    rms = np.sqrt(np.where(b.mask, r ** 2, 0.0).sum(1) / np.maximum(b.n, 1))
    chi2_fit = (w * r ** 2).sum(1)
    dist = np.hypot(u[:, 0], u[:, 1])
    dist[~ok] = np.nan
    rms[~ok] = np.nan
    chi2_fit[~ok] = np.nan
    return dist, rms, chi2_fit


def score_mlat(b):
    dist, _, _ = mlat_fit(b)
    return dist


def score_pos_glrt(b):
    """Likelihood ratio of 'claim is the source' vs 'source is elsewhere'.

    chi2 at the claim minus chi2 at the best-fitting point (altitude fixed).
    With three receivers the fit is exact; with two, no fit is possible and
    the plain chi-square is returned.
    """
    w = np.where(b.mask, 1.0 / b.sigma ** 2, 0.0)
    T = (w * b.tau).sum(1) / np.maximum(w.sum(1), 1e-30)
    c_claim = (w * (b.tau - T[:, None]) ** 2).sum(1)
    _, _, c_fit = mlat_fit(b, min_rx=3)
    lr = np.where(np.isfinite(c_fit), np.maximum(c_claim - c_fit, 0.0), c_claim)
    # compare across receiver counts through the chi-square tail (2 dof when a fit exists)
    df = np.where(np.isfinite(c_fit), 2.0, np.maximum(b.n - 1.0, 1.0))
    return _chi2_logsf(lr, df)


def all_scores(b, degree):
    return {
        "B_RF_mad": score_mad(b),
        "B1_ref": score_ref(b, degree),
        "B2_chi2": score_chi2(b),
        "B2b_pos_glrt": score_pos_glrt(b),
        "B3_mlat": score_mlat(b),
        "B4_huber": score_huber(b),
    }
