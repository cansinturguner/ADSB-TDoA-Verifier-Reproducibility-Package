"""Split-conformal thresholds, global or per receiver-count stratum (Mondrian)."""
import numpy as np

STRATA = [(2, 2), (3, 3), (4, 4), (5, 6), (7, 99)]
STRATUM_NAMES = ["2", "3", "4", "5-6", "7+"]


def stratum_of(n):
    out = np.full(len(n), -1)
    for k, (lo, hi) in enumerate(STRATA):
        out[(n >= lo) & (n <= hi)] = k
    return out


def conformal_threshold(benign_scores, alpha):
    """Smallest threshold with P(benign score > thr) <= alpha (finite-sample)."""
    s = np.sort(benign_scores[np.isfinite(benign_scores)])
    n = len(s)
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else s[k - 1]


def fit_thresholds(scores, n_rx, alpha, mondrian=True):
    if not mondrian:
        return {"global": conformal_threshold(scores, alpha)}
    st = stratum_of(n_rx)
    return {STRATUM_NAMES[k]: conformal_threshold(scores[st == k], alpha) for k in range(len(STRATA))}


def decide(scores, n_rx, thr):
    if "global" in thr:
        return scores > thr["global"]
    st = stratum_of(n_rx)
    t = np.array([thr[STRATUM_NAMES[k]] if k >= 0 else np.inf for k in st])
    # NaN means the verifier gives no decision (e.g. too few receivers); +inf alerts
    return np.where(np.isnan(scores), False, scores > t)
