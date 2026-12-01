"""A3: detector-aware attacker.

The transmitter is the real aircraft (timing is real). The attacker picks the
claimed horizontal position x at the claimed altitude, at least d_min from
the true position, to make one verifier's score as small as possible. It has
query access to the score (black box). Search: CMA-ES in the local
east/north plane, one instance per report, run in lockstep so that each
generation is scored in one batch.

Points closer than d_min are pushed radially out to d_min, so every
candidate meets the distance constraint.
"""
import cma
import numpy as np

from features import local_frame, set_claim


def _claims(b, uv, d_min):
    east, north, _ = local_frame(b.claim)
    r = np.linalg.norm(uv, axis=-1, keepdims=True)
    uv = np.where(r < d_min, uv / np.maximum(r, 1e-9) * d_min, uv)
    return b.claim[:, None, :] + uv[..., :1] * east[:, None, :] + uv[..., 1:] * north[:, None, :]


def adaptive_attack(b, score_fn, d_min, popsize=12, iters=30, restarts=3, seed=0, max_radius=None):
    """Return the best (lowest-score) claims per report and their scores.

    score_fn maps a Batch to a score array (higher = more suspicious).
    """
    rng = np.random.default_rng(seed)
    M = len(b)
    max_radius = max_radius or 20 * d_min
    # pre-scan: 16 directions at d_min and 2*d_min; the best point seeds the first restart
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    grid = np.concatenate([np.stack([np.cos(ang), np.sin(ang)], -1) * r for r in (d_min, 2 * d_min)])
    G = len(grid)
    pops = np.broadcast_to(grid, (M, G, 2)).copy()
    rep_b = set_claim(b.subset(np.repeat(np.arange(M), G)), _claims(b, pops, d_min).reshape(-1, 3))
    s = np.nan_to_num(score_fn(rep_b), nan=-1e300, posinf=1e300).reshape(M, G)
    k = s.argmin(1)
    best_s = s[np.arange(M), k].copy()
    best_uv = pops[np.arange(M), k].copy()
    for rep in range(restarts):
        if rep == 0:
            x0 = best_uv.copy()
        else:
            a_ = rng.uniform(0, 2 * np.pi, M)
            x0 = np.stack([np.cos(a_), np.sin(a_)], -1) * d_min * 1.5
        es = [cma.CMAEvolutionStrategy(x0[i], d_min * 0.75,
                                       {"popsize": popsize, "seed": int(rng.integers(1, 2**31)), "verbose": -9,
                                        "bounds": [-max_radius, max_radius]})
              for i in range(M)]
        for _ in range(iters):
            pops = np.array([e.ask() for e in es])                 # (M, P, 2)
            claims = _claims(b, pops, d_min)                         # (M, P, 3)
            P = pops.shape[1]
            rep_b = b.subset(np.repeat(np.arange(M), P))
            rep_b = set_claim(rep_b, claims.reshape(-1, 3))
            s = np.nan_to_num(score_fn(rep_b), nan=-1e300, posinf=1e300).reshape(M, P)
            for i, e in enumerate(es):
                e.tell(list(pops[i]), list(s[i]))
            k = s.argmin(1)
            cand = s[np.arange(M), k]
            better = cand < best_s
            best_s[better] = cand[better]
            best_uv[better] = pops[np.arange(M), k][better]
    final = set_claim(b.copy(), _claims(b, best_uv[:, None, :], d_min)[:, 0])
    return final, best_s
