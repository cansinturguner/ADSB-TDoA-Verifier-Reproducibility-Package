#!/usr/bin/env python3
"""Post-test exploratory check: the DeepSets + position GLRT combination at an equal false-alarm rate.

Same as run_combination.py (same splits, rank maps, attacks and seeds), except that
the per-stratum thresholds of all three verifiers are set on the evaluation part E
itself, so every verifier raises a realised false-alarm rate of 1% on E. This removes
the difference in realised false-alarm rates seen with thresholds from part C.

Original description of the combination analysis:

Development data only (the frozen DeepSets model, seed 0, was trained on
subsets 3-5; everything here is scored on subset 6). Test subsets 7 and 8
are not read. The frozen files in src/ and configs/ are not changed.

Subset 6 trusted reports are split by aircraft into three disjoint parts:
  R (25%)  per-stratum rank maps for each score
  C (25%)  per-stratum conformal thresholds at FAR 1%
  E (50%)  evaluation (false alarms, attacks)

Combined score: each score is mapped to its benign rank within the receiver
stratum (fitted on R); the combined score is the larger of the two ranks.
An alarm is raised when this exceeds one conformal threshold fitted on C,
so the combination raises an alarm when either verifier is extreme enough,
and its false-alarm rate is calibrated as a whole. Above the largest
reference score, ranks continue to grow as 1 + tanh((s - max) / spread),
where spread is the gap between the maximum and the 90th percentile of the
reference. (First run, 29 Nov 2026: ranks stopped at 1, so in the small 7+
stratum many reports tied at the top and the threshold reached 1.0, which no
report can exceed. Fixed before results on part E were used.)

Every verifier (DeepSets, position GLRT, combination) is thresholded on the
same part C and evaluated on the same part E. The detector-aware attacker
(A3) attacks each verifier separately; against the combination it minimises
the combined score, so it knows both verifiers.
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import model as model_mod  # noqa: E402
from adaptive import adaptive_attack  # noqa: E402
from attacks import offset_attack, spoofer_attack, stress_receivers  # noqa: E402
from conformal import STRATUM_NAMES, decide, fit_thresholds, stratum_of  # noqa: E402
from model import build, featurize  # noqa: E402
from pipeline import rolling_batch, write_json  # noqa: E402
from scores import score_pos_glrt  # noqa: E402
from train import _compact, predict  # noqa: E402

OUT = ROOT / "reports" / "combination"
ALPHA = 0.01
REPS = 2000
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def split_lab(aircraft):
    """0 = R, 1 = C, 2/3 = E (hash of the aircraft id; disjoint by aircraft)."""
    lab = {int(a): int.from_bytes(hashlib.sha256(f"combo|6|{int(a)}".encode()).digest()[:8], "big") % 4
           for a in np.unique(aircraft)}
    return np.array([lab[int(a)] for a in aircraft])


def cluster_ci(hit, clusters, reps=REPS, seed=0):
    u, inv = np.unique(clusters, return_inverse=True)
    h = np.bincount(inv, weights=hit.astype(float), minlength=len(u))
    n = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(reps)])
    est = (w @ h) / np.maximum(w @ n, 1)
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def stratum_ranks(scores, n_rx):
    """Per-stratum rank maps fitted on benign scores (part R)."""
    st = stratum_of(n_rx)
    refs = {k: np.sort(scores[(st == k) & np.isfinite(scores)]) for k in range(len(STRATUM_NAMES))}

    def f(s, n):
        sk = stratum_of(n)
        out = np.full(len(s), np.nan)
        for k, ref in refs.items():
            m = (sk == k) & ~np.isnan(s)
            if m.any() and len(ref):
                x = np.nan_to_num(s[m], posinf=np.finfo(float).max)
                u = np.searchsorted(ref, x, side="right") / len(ref)
                # above the largest reference score, keep ranks strictly increasing
                top = ref[-1]
                scale = max(top - ref[int(0.9 * (len(ref) - 1))], 1e-12)
                above = x > top
                u[above] = 1.0 + np.tanh((x[above] - top) / scale)
                out[m] = u
        return out
    return f


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    b6 = rolling_batch(6, save_models=False)
    lab = split_lab(b6.aircraft)
    R, C, E = (b6.subset(np.where(m)[0]) for m in (lab == 0, lab == 1, lab >= 2))
    log("subset6", len(b6), "R", len(R), "C", len(C), "E", len(E))

    model_mod.HYBRID = True
    x0, g0, _ = featurize(b6.subset(np.arange(2)))
    ds = build("deepsets", x0.shape[-1], g0.shape[-1]).to(DEV)
    ds.load_state_dict(torch.load(ROOT / "models" / "v2" / "deepsets_seed0.pt", map_location=DEV))

    def s_ds(b):
        return predict(ds, b, DEV)

    def s_glrt(b):
        return score_pos_glrt(b)

    rk_ds = stratum_ranks(s_ds(R), R.n)
    rk_gl = stratum_ranks(s_glrt(R), R.n)

    def scores(b, only=None):
        out = {}
        need_ds = only is None or {"deepsets", "combined"} & only
        need_gl = only is None or {"glrt", "combined"} & only
        a = s_ds(b) if need_ds else None
        g = s_glrt(b) if need_gl else None
        if only is None or "deepsets" in only:
            out["deepsets"] = a
        if only is None or "glrt" in only:
            out["glrt"] = g
        if only is None or "combined" in only:
            out["combined"] = np.fmax(rk_ds(a, b.n), rk_gl(g, b.n))
        return out

    SE = scores(E)
    thr = {k: fit_thresholds(v, E.n, ALPHA) for k, v in SE.items()}  # matched: realised FAR on E = 1%
    res = {"alpha": ALPHA, "strata": STRATUM_NAMES,
           "split_reports": {"R": int(len(R)), "C": int(len(C)), "E": int(len(E))},
           "split_aircraft": {"R": int(len(np.unique(R.aircraft))), "C": int(len(np.unique(C.aircraft))),
                              "E": int(len(np.unique(E.aircraft)))},
           "thresholds": {k: {s: float(t) for s, t in v.items()} for k, v in thr.items()}}

    def summarise(S, b):
        st = stratum_of(b.n)
        o = {}
        for k, v in S.items():
            h = decide(v, b.n, thr[k])
            o[k] = {"overall": float(h.mean()), "ci95": list(cluster_ci(h, b.aircraft)),
                    "strata": [float(h[st == s].mean()) if (st == s).any() else None
                               for s in range(len(STRATUM_NAMES))],
                    "strata_ci95": [list(cluster_ci(h[st == s], b.aircraft[st == s])) if (st == s).any() else None
                                    for s in range(len(STRATUM_NAMES))]}
        return o

    res["n_per_stratum_E"] = [int((stratum_of(E.n) == s).sum()) for s in range(len(STRATUM_NAMES))]
    res["far"] = summarise(scores(E), E)
    log("FAR", {k: round(v["overall"], 4) for k, v in res["far"].items()})
    write_json(res, OUT / "combination_matched_dev.json")

    res["a0"] = {}
    for d in (100, 300, 1000, 3000):
        att = offset_attack(E, float(d), seed=800 + d)
        res["a0"][str(d)] = summarise(scores(att), att)
        log("A0", d, {k: [round(x, 3) if x is not None else None for x in v["strata"]]
                      for k, v in res["a0"][str(d)].items()})
    write_json(res, OUT / "combination_matched_dev.json")

    res["spoofer"] = {}
    for nm, alt, sd in (("A1", (10.0, 10.0), 810), ("A2", (1000.0, 3000.0), 820)):
        sp = _compact(spoofer_attack(E, sd, alt_range=alt))
        sp = sp.subset(np.where(sp.n >= 2)[0])
        res["spoofer"][nm] = summarise(scores(sp), sp)
    log("spoofers done")

    res["stress"] = {}
    for kind in ("drift", "integer_second", "position"):
        sb = stress_receivers(E, 0.05, kind, seed=830)
        res["stress"][kind] = summarise(scores(sb), sb)
        log("stress", kind, {k: round(v["overall"], 4) for k, v in res["stress"][kind].items()})
    write_json(res, OUT / "combination_matched_dev.json")

    rng = np.random.default_rng(840)
    st = stratum_of(E.n)
    pick = np.concatenate([rng.choice(np.where(st == s)[0], min(300, int((st == s).sum())), replace=False)
                           for s in range(len(STRATUM_NAMES)) if (st == s).any()])
    bs = E.subset(pick)
    sts = stratum_of(bs.n)
    res["a3"] = {}
    for d_min in (1000.0, 3000.0):
        for k in ("glrt", "deepsets", "combined"):
            fn = (lambda bb, k=k: scores(bb, only={k})[k])
            adv, _ = adaptive_attack(bs, fn, d_min, iters=25, seed=int(d_min) + len(k))
            h = decide(fn(adv), adv.n, thr[k])
            res["a3"][f"{k}_{int(d_min)}"] = [{"tpr": float(h[sts == s].mean()),
                                              "ci95": list(cluster_ci(h[sts == s], bs.aircraft[sts == s])),
                                              "n": int((sts == s).sum())} if (sts == s).any() else None
                                             for s in range(len(STRATUM_NAMES))]
            log("A3", k, int(d_min), [round(x["tpr"], 3) if x else None for x in res["a3"][f"{k}_{int(d_min)}"]])
            write_json(res, OUT / "combination_matched_dev.json")
    res["runtime_s"] = round(time.time() - t0, 1)
    write_json(res, OUT / "combination_matched_dev.json")
    log("COMBINATION DONE")


if __name__ == "__main__":
    main()
