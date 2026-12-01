#!/usr/bin/env python3
"""Development run: rolling causal clock, training, thresholds and the G1 gate.

Reads subsets 3-6 only. Outputs go to reports/dev/ and models/.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attacks import offset_attack  # noqa: E402
from conformal import STRATUM_NAMES, decide, fit_thresholds, stratum_of  # noqa: E402
from pipeline import (early_stop_split, manifest_entry, rolling_batch, split_by_group,  # noqa: E402
                      summary_features, training_degree, write_json)
from scores import all_scores  # noqa: E402
from train import concat, fit, make_mixture, predict  # noqa: E402

OFFSETS = [100, 300, 1000, 3000, 10000]
ALPHAS = [0.01, 0.001]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cluster_bootstrap_delta(hit_a, hit_b, clusters, reps=2000, seed=0):
    """CI of mean(hit_a) - mean(hit_b), resampling aircraft clusters."""
    u, inv = np.unique(clusters, return_inverse=True)
    na = np.bincount(inv, weights=hit_a.astype(float), minlength=len(u))
    nb = np.bincount(inv, weights=hit_b.astype(float), minlength=len(u))
    nn = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    d = np.empty(reps)
    for r in range(reps):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
        d[r] = (w @ na - w @ nb) / max(w @ nn, 1)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max-train", type=int, default=0, help="0 = all")
    ap.add_argument("--models", default="set_transformer,deepsets")
    ap.add_argument("--no-hybrid", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval-only", action="store_true", help="load saved learned models instead of training")
    ap.add_argument("--layout", default="v2", choices=["v1", "v2"],
                    help="v1: early stop 6A, conformal 6B. v2: early stop = 10%% of training aircraft, conformal = all of subset 6")
    a = ap.parse_args()
    import model as model_mod
    model_mod.HYBRID = not a.no_hybrid
    out = ROOT / "reports" / ("dev" + (("_" + a.tag) if a.tag else ""))
    mdir = ROOT / "models" / (a.tag or "base")
    mdir.mkdir(parents=True, exist_ok=True)

    if a.layout == "v1":
        tr = concat([rolling_batch(n) for n in (3, 4, 5)])
        va, ca = split_by_group(rolling_batch(6), 6)
    else:
        parts = [early_stop_split(rolling_batch(n), n) for n in (3, 4, 5)]
        tr, va = concat([p[0] for p in parts]), concat([p[1] for p in parts])
        ca = rolling_batch(6)
    if a.max_train and len(tr) > a.max_train:
        tr = tr.subset(np.random.default_rng(0).choice(len(tr), a.max_train, replace=False))
    log("layout", a.layout, "train", len(tr), "early-stop", len(va), "conformal", len(ca))
    write_json({"layout": a.layout, "hybrid": model_mod.HYBRID,
                "partitions": [manifest_entry("train", tr, tr.row_id),
                               manifest_entry("early_stop", va, va.row_id),
                               manifest_entry("conformal", ca, ca.row_id)]},
               out / "dev_manifest.json")
    deg = training_degree([tr])
    write_json({str(k): v for k, v in deg.items()}, out / "training_degree.json")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    learned = {}
    for name in a.models.split(","):
        for seed in range(a.seeds):
            if a.eval_only:
                from model import build, featurize
                x0, g0, _ = featurize(va.subset(np.arange(2)))
                model = build(name, x0.shape[-1], g0.shape[-1]).to(device)
                model.load_state_dict(torch.load(mdir / f"{name}_seed{seed}.pt", map_location=device))
                log("loaded", name, "seed", seed)
            else:
                log("train", name, "seed", seed)
                model, hist = fit(tr, va, name=name, epochs=a.epochs, seed=seed, device=device, log=log)
                torch.save(model.state_dict(), mdir / f"{name}_seed{seed}.pt")
                write_json(hist, out / f"history_{name}_seed{seed}.json")
            learned[f"{name}_seed{seed}"] = model

    # B6: gradient-boosted trees on report-level summaries
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(99)
    sub = tr.subset(rng.choice(len(tr), min(len(tr), 400_000), replace=False))
    mix, y = make_mixture(sub, rng)
    X = summary_features(mix, all_scores(mix, deg))
    gbt = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)
    gbt.fit(X, y)
    log("B6 trained")

    def score_all(b):
        S = all_scores(b, deg)
        S["B6_gbt"] = gbt.predict_proba(summary_features(b, S))[:, 1]
        for k, m in learned.items():
            S[k] = predict(m, b, device)
        return S

    S_ben = score_all(ca)
    thresholds = {f"{alpha}": {k: fit_thresholds(v, ca.n, alpha) for k, v in S_ben.items()} for alpha in ALPHAS}
    thresholds_global = {f"{alpha}": {k: fit_thresholds(v, ca.n, alpha, mondrian=False) for k, v in S_ben.items()}
                         for alpha in ALPHAS}
    write_json({"mondrian": thresholds, "global": thresholds_global}, out / "thresholds_dev.json")

    st = stratum_of(ca.n)
    res = {"strata": STRATUM_NAMES, "offsets_m": OFFSETS, "tpr": {}, "gate": {}}
    analytic = [k for k in S_ben if k.startswith("B") and k != "B6_gbt"]
    for d in OFFSETS:
        att = offset_attack(ca, float(d), seed=1000 + d)
        S_att = score_all(att)
        for alpha in ALPHAS:
            hits = {k: decide(v, att.n, thresholds[f"{alpha}"][k]) for k, v in S_att.items()}
            for k, h in hits.items():
                res["tpr"].setdefault(f"{alpha}", {}).setdefault(k, {})[str(d)] = [
                    float(h[st == s].mean()) if (st == s).any() else None for s in range(len(STRATUM_NAMES))]
            if alpha != 0.01 or d > 1000:
                continue
            for lk in learned:
                for s in range(len(STRATUM_NAMES)):
                    m = st == s
                    if m.sum() < 200:
                        continue
                    best = max(analytic, key=lambda k: hits[k][m].mean())
                    lo, hi = cluster_bootstrap_delta(hits[lk][m], hits[best][m], att.aircraft[m])
                    res["gate"].setdefault(lk, []).append({
                        "offset_m": d, "stratum": STRATUM_NAMES[s], "best_analytic": best,
                        "delta": float(hits[lk][m].mean() - hits[best][m].mean()), "ci95": [lo, hi]})
    write_json(res, out / "g1_gate_dev.json")
    for lk, rows in res["gate"].items():
        passed = [r for r in rows if r["stratum"] in ("3", "4", "5-6") and r["ci95"][0] > 0]
        log("G1", lk, "passing cells (3-6 rx, <=1 km):", len(passed), "of",
            len([r for r in rows if r["stratum"] in ("3", "4", "5-6")]))


if __name__ == "__main__":
    main()
