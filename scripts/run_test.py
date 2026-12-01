#!/usr/bin/env python3
"""Freeze and test.

--freeze  Uses development data only (subsets 3-6). Trains B6 deterministically,
          fits every threshold, the track-level rank maps and B5/B5r sensor
          sets, records the test-report manifest (row ids only, no scores),
          and writes SHA-256 hashes of the protocol, code, models and frozen
          files to configs/FROZEN.txt.
--test    Checks every hash in configs/FROZEN.txt, then reads subsets 7 and 8
          once and writes reports/test/*.json. Refuses to run twice unless
          --force is given (the second run must be reported).
"""
import argparse
import hashlib
import json
import pickle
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
from baege import characteristic_variances, pair_table, select_sensors, track_scores  # noqa: E402
from conformal import STRATUM_NAMES, conformal_threshold, decide, fit_thresholds, stratum_of  # noqa: E402
from model import build, featurize  # noqa: E402
from pipeline import (early_stop_split, load_sets, rolling_batch, summary_features,  # noqa: E402
                      training_degree, write_json)
from scores import all_scores  # noqa: E402
from tracklevel import a1t_attack, segment_ids, segment_mean, track_offset_attack  # noqa: E402
from train import _compact, concat, make_mixture, predict  # noqa: E402

FROZEN = ROOT / "configs" / "frozen"
OUT = ROOT / "reports" / "test"
ALPHAS = [0.01, 0.001]
OFFSETS = [100, 300, 1000, 3000, 10000]
SEEDS = range(5)
LEARNED = ["deepsets", "set_transformer"]
B5_CHOICE = {False: dict(m_pair=5, d_pair=0.0, q=0.95), True: dict(m_pair=10, d_pair=50.0, q=0.95)}
REPS = 2000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_learned(ref_batch):
    dev = device()
    out = {}
    x0, g0, _ = featurize(ref_batch.subset(np.arange(2)))
    for name in LEARNED:
        for s in SEEDS:
            m = build(name, x0.shape[-1], g0.shape[-1]).to(dev)
            m.load_state_dict(torch.load(ROOT / "models" / "v2" / f"{name}_seed{s}.pt", map_location=dev))
            out[f"{name}_seed{s}"] = m
    return out


class Scorer:
    def __init__(self, deg, gbt, learned):
        self.deg, self.gbt, self.learned = deg, gbt, learned

    def __call__(self, b, only=None):
        S = all_scores(b, self.deg)
        S["B6_gbt"] = self.gbt.predict_proba(summary_features(b, S))[:, 1]
        for k, m in self.learned.items():
            if only is None or k in only:
                S[k] = predict(m, b, device())
        if only is not None:
            S = {k: v for k, v in S.items() if k in only}
        return S


def b5_scores(b, seg, robust, good):
    c = B5_CHOICE[robust]
    keep = seg >= 0
    pt = pair_table(b.subset(np.where(keep)[0]), seg[keep])
    cv = characteristic_variances(pt, m_pair=c["m_pair"], d_pair_km=c["d_pair"], robust=robust)
    out = np.full(int(seg.max() + 1), np.nan)
    if good is None:
        return out, cv
    s = track_scores(cv, good)
    out[s.index.values.astype(int)] = s.values
    return out, cv


# ---------------------------------------------------------------- freeze
def freeze():
    model_mod.HYBRID = True
    FROZEN.mkdir(parents=True, exist_ok=True)
    parts = [early_stop_split(rolling_batch(n, save_models=False), n) for n in (3, 4, 5)]
    tr = concat([p[0] for p in parts])
    c6 = rolling_batch(6, save_models=False)
    deg = training_degree([tr])
    log("train", len(tr), "conformal", len(c6))

    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(99)
    sub = tr.subset(rng.choice(len(tr), min(len(tr), 400_000), replace=False))
    mix, y = make_mixture(sub, rng)
    gbt = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)
    gbt.fit(summary_features(mix, all_scores(mix, deg)), y)
    with open(FROZEN / "b6_gbt.pkl", "wb") as f:
        pickle.dump(gbt, f)
    log("B6 trained")

    scorer = Scorer(deg, gbt, load_learned(c6))
    S = scorer(c6)
    thr = {"mondrian": {}, "global": {}}
    for a in ALPHAS:
        thr["mondrian"][str(a)] = {k: fit_thresholds(v, c6.n, a) for k, v in S.items()}
        thr["global"][str(a)] = {k: fit_thresholds(v, c6.n, a, mondrian=False) for k, v in S.items()}
    st = stratum_of(c6.n)
    counts = {STRATUM_NAMES[k]: int((st == k).sum()) for k in range(len(STRATUM_NAMES))}
    # track level: rank maps (sorted benign per-report scores) and segment thresholds
    seg6 = segment_ids(c6)
    rank_ref = {k: np.sort(v[np.isfinite(v)]) for k, v in S.items() if k != "B3_mlat"}
    seg_scores = {k: segment_mean(_rank(rank_ref[k], S[k]), seg6) for k in rank_ref}
    goods = {}
    for robust, nm in ((False, "B5_baege"), (True, "B5r_baege_robust")):
        _, cv = b5_scores(c6, seg6, robust, None)
        both = np.concatenate([cv.groupby("i")["var"].median().values, cv.groupby("j")["var"].median().values])
        t_sensor = float(np.quantile(both, B5_CHOICE[robust]["q"]))
        good, _ = select_sensors(cv, t_sensor)
        goods[nm] = {"t_sensor": t_sensor, "good": sorted(int(x) for x in good)}
        seg_scores[nm], _ = b5_scores(c6, seg6, robust, good)
    seg_thr = {k: conformal_threshold(v, 0.01) for k, v in seg_scores.items()}
    np.savez_compressed(FROZEN / "rank_ref.npz", **rank_ref)
    write_json({"thresholds": thr, "conformal_stratum_counts": counts, "segment_thresholds_alpha0.01": seg_thr,
                "segments_subset6": int(seg6.max() + 1), "b5": goods, "b5_choice": {str(k): v for k, v in B5_CHOICE.items()}},
               FROZEN / "frozen_decisions.json")
    write_json({str(k): v for k, v in deg.items()}, FROZEN / "training_degree.json")

    # test manifest: row ids only, read from the receiver-set files (no scores)
    man = {}
    for n in (7, 8):
        rs = load_sets(n)
        ids = np.sort(rs.row_id[(rs.trusted) & (rs.t_server >= 900.0)])
        man[str(n)] = {"trusted_reports_after_burn_in": int(len(ids)),
                       "row_id_sha256": hashlib.sha256(ids.astype(np.int64).tobytes()).hexdigest(),
                       "sets_file_sha256": sha(ROOT / "data" / "sets" / f"subset_{n}_min2.npz")}
    write_json(man, FROZEN / "test_manifest.json")

    files = [ROOT / "configs" / "PROTOCOL.md", Path(__file__)] + sorted((ROOT / "src").glob("*.py")) \
        + sorted((ROOT / "models" / "v2").glob("*.pt")) + sorted(FROZEN.glob("*"))
    rel = lambda p: p.relative_to(ROOT) if p.is_relative_to(ROOT) else p
    lines = [f"{sha(p)}  {rel(p)}" for p in files if p.is_file()]
    (ROOT / "configs" / "FROZEN.txt").write_text(
        "# Frozen before any test run. " + time.strftime("%Y-%m-%d %H:%M:%S %z") + "\n" + "\n".join(lines) + "\n")
    log("frozen", len(lines), "files")


def _rank(ref, s):
    r = np.searchsorted(ref, np.nan_to_num(s, nan=-np.inf), side="right") / max(len(ref), 1)
    return np.where(np.isnan(s), np.nan, r)


# ---------------------------------------------------------------- statistics
def cluster_ci(hit, clusters, reps=REPS, seed=0):
    u, inv = np.unique(clusters, return_inverse=True)
    h = np.bincount(inv, weights=hit.astype(float), minlength=len(u))
    n = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(reps)])
    est = (w @ h) / np.maximum(w @ n, 1)
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def paired_delta(hit_a, hit_b, clusters, reps=REPS, seed=1):
    u, inv = np.unique(clusters, return_inverse=True)
    da = np.bincount(inv, weights=hit_a.astype(float) - hit_b.astype(float), minlength=len(u))
    n = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(reps)])
    est = (w @ da) / np.maximum(w @ n, 1)
    p = 2 * min((est <= 0).mean(), (est >= 0).mean())
    return float(da.sum() / n.sum()), float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975)), float(min(p, 1.0))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * pvals[i])
        adj[i] = min(run, 1.0)
    return adj


# ---------------------------------------------------------------- test
def check_frozen():
    lines = [l for l in (ROOT / "configs" / "FROZEN.txt").read_text().splitlines() if l and not l.startswith("#")]
    bad = []
    for l in lines:
        h, p = l.split("  ", 1)
        if sha(ROOT / p) != h:
            bad.append(p)
    if bad:
        raise SystemExit(f"frozen files changed: {bad}")
    log("all", len(lines), "frozen hashes match")


def test(force=False):
    check_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "RUN_STARTED").exists() and not force:
        raise SystemExit("test already run once; use --force and report the rerun")
    (OUT / "RUN_STARTED").write_text(time.strftime("%Y-%m-%d %H:%M:%S %z") + "\n")
    model_mod.HYBRID = True
    fd = json.load(open(FROZEN / "frozen_decisions.json"))
    thr = fd["thresholds"]
    deg = {int(k): v for k, v in json.load(open(FROZEN / "training_degree.json")).items()}
    with open(FROZEN / "b6_gbt.pkl", "rb") as f:
        gbt = pickle.load(f)
    rank_ref = dict(np.load(FROZEN / "rank_ref.npz"))
    man = json.load(open(FROZEN / "test_manifest.json"))

    batches = {}
    for n in (7, 8):
        b = rolling_batch(n, save_models=True)
        ids = np.sort(load_sets(n).row_id[(load_sets(n).trusted) & (load_sets(n).t_server >= 900.0)])
        assert hashlib.sha256(ids.astype(np.int64).tobytes()).hexdigest() == man[str(n)]["row_id_sha256"]
        b.aircraft = b.aircraft.astype(np.int64) + n * 100_000
        batches[str(n)] = b
    batches["pooled"] = concat([batches["7"], batches["8"]])
    scorer = Scorer(deg, gbt, load_learned(batches["7"]))
    res = {"started": (OUT / "RUN_STARTED").read_text().strip(), "sizes": {k: len(v) for k, v in batches.items()}}

    def hits(S, b, a, kind="mondrian"):
        return {k: decide(v, b.n, thr[kind][str(a)][k]) for k, v in S.items()}

    def seedmean(H, name):
        return np.mean([H[f"{name}_seed{s}"] for s in SEEDS], axis=0)

    # 1. realised FAR (H2) and benign alerts per aircraft-hour
    far = {}
    S_ben = {}
    for key in ("7", "8"):
        b = batches[key]
        S_ben[key] = scorer(b)
        st = stratum_of(b.n)
        hours = sum((b.t_server[b.aircraft == a].max() - b.t_server[b.aircraft == a].min()) / 3600.0
                    for a in np.unique(b.aircraft))
        far[key] = {"aircraft_hours": float(hours)}
        for a in ALPHAS:
            for kind in ("mondrian", "global"):
                H = hits(S_ben[key], b, a, kind)
                far[key][f"{kind}_{a}"] = {k: {"overall": float(h.mean()),
                                               "overall_ci95": list(cluster_ci(h, b.aircraft)),
                                               "per_stratum": [float(h[st == s].mean()) if (st == s).any() else None
                                                               for s in range(len(STRATUM_NAMES))],
                                               "per_stratum_ci95": [list(cluster_ci(h[st == s], b.aircraft[st == s]))
                                                                    if (st == s).any() else None
                                                                    for s in range(len(STRATUM_NAMES))],
                                               "alerts_per_aircraft_hour": float(h.sum() / max(hours, 1e-9))}
                                           for k, h in H.items()}
    res["far"] = far
    write_json(res, OUT / "test_results.json")
    log("FAR done")

    # 2. A0 offsets, pooled and per subset; H1 deltas with Holm
    b = batches["pooled"]
    st = stratum_of(b.n)
    S0 = {k: np.concatenate([S_ben["7"][k], S_ben["8"][k]]) for k in S_ben["7"]}
    analytic = [k for k in S0 if k.startswith("B") and k != "B6_gbt"]
    res["a0"] = {}
    h1 = []
    from sklearn.metrics import average_precision_score, roc_auc_score
    res["a0_auc"] = {}
    res["a0_per_subset"] = {}
    subset_of = (b.aircraft // 100_000).astype(int)
    for d in OFFSETS:
        att = offset_attack(b, float(d), seed=7000 + d)
        S1 = scorer(att)
        # threshold-free metrics: benign vs attacked copies of the same reports;
        # AUPRC weights attacks so that they make up 10% of the mix
        y = np.r_[np.zeros(len(b)), np.ones(len(att))]
        w = np.r_[np.ones(len(b)), np.full(len(att), (0.1 / 0.9) * len(b) / len(att))]
        auc = {}
        for k in S1:
            sc = np.nan_to_num(np.r_[S0[k], S1[k]], nan=-1e300, posinf=1e300)
            auc[k] = {"auroc": float(roc_auc_score(y, sc)),
                      "auprc_prev10": float(average_precision_score(y, sc, sample_weight=w))}
        for name in LEARNED:
            auc[f"{name}_mean"] = {m: float(np.mean([auc[f"{name}_seed{s_}"][m] for s_ in SEEDS]))
                                   for m in ("auroc", "auprc_prev10")}
        res["a0_auc"][str(d)] = auc
        for a in ALPHAS:
            H = hits(S1, att, a)
            for name in LEARNED:
                H[f"{name}_mean"] = seedmean(H, name)
            row = {}
            for k, h in H.items():
                row[k] = []
                for s in range(len(STRATUM_NAMES)):
                    m = st == s
                    if m.sum() == 0:
                        row[k].append(None)
                        continue
                    lo, hi = cluster_ci(h[m], att.aircraft[m])
                    row[k].append({"tpr": float(h[m].mean()), "ci95": [lo, hi], "n": int(m.sum())})
            res["a0"][f"{d}_{a}"] = row
            per = {}
            for sub_n in (7, 8):
                ms = subset_of == sub_n
                per[str(sub_n)] = {k: [
                    {"tpr": float(h[ms & (st == s_)].mean()),
                     "ci95": list(cluster_ci(h[ms & (st == s_)], att.aircraft[ms & (st == s_)]))}
                    if (ms & (st == s_)).any() else None for s_ in range(len(STRATUM_NAMES))]
                    for k, h in H.items()}
            res["a0_per_subset"][f"{d}_{a}"] = per
            if a == 0.01 and d <= 1000:
                for s in range(len(STRATUM_NAMES)):
                    m = st == s
                    best = max(analytic, key=lambda k: H[k][m].mean())
                    dlt, lo, hi, p = paired_delta(H["deepsets_mean"][m], H[best][m], att.aircraft[m])
                    h1.append({"offset_m": d, "stratum": STRATUM_NAMES[s], "best_analytic": best,
                               "delta": dlt, "ci95": [lo, hi], "p": p})
        log("A0", d, "done")
    core = [i for i, r in enumerate(h1) if r["stratum"] in ("3", "4", "5-6")]
    adj = holm(np.array([h1[i]["p"] for i in core]))
    for i, pa in zip(core, adj):
        h1[i]["p_holm"] = float(pa)
    res["h1"] = h1
    write_json(res, OUT / "test_results.json")

    # 3. A1/A2 spoofers
    res["spoofer"] = {}
    for nm, alt in (("A1_ground", (10.0, 10.0)), ("A2_airborne", (1000.0, 3000.0))):
        sp = _compact(spoofer_attack(b, seed=8100 if alt[0] < 100 else 8200, alt_range=alt))
        keep = np.where(sp.n >= 2)[0]
        sp = sp.subset(keep)
        H = hits(scorer(sp), sp, 0.01)
        for name in LEARNED:
            H[f"{name}_mean"] = seedmean(H, name)
        stp = stratum_of(sp.n)
        res["spoofer"][nm] = {"kept_with_2plus_rx": int(len(keep)), "of": int(len(b)),
                              "tpr": {k: [float(h[stp == s].mean()) if (stp == s).any() else None
                                          for s in range(len(STRATUM_NAMES))] for k, h in H.items()}}
    log("spoofers done")
    write_json(res, OUT / "test_results.json")

    # 4. A4 benign stress (H4)
    res["stress"] = {}
    for kind in ("drift", "integer_second", "position"):
        sb = stress_receivers(b, 0.05, kind, seed=9000)
        H = hits(scorer(sb), sb, 0.01)
        for name in LEARNED:
            H[f"{name}_mean"] = seedmean(H, name)
        res["stress"][kind] = {"far": {k: float(h.mean()) for k, h in H.items()},
                               "bad_sensors": sb.meta["bad_sensors"]}
    log("stress done")
    write_json(res, OUT / "test_results.json")

    # 5. track level
    seg = segment_ids(b)
    seg_thr = fd["segment_thresholds_alpha0.01"]
    goods = {nm: set(v["good"]) for nm, v in fd["b5"].items()}
    res["track"] = {"segments": int(seg.max() + 1)}

    def seg_all(bb):
        S = scorer(bb)
        out = {k: segment_mean(_rank(rank_ref[k], S[k]), seg) for k in rank_ref}
        for nm in LEARNED:
            out[f"{nm}_mean"] = np.nanmean([out[f"{nm}_seed{s}"] for s in SEEDS], axis=0)
        out["B5_baege"], _ = b5_scores(bb, seg, False, goods["B5_baege"])
        out["B5r_baege_robust"], _ = b5_scores(bb, seg, True, goods["B5r_baege_robust"])
        return out

    def seg_hits(sc):
        o = {}
        for k, v in sc.items():
            t = seg_thr.get(k)
            if t is None:  # seed mean: use mean of seed thresholds' decisions instead
                continue
            o[k] = float(np.mean(np.nan_to_num(v, nan=-np.inf) > t))
        for nm in LEARNED:
            o[f"{nm}_mean"] = float(np.mean([np.mean(np.nan_to_num(sc[f"{nm}_seed{s}"], nan=-np.inf)
                                                     > seg_thr[f"{nm}_seed{s}"]) for s in SEEDS]))
        return o
    res["track"]["benign_far"] = seg_hits(seg_all(b))
    res["track"]["A1T"] = seg_hits(seg_all(a1t_attack(b, seg, 9100)))
    for d in (100, 300, 1000, 3000):
        res["track"][f"A0_{d}"] = seg_hits(seg_all(track_offset_attack(b, seg, float(d), 9200 + d)))
    log("track done")
    write_json(res, OUT / "test_results.json")

    # 6. untrusted traffic FAR
    res["untrusted_far"] = {}
    for n in (7, 8):
        ball = rolling_batch(n, trusted=False, save_models=False)
        rs = load_sets(n)
        tr_ids = set(rs.row_id[rs.trusted].tolist())
        un = ball.subset(np.where(~np.isin(ball.row_id, list(tr_ids)))[0])
        H = hits(scorer(un), un, 0.01)
        for name in LEARNED:
            H[f"{name}_mean"] = seedmean(H, name)
        res["untrusted_far"][str(n)] = {"reports": int(len(un)), "far": {k: float(h.mean()) for k, h in H.items()}}
    log("untrusted done")
    write_json(res, OUT / "test_results.json")

    # 7. A3 adaptive attacker on a stratified sample (H3)
    rng = np.random.default_rng(9300)
    pick = np.concatenate([rng.choice(np.where(st == s)[0], min(300, int((st == s).sum())), replace=False)
                           for s in range(len(STRATUM_NAMES)) if (st == s).any()])
    bs = b.subset(pick)
    sts = stratum_of(bs.n)
    res["a3"] = {}
    targets = ["B_RF_mad", "B2b_pos_glrt", "B4_huber", "B6_gbt"] + [f"{nm}_seed0" for nm in LEARNED]
    for d_min in (1000.0, 3000.0):
        for k in targets:
            fn = (lambda bb, k=k: scorer(bb, only={k})[k])
            adv, _ = adaptive_attack(bs, fn, d_min, iters=25, seed=int(d_min) + len(k))
            h = decide(fn(adv), adv.n, thr["mondrian"]["0.01"][k])
            res["a3"][f"{k}_{int(d_min)}"] = [{"tpr": float(h[sts == s].mean()),
                                              "ci95": list(cluster_ci(h[sts == s], bs.aircraft[sts == s])),
                                              "n": int((sts == s).sum())} if (sts == s).any() else None
                                             for s in range(len(STRATUM_NAMES))]
            log("A3", k, d_min)
            write_json(res, OUT / "test_results.json")

    # 8. latency per report (batch 1). Learned verifiers include their inputs
    # (features and the four analytic scores of the hybrid model).
    from scores import score_chi2, score_huber, score_mad, score_pos_glrt
    one = b.subset(np.arange(1))
    fns = {"B_RF_mad": score_mad, "B2_chi2": score_chi2, "B2b_pos_glrt": score_pos_glrt, "B4_huber": score_huber}
    import copy
    for nm in [f"{x}_seed0" for x in LEARNED]:
        fns[nm] = (lambda bb, nm=nm: predict(scorer.learned[nm], bb, device()))
        cpu_model = copy.deepcopy(scorer.learned[nm]).to("cpu")
        fns[nm + "_cpu"] = (lambda bb, m=cpu_model: predict(m, bb, "cpu"))
    lat = {}
    for k, fn in fns.items():
        fn(one)
        ts = []
        for _ in range(300):
            t0 = time.perf_counter()
            fn(one)
            ts.append(time.perf_counter() - t0)
        lat[k] = {"median_us": float(np.median(ts) * 1e6), "p99_us": float(np.quantile(ts, 0.99) * 1e6),
                  "device": device() if ("seed" in k and not k.endswith("_cpu")) else "cpu"}
    n_params = {nm: int(sum(p.numel() for p in scorer.learned[f"{nm}_seed0"].parameters())) for nm in LEARNED}
    res["model_parameters"] = n_params
    res["latency_batch1"] = lat
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    write_json(res, OUT / "test_results.json")
    log("TEST FINISHED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.freeze:
        freeze()
    if a.test:
        test(a.force)
