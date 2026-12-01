#!/usr/bin/env python3
"""Development run for the track-level comparison and B5 parameter choice.

B5 parameters (m_pair, d_pair, T_sensor quantile) are chosen on the
early-stop partition (protocol v2) by mean segment TPR at FAR 1% over A1T
and segment-level A0 (300 m, 1 km). Thresholds are then fitted on subset 6
benign segments, and the same attacks are scored there.
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import model as model_mod  # noqa: E402
from baege import characteristic_variances, pair_table, select_sensors, track_scores  # noqa: E402
from conformal import conformal_threshold  # noqa: E402
from model import build, featurize  # noqa: E402
from pipeline import early_stop_split, rolling_batch, write_json  # noqa: E402
from scores import all_scores  # noqa: E402
from tracklevel import a1t_attack, rank_transform, segment_ids, segment_mean, track_offset_attack  # noqa: E402
from train import concat, predict  # noqa: E402

ALPHA = 0.01


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def b5_segment_scores(b, seg, m_pair, d_pair, good, robust=False):
    keep = seg >= 0
    pt = pair_table(b.subset(np.where(keep)[0]), seg[keep])
    cv = characteristic_variances(pt, m_pair=m_pair, d_pair_km=d_pair, robust=robust)
    s = track_scores(cv, good)
    out = np.full(seg.max() + 1, np.nan)
    out[s.index.values.astype(int)] = s.values
    return out, cv


def main():
    model_mod.HYBRID = True
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    parts = []
    for n in (3, 4, 5):
        e = early_stop_split(rolling_batch(n, save_models=False), n)[1]
        e.aircraft = e.aircraft.astype(np.int64) + n * 100_000  # aircraft ids are per subset
        parts.append(e)
    es = concat(parts)
    c6 = rolling_batch(6, save_models=False)
    log("early-stop", len(es), "subset6", len(c6))

    # --- B5 parameter choice on early-stop data
    seg_es = segment_ids(es)
    log("early-stop segments", int(seg_es.max() + 1))
    att_es = {"A1T": a1t_attack(es, seg_es, 11), "A0_300": track_offset_attack(es, seg_es, 300.0, 12),
              "A0_1000": track_offset_attack(es, seg_es, 1000.0, 13)}
    grid = []
    for robust, m_pair, d_pair, q in itertools.product((False, True), (5, 10), (0.0, 20.0, 50.0), (0.8, 0.9, 0.95)):
        _, cvb = b5_segment_scores(es, seg_es, m_pair, d_pair, set(), robust)
        both = np.concatenate([cvb.groupby("i")["var"].median().values, cvb.groupby("j")["var"].median().values])
        t_sensor = float(np.quantile(both, q)) if len(both) else np.inf
        good, _ = select_sensors(cvb, t_sensor)
        sb, _ = b5_segment_scores(es, seg_es, m_pair, d_pair, good, robust)
        thr = conformal_threshold(sb, ALPHA)
        tprs = []
        for k, a in att_es.items():
            sa, _ = b5_segment_scores(a, seg_es, m_pair, d_pair, good, robust)
            tprs.append(float(np.mean(np.nan_to_num(sa, nan=-np.inf) > thr)))
        grid.append({"robust": robust, "m_pair": m_pair, "d_pair_km": d_pair, "t_sensor_quantile": q, "t_sensor": t_sensor,
                     "good_sensors": len(good), "tpr": dict(zip(att_es, tprs)), "mean_tpr": float(np.mean(tprs)),
                     "coverage": float(np.isfinite(sb).mean())})
        log("B5 grid robust" if robust else "B5 grid", m_pair, d_pair, q, "good", len(good), "mean TPR", round(np.mean(tprs), 3),
            "coverage", round(float(np.isfinite(sb).mean()), 3))
    best_by = {}
    for rb in (False, True):
        best_by[rb] = max([g for g in grid if g["robust"] == rb], key=lambda g: (g["mean_tpr"], g["coverage"]))
        log("B5r chosen" if rb else "B5 chosen", best_by[rb])

    # --- evaluation on subset 6
    seg6 = segment_ids(c6)
    nseg = int(seg6.max() + 1)
    log("subset6 segments", nseg)
    deg = {}
    s_, c_ = np.unique(c6.sensor[c6.mask], return_counts=True)
    deg = dict(zip(s_.tolist(), c_.tolist()))
    learned = {}
    for name in ("deepsets", "set_transformer"):
        p = ROOT / "models" / "v2" / f"{name}_seed0.pt"
        if p.exists():
            x0, g0, _ = featurize(c6.subset(np.arange(2)))
            m = build(name, x0.shape[-1], g0.shape[-1]).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            learned[name] = m

    def per_report(b):
        S = all_scores(b, deg)
        S.pop("B3_mlat")
        for k, m in learned.items():
            S[k] = predict(m, b, device)
        return S

    S_ben = per_report(c6)
    ranks = {k: rank_transform(v) for k, v in S_ben.items()}
    good6 = {}
    seg_ben = {k: segment_mean(ranks[k](v), seg6) for k, v in S_ben.items()}
    for rb, nm in ((False, "B5_baege"), (True, "B5r_baege_robust")):
        bb = best_by[rb]
        good6[rb], _ = select_sensors(b5_segment_scores(c6, seg6, bb["m_pair"], bb["d_pair_km"], set(), rb)[1],
                                      bb["t_sensor"])
        seg_ben[nm], _ = b5_segment_scores(c6, seg6, bb["m_pair"], bb["d_pair_km"], good6[rb], rb)
    thr = {k: conformal_threshold(v, ALPHA) for k, v in seg_ben.items()}
    res = {"alpha": ALPHA, "segments": nseg, "b5_choice": {str(k): v for k, v in best_by.items()},
           "b5_grid": grid, "tpr": {}, "coverage": {}}
    for k, v in seg_ben.items():
        res["coverage"][k] = float(np.isfinite(v).mean())
    attacks = {"A1T": a1t_attack(c6, seg6, 21)}
    for d in (100, 300, 1000, 3000):
        attacks[f"A0_{d}"] = track_offset_attack(c6, seg6, float(d), 30 + d)
    for an, a in attacks.items():
        S_a = per_report(a)
        seg_a = {k: segment_mean(ranks[k](v), seg6) for k, v in S_a.items()}
        for rb, nm in ((False, "B5_baege"), (True, "B5r_baege_robust")):
            bb = best_by[rb]
            seg_a[nm], _ = b5_segment_scores(a, seg6, bb["m_pair"], bb["d_pair_km"], good6[rb], rb)
        res["tpr"][an] = {k: float(np.mean(np.nan_to_num(v, nan=-np.inf) > thr[k])) for k, v in seg_a.items()}
        log(an, {k: round(v, 3) for k, v in res["tpr"][an].items()})
    write_json(res, ROOT / "reports" / "dev_v2" / "track_level_dev.json")


if __name__ == "__main__":
    main()
