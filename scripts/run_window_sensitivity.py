#!/usr/bin/env python3
"""Post-test sensitivity of the rolling clock to its window length (development data only).

Windows of 5, 10, 15 and 30 minutes, all with a 5-minute step, are compared on
the same reports: the last 30 minutes of each development hour, where every
window has a full history. Test subsets 7 and 8 are not read and the frozen
files are not changed.

1. Calibration quality on subsets 3, 5 and 6: spread of calibrated emission-time
   estimates around the report median (trusted reports, at least three
   calibrated receivers), as in the clock table of the paper.
2. Detection on subset 6: trusted reports are split by aircraft into a threshold
   part and an evaluation part; per-stratum conformal thresholds at 1% are set on
   the first and false alarms and offset detection are measured on the second,
   for the chi-square test, the position GLRT and the frozen DeepSets model
   (seed 0, trained with the 15-minute clock).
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
from attacks import offset_attack  # noqa: E402
from calib import rolling_clock  # noqa: E402
from conformal import STRATUM_NAMES, decide, fit_thresholds, stratum_of  # noqa: E402
from features import to_batch  # noqa: E402
from model import build, featurize  # noqa: E402
from pipeline import K, flat_index, load_sets, write_json  # noqa: E402
from scores import score_chi2, score_pos_glrt  # noqa: E402
from train import predict  # noqa: E402

OUT = ROOT / "reports" / "window"
WINDOWS_MIN = (5, 10, 15, 30)
STEP_S = 300.0
EVAL_FROM_S = 1800.0
ALPHA = 0.01
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def spread(rs, tau, ok, keep):
    """|tau_i - report median| over calibrated receivers of kept reports with >= 3 of them."""
    devs = []
    for r in np.where(keep)[0]:
        a, b = rs.ptr[r], rs.ptr[r + 1]
        t = tau[a:b][ok[a:b]]
        if len(t) >= 3:
            devs.append(np.abs(t - np.median(t)))
    d = np.concatenate(devs)
    return {"median": float(np.median(d)), "q90": float(np.quantile(d, 0.9)), "q99": float(np.quantile(d, 0.99)),
            "receptions": int(len(d))}


def batch(rs, tau, ok, sig, keep):
    idx = np.where(keep)[0]
    fi = flat_index(rs, idx)
    b = to_batch(rs.take(idx), K=K, seed=0, flat=(tau[fi], ok[fi], sig[fi]))
    return b.subset(np.where(b.n >= 2)[0])


def split(aircraft):
    lab = {int(a): int.from_bytes(hashlib.sha256(f"window|6|{int(a)}".encode()).digest()[:8], "big") % 2
           for a in np.unique(aircraft)}
    return np.array([lab[int(a)] for a in aircraft])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"windows_min": list(WINDOWS_MIN), "step_s": STEP_S, "eval_from_s": EVAL_FROM_S, "alpha": ALPHA,
           "spread": {}, "detection": {}}
    for n in (3, 5, 6):
        rs = load_sets(n)
        keep = (rs.t_server >= EVAL_FROM_S) & rs.trusted
        res["spread"][str(n)] = {}
        for w in WINDOWS_MIN:
            tau, ok, sig, _ = rolling_clock(rs, w * 60.0, STEP_S)
            res["spread"][str(n)][str(w)] = spread(rs, tau, ok, keep)
            log("spread", n, w, {k: round(v, 1) for k, v in res["spread"][str(n)][str(w)].items()})
        write_json(res, OUT / "window_sensitivity_dev.json")

    model_mod.HYBRID = True
    rs = load_sets(6)
    keep = (rs.t_server >= EVAL_FROM_S) & rs.trusted
    ds = None
    for w in WINDOWS_MIN:
        tau, ok, sig, _ = rolling_clock(rs, w * 60.0, STEP_S)
        b = batch(rs, tau, ok, sig, keep)
        if ds is None:
            x0, g0, _ = featurize(b.subset(np.arange(2)))
            ds = build("deepsets", x0.shape[-1], g0.shape[-1]).to(DEV)
            ds.load_state_dict(torch.load(ROOT / "models" / "v2" / "deepsets_seed0.pt", map_location=DEV))
        lab = split(b.aircraft)
        C, E = b.subset(np.where(lab == 0)[0]), b.subset(np.where(lab == 1)[0])

        def scores(bb):
            return {"chi2": score_chi2(bb), "glrt": score_pos_glrt(bb), "deepsets": predict(ds, bb, DEV)}

        thr = {k: fit_thresholds(v, C.n, ALPHA) for k, v in scores(C).items()}
        st = stratum_of(E.n)
        out = {"reports_C": int(len(C)), "reports_E": int(len(E))}
        S = scores(E)
        out["far"] = {k: float(decide(v, E.n, thr[k]).mean()) for k, v in S.items()}
        for d in (300, 1000):
            att = offset_attack(E, float(d), seed=900 + d)
            S1 = scores(att)
            out[f"tpr_{d}"] = {k: [float(decide(v, att.n, thr[k])[st == s].mean()) if (st == s).any() else None
                                   for s in range(len(STRATUM_NAMES))] for k, v in S1.items()}
        res["detection"][str(w)] = out
        log("detection", w, out["far"], {k: [round(x, 3) if x is not None else None for x in v]
                                          for k, v in out["tpr_300"].items()})
        write_json(res, OUT / "window_sensitivity_dev.json")
    log("WINDOW DONE")


if __name__ == "__main__":
    main()
