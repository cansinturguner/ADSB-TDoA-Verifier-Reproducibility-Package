#!/usr/bin/env python3
"""Ablations on development data only (training subsets 3-5, evaluation subset 6).

The frozen code in src/ is not changed; variants are built here. Every arm is
scored with Mondrian conformal thresholds at FAR 1% fitted on subset 6 benign
reports, and with the same attacks (A0 at 100 m, 300 m, 1 km; A1/A2 spoofers).
Learned arms use seed 0 and protocol layout v2.

Arms
  base            hybrid DeepSets, rolling clock (the frozen model, seed 0)
  no_hybrid       DeepSets without the four analytic inputs (retrained)
  rssi            DeepSets with RSSI as an extra receiver input (retrained)
  offsets_ge1km   DeepSets trained on offsets of 1-20 km only (retrained)
  no_calibration  receiver offsets not removed (b_i = 0); DeepSets retrained
  gaussian_noise  spoofers built with Gaussian noise instead of real residuals
  all_receivers   non-GPS-synchronised receivers kept (evaluation only)
"""
import functools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import model as model_mod  # noqa: E402
import train as train_mod  # noqa: E402
from attacks import ecef_height, offset_attack, radio_horizon_m  # noqa: E402
from calib import emission_estimates, rolling_clock  # noqa: E402
from conformal import STRATUM_NAMES, decide, fit_thresholds, stratum_of  # noqa: E402
from features import local_frame, to_batch  # noqa: E402
from model import build, featurize  # noqa: E402
from pipeline import (K, WINDOW_S, STEP_S, early_stop_split, flat_index, load_sets,  # noqa: E402
                      rolling_batch, training_degree, write_json)
from scores import all_scores  # noqa: E402
from sets import C_M_PER_NS, ReceiverSets, geodetic_to_ecef  # noqa: E402
from train import _compact, concat, fit, predict  # noqa: E402

OUT = ROOT / "reports" / "ablation"
MODELS = ROOT / "models" / "ablation"
ALPHA = 0.01
OFFSETS = [100, 300, 1000]
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data variants
def batch_no_calibration(n, trusted=True):
    """Raw emission estimates: no receiver offsets removed, constant noise scale."""
    rs = load_sets(n)
    tau = emission_estimates(rs)
    keep = rs.t_server >= WINDOW_S
    if trusted:
        keep &= rs.trusted
    idx = np.where(keep)[0]
    fi = flat_index(rs, idx)
    b = to_batch(rs.take(idx), K=K, seed=0, flat=(tau[fi], np.ones(len(fi), bool), np.full(len(fi), 50.0)))
    return b.subset(np.where(b.n >= 2)[0])


def sets_all_receivers(n, min_rx=2):
    """Receiver sets that keep every receiver with a known position (GPS-synchronised or not)."""
    d = ROOT / "data" / "processed" / f"subset_{n}"
    sens = pd.read_parquet(d / "sensors.parquet")
    sens = sens[sens.lat.notna() & sens.lon.notna() & sens.height.notna()]
    sensor_xyz = {int(s): xyz for s, xyz in zip(sens.sensor, geodetic_to_ecef(sens.lat, sens.lon, sens.height))}
    m = pd.read_parquet(d / "messages.parquet")
    m = m[m.trusted & (m.n_all >= min_rx)]
    alt = m.geo_alt.where(m.geo_alt.notna(), m.baro_alt)
    ok = m.lat.notna() & m.lon.notna() & alt.notna() & m.t_server.notna()
    m = m[ok].assign(alt_m=alt[ok]).sort_values("row_id")
    r = pq.read_table(d / "receptions.parquet", columns=["row_id", "sensor", "toa_ns", "rssi"]).to_pandas()
    r = r[r.row_id.isin(m.row_id.values) & r.sensor.isin(list(sensor_xyz))].sort_values(["row_id", "sensor"])
    counts = r.groupby("row_id").size()
    m = m[m.row_id.isin(counts[counts >= min_rx].index)]
    r = r[r.row_id.isin(m.row_id.values)]
    counts = r.groupby("row_id").size().reindex(m.row_id.values).values
    return ReceiverSets(n, m.row_id.values.astype(np.int64), m.aircraft.values.astype(np.int32),
                        m.trusted.values.astype(bool), m.t_server.values, geodetic_to_ecef(m.lat.values, m.lon.values,
                                                                                            m.alt_m.values),
                        m.alt_m.values, np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                        r.sensor.values.astype(np.int32), r.toa_ns.values, r.rssi.values.astype(np.float32),
                        sensor_xyz)


def batch_all_receivers(n):
    rs = sets_all_receivers(n)
    tau, ok, sig, _ = rolling_clock(rs, WINDOW_S, STEP_S)
    idx = np.where(rs.t_server >= WINDOW_S)[0]
    fi = flat_index(rs, idx)
    b = to_batch(rs.take(idx), K=K, seed=0, flat=(tau[fi], ok[fi], sig[fi]))
    return b.subset(np.where(b.n >= 2)[0])


def spoofer_gaussian(b, seed, alt_range):
    """As attacks.spoofer_attack, but timing noise is Gaussian with each receiver's sigma."""
    rng = np.random.default_rng(seed)
    out = b.copy()
    M = len(b)
    east, north, up = local_frame(b.claim)
    ground = b.claim - b.alt_m[:, None] * up
    r = 300_000.0 * np.sqrt(rng.random(M))
    a = rng.uniform(0, 2 * np.pi, M)
    h = rng.uniform(alt_range[0], alt_range[1], M)
    p_att = ground + r[:, None] * (np.cos(a)[:, None] * east + np.sin(a)[:, None] * north) + h[:, None] * up
    med = np.nanmedian(np.where(b.mask, b.tau, np.nan), axis=1)
    e = rng.normal(0.0, b.sigma)
    d_att = np.linalg.norm(b.rx_xyz - p_att[:, None, :], axis=-1)
    d_claim = np.linalg.norm(b.rx_xyz - b.claim[:, None, :], axis=-1)
    out.tau = np.where(b.mask, med[:, None] + (d_att - d_claim) / C_M_PER_NS + e, 0.0)
    los = d_att <= radio_horizon_m(h[:, None], np.maximum(ecef_height(b.rx_xyz), 10.0))
    out.mask = b.mask & los
    return out


# ------------------------------------------------------------------ evaluation
def evaluate(name, ca, deg, learned=None, use_rssi=False, spoof_fn=None):
    from attacks import spoofer_attack

    def score(b):
        S = all_scores(b, deg)
        if learned is not None:
            S["learned"] = predict(learned, b, DEV, use_rssi=use_rssi)
        return S

    S0 = score(ca)
    thr = {k: fit_thresholds(v, ca.n, ALPHA) for k, v in S0.items()}
    st = stratum_of(ca.n)
    res = {"reports": int(len(ca)), "tpr": {}}
    for d in OFFSETS:
        att = offset_attack(ca, float(d), seed=500 + d)
        S1 = score(att)
        res["tpr"][f"A0_{d}"] = {k: [float(decide(v, att.n, thr[k])[st == s].mean()) if (st == s).any() else None
                                     for s in range(len(STRATUM_NAMES))] for k, v in S1.items()}
    for nm, alt in (("A1", (10.0, 10.0)), ("A2", (1000.0, 3000.0))):
        sp = (spoof_fn or (lambda b, sd, al: spoofer_attack(b, sd, alt_range=al)))(ca, 600 if nm == "A1" else 700, alt)
        sp = _compact(sp)
        sp = sp.subset(np.where(sp.n >= 2)[0])
        S2 = score(sp)
        sts = stratum_of(sp.n)
        res["tpr"][nm] = {k: [float(decide(v, sp.n, thr[k])[sts == s].mean()) if (sts == s).any() else None
                              for s in range(len(STRATUM_NAMES))] for k, v in S2.items()}
    log(name, "A0_300", {k: [round(x, 3) if x is not None else None for x in v]
                         for k, v in res["tpr"]["A0_300"].items() if k in ("B2b_pos_glrt", "learned")})
    return res


def load_base(ref):
    model_mod.HYBRID = True
    x0, g0, _ = featurize(ref.subset(np.arange(2)))
    m = build("deepsets", x0.shape[-1], g0.shape[-1]).to(DEV)
    m.load_state_dict(torch.load(ROOT / "models" / "v2" / "deepsets_seed0.pt", map_location=DEV))
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    results = {"alpha": ALPHA, "strata": STRATUM_NAMES, "arms": {}}
    parts = [early_stop_split(rolling_batch(n, save_models=False), n) for n in (3, 4, 5)]
    tr, va = concat([p[0] for p in parts]), concat([p[1] for p in parts])
    ca = rolling_batch(6, save_models=False)
    deg = training_degree([tr])
    log("train", len(tr), "early-stop", len(va), "subset6", len(ca))

    def save():
        write_json(results, OUT / "ablation_dev.json")

    base = load_base(ca)
    results["arms"]["base"] = evaluate("base", ca, deg, base)
    save()
    results["arms"]["gaussian_noise"] = evaluate("gaussian_noise", ca, deg, base, spoof_fn=spoofer_gaussian)
    save()

    def retrain(tag, hybrid=True, use_rssi=False, offsets=None, trb=tr, vab=va):
        model_mod.HYBRID = hybrid
        orig = train_mod.make_mixture
        if offsets is not None:
            train_mod.make_mixture = functools.partial(orig, offsets=offsets)
        try:
            m, hist = fit(trb, vab, name="deepsets", epochs=8, seed=0, device=DEV, use_rssi=use_rssi, log=log)
        finally:
            train_mod.make_mixture = orig
        torch.save(m.state_dict(), MODELS / f"deepsets_{tag}_seed0.pt")
        write_json(hist, OUT / f"history_{tag}.json")
        return m

    m = retrain("no_hybrid", hybrid=False)
    results["arms"]["no_hybrid"] = evaluate("no_hybrid", ca, deg, m)
    save()
    model_mod.HYBRID = True
    m = retrain("rssi", use_rssi=True)
    results["arms"]["rssi"] = evaluate("rssi", ca, deg, m, use_rssi=True)
    save()
    m = retrain("offsets_ge1km", offsets=(1000.0, 20_000.0))
    results["arms"]["offsets_ge1km"] = evaluate("offsets_ge1km", ca, deg, m)
    save()

    # no calibration: data, training and evaluation all without offsets
    parts_nc = []
    for n in (3, 4, 5):
        bnc = batch_no_calibration(n)
        parts_nc.append(early_stop_split(bnc, n))
    tr_nc, va_nc = concat([p[0] for p in parts_nc]), concat([p[1] for p in parts_nc])
    ca_nc = batch_no_calibration(6)
    m = retrain("no_calibration", trb=tr_nc, vab=va_nc)
    results["arms"]["no_calibration"] = evaluate("no_calibration", ca_nc, deg, m)
    save()

    # all receivers: evaluation only, base model and analytic tests
    model_mod.HYBRID = True
    ca_all = batch_all_receivers(6)
    results["arms"]["all_receivers"] = evaluate("all_receivers", ca_all, deg, base)
    results["arms"]["all_receivers"]["note"] = "receiver sets include non-GPS-synchronised receivers; base model not retrained"
    save()
    log("ABLATIONS DONE")


if __name__ == "__main__":
    main()
