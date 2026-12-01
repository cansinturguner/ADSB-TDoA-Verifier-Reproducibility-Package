"""Reference-free receiver clock calibration.

Model for receiver i hearing report m (GPS-synchronised receivers):
    tau_mi = t_mi - |p_m - s_i| / c = T_m + b_i + d_i * (t_m - t0) + e_mi
T_m is the unknown emission time of report m. b_i is a constant offset and
d_i a linear drift (ns per hour). No receiver is a reference: the gauge is
fixed by setting the median of b over receivers to zero. All fits are robust
(medians and Huber weights), so integer-second jumps and bad positions do not
pull the estimates.
"""
import json

import numpy as np
import pandas as pd

from sets import C_M_PER_NS


def emission_estimates(rs):
    pos = rs.sensor_positions()
    claim = np.repeat(rs.claim, rs.n_rx, axis=0)
    return rs.toa_ns - np.linalg.norm(claim - pos, axis=1) / C_M_PER_NS


def _seg_median(values, seg, n):
    df = pd.DataFrame({"s": seg, "v": values})
    out = np.full(n, np.nan)
    g = df.groupby("s").v.median()
    out[g.index.values] = g.values
    return out


def huber_line(x, y, k=1.5, iters=8):
    """Robust line y = a + b x with Huber weights."""
    a, b = np.median(y), 0.0
    for _ in range(iters):
        r = y - (a + b * x)
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 1e-6)
        w = np.minimum(1.0, k * s / np.maximum(np.abs(r), 1e-12))
        W = w.sum()
        xm, ym = (w * x).sum() / W, (w * y).sum() / W
        var = (w * (x - xm) ** 2).sum()
        b = (w * (x - xm) * (y - ym)).sum() / var if var > 0 else 0.0
        a = ym - b * xm
    return a, b, s


def fit_clock_model(rs, iters=6, min_obs=200, drift=True, gate_ns=5_000.0):
    """Fit b_i and d_i on benign reports with at least three receivers."""
    sel = np.where(rs.n_rx >= 3)[0]
    s = rs.take(sel)
    tau = emission_estimates(s)
    seg = np.repeat(np.arange(len(s)), s.n_rx)
    th = np.repeat((s.t_server - 1800.0) / 3600.0, s.n_rx)  # hours from mid-hour
    sensors = np.unique(s.sensor)
    b = {int(i): 0.0 for i in sensors}
    d = {int(i): 0.0 for i in sensors}
    scale = {}
    nobs = {}
    for it in range(iters):
        corr = np.array([b[int(i)] for i in s.sensor]) + np.array([d[int(i)] for i in s.sensor]) * th
        T = _seg_median(tau - corr, seg, len(s))
        res = tau - T[seg]
        for i in sensors:
            mask = s.sensor == i
            y, x = res[mask], th[mask]
            # gate gross errors (integer seconds, broken positions) before the fit
            keep = np.abs(y - np.median(y)) < max(gate_ns, 0.0)
            y, x = y[keep], x[keep]
            nobs[int(i)] = int(keep.sum())
            if keep.sum() < min_obs:
                continue
            if drift:
                a_, b_, s_ = huber_line(x, y)
            else:
                a_, b_ = np.median(y), 0.0
                s_ = 1.4826 * np.median(np.abs(y - a_))
            b[int(i)], d[int(i)], scale[int(i)] = float(a_), float(b_), float(s_)
        g = np.median([b[int(i)] for i in sensors if nobs.get(int(i), 0) >= min_obs])
        for i in b:
            b[i] -= g
    calibrated = sorted(i for i in b if nobs.get(i, 0) >= min_obs)
    return {
        "model": "tau = T + b + d*hours_from_mid_hour",
        "gauge": "median offset over calibrated receivers = 0",
        "gate_ns": gate_ns,
        "min_obs": min_obs,
        "receivers": {str(i): {"offset_ns": b[i], "drift_ns_per_h": d[i], "residual_scale_ns": scale.get(i),
                               "n_obs": nobs.get(i, 0)} for i in calibrated},
    }


def apply_clock_model(rs, model, mid_hour_s=1800.0):
    """Per-reception corrected emission estimates and a calibrated mask."""
    tau = emission_estimates(rs)
    rec = model["receivers"]
    th = np.repeat((rs.t_server - mid_hour_s) / 3600.0, rs.n_rx)
    off = np.array([rec[str(i)]["offset_ns"] if str(i) in rec else np.nan for i in rs.sensor])
    dr = np.array([rec[str(i)]["drift_ns_per_h"] if str(i) in rec else 0.0 for i in rs.sensor])
    return tau - off - dr * th, ~np.isnan(off)


def save_model(model, path):
    with open(path, "w") as f:
        json.dump(model, f, indent=2, sort_keys=True)


def load_model(path):
    with open(path) as f:
        return json.load(f)


def rolling_clock(rs, window_s=900.0, step_s=300.0, min_obs=100):
    """Causal clock: each block [t, t+step) uses an offset-only fit on [t-window, t).

    The fit uses every report in the window with three or more receivers,
    whatever the aircraft; no trust label is needed. Reports before the first
    full window get no estimate. Returns per-reception corrected emission
    estimates, a calibrated mask, per-reception noise scales, and the list of
    block models.
    """
    tau_raw = emission_estimates(rs)
    seg = np.repeat(np.arange(len(rs)), rs.n_rx)
    t_rep = rs.t_server
    out = np.full(len(tau_raw), np.nan)
    sig = np.full(len(tau_raw), np.nan)
    models = []
    start = window_s
    t_end = float(np.nanmax(t_rep)) + 1.0
    while start < t_end:
        win = np.where((t_rep >= start - window_s) & (t_rep < start))[0]
        blk = (t_rep[seg] >= start) & (t_rep[seg] < start + step_s)
        model = fit_clock_model(rs.take(win), drift=False, min_obs=min_obs)
        rec = model["receivers"]
        idx = np.where(blk)[0]
        s_ids = rs.sensor[idx]
        off = np.array([rec[str(i)]["offset_ns"] if str(i) in rec else np.nan for i in s_ids])
        sc = np.array([rec[str(i)]["residual_scale_ns"] if str(i) in rec else np.nan for i in s_ids])
        out[idx] = tau_raw[idx] - off
        sig[idx] = sc
        models.append({"block_start_s": start, "block_end_s": start + step_s, "window_s": window_s,
                       "reports_in_window": int(len(win)), "receivers": rec})
        start += step_s
    return out, ~np.isnan(out), sig, models
