#!/usr/bin/env python3
"""Clock checks on development subsets 3-6 (post-test, development data only).

1. Direct receiver offsets. For each receiver and report, the emission-time
   estimate minus the median of at least three other receivers in the same
   report. Receivers that share a large constant offset (about 60 or 120 us)
   are left out of each other's reference, so a group that hears the same
   aircraft cannot set its own reference. Offsets are given per hour and per
   5-minute part of the hour.
2. The same offsets from the alternating-median fit on trusted reports, as in
   the first protocol draft, for comparison.
3. Spread of calibrated emission-time estimates around the report median for
   four calibration rules, on the same receptions: whole hour (not causal),
   first 15 minutes applied to the rest of the hour, subset 3 applied to a
   later hour, and the causal rolling rule (15-minute window, 5-minute step).

Output: reports/clock/clock_check_dev.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from calib import emission_estimates, fit_clock_model, rolling_clock  # noqa: E402
from pipeline import load_sets, WINDOW_S, STEP_S  # noqa: E402

SUBSETS = [3, 4, 5, 6]
PART_S = 300.0
MIN_REF = 3
MIN_OBS = 200


def offsets_of(model, sensors):
    rec = model["receivers"]
    return np.array([rec[str(i)]["offset_ns"] if str(i) in rec else np.nan for i in sensors])


def direct_offsets(rs):
    """Per receiver: median of (tau_i - median of independent others), per hour and per part."""
    tau = emission_estimates(rs)
    hour_fit = fit_clock_model(rs, drift=False)
    rec = hour_fit["receivers"]
    b = offsets_of(hour_fit, rs.sensor)
    tc = tau - b
    seg = np.repeat(np.arange(len(rs)), rs.n_rx)
    part = np.minimum((rs.t_server[seg] // PART_S).astype(int), 11)
    # receivers with a large constant offset, grouped by its size (10 us bins)
    big = {int(k): int(round(v["offset_ns"] / 10_000.0)) for k, v in rec.items() if abs(v["offset_ns"]) > 10_000}
    out = {}
    for r in sorted(int(k) for k in rec):
        mine = np.unique(seg[rs.sensor == r])
        if len(mine) == 0:
            continue
        in_rep = np.isin(seg, mine)
        if r in big:
            excl = np.array([k for k, g in big.items() if g == big[r]])
        else:
            excl = np.array([r])
        ref_mask = in_rep & ~np.isin(rs.sensor, excl) & ~np.isnan(tc)
        ref = pd.DataFrame({"s": seg[ref_mask], "v": tc[ref_mask]}).groupby("s").v.agg(["median", "size"])
        ref = ref[ref["size"] >= MIN_REF]
        tgt = np.where((rs.sensor == r) & np.isin(seg, ref.index.values))[0]
        if len(tgt) < MIN_OBS:
            continue
        dd = tau[tgt] - ref.loc[seg[tgt], "median"].values
        keep = np.abs(dd - np.median(dd)) < 20_000       # drop whole-second and gross errors
        d, p = dd[keep], part[tgt][keep]
        parts = [float(np.median(d[p == k])) if (p == k).sum() >= 30 else None for k in range(12)]
        out[str(r)] = {"hour_ns": float(np.median(d)), "n": int(len(d)), "parts_ns": parts}
    # same gauge as the fits: median over receivers set to zero
    g = np.median([v["hour_ns"] for v in out.values()])
    for v in out.values():
        v["hour_ns"] -= g
        v["parts_ns"] = [None if x is None else x - g for x in v["parts_ns"]]
    return out


def spread(rs, tc, ok, keep):
    """Absolute deviation from the report median, receptions of kept reports with >=3 calibrated receivers."""
    seg = np.repeat(np.arange(len(rs)), rs.n_rx)
    m = keep[seg] & ok
    df = pd.DataFrame({"s": seg[m], "v": tc[m]})
    g = df.groupby("s").v
    n = g.transform("size").values
    dev = np.abs(df.v.values - g.transform("median").values)[n >= 3]
    return [float(x) for x in np.quantile(dev, [0.5, 0.9, 0.99])]


def calibration_table(sets):
    ref3 = fit_clock_model(sets[3], drift=False)
    rows = {}
    for n in [3, 5, 6]:
        rs = sets[n]
        tau = emission_estimates(rs)
        t = rs.t_server
        whole = tau - offsets_of(fit_clock_model(rs, drift=False), rs.sensor)
        first = tau - offsets_of(fit_clock_model(rs.take(np.where(t < WINDOW_S)[0]), drift=False), rs.sensor)
        prev = tau - offsets_of(ref3, rs.sensor)
        roll, roll_ok, _, _ = rolling_clock(rs, WINDOW_S, STEP_S)
        ok = ~np.isnan(whole) & ~np.isnan(first) & ~np.isnan(prev) & roll_ok
        keep = rs.trusted & (t >= WINDOW_S)
        rows[str(n)] = {
            "whole_hour": spread(rs, whole, ok, keep),
            "first_15_min": spread(rs, first, ok, keep),
            "subset_3_applied": None if n == 3 else spread(rs, prev, ok, keep),
            "rolling_15_5": spread(rs, roll, ok, keep),
        }
        print("table", n, rows[str(n)], flush=True)
    return rows


def main():
    sets = {n: load_sets(n) for n in SUBSETS}
    direct = {str(n): direct_offsets(sets[n]) for n in SUBSETS}
    fitted = {str(n): {k: v["offset_ns"] for k, v in
                       fit_clock_model(sets[n].take(np.where(sets[n].trusted)[0]))["receivers"].items()}
              for n in SUBSETS}
    common = sorted(set.intersection(*[set(direct[str(n)]) for n in SUBSETS]), key=int)
    X = np.array([[direct[str(n)][r]["hour_ns"] for n in SUBSETS] for r in common])
    days = X.max(1) - X.min(1)
    steps = []
    for n in SUBSETS:
        for r, v in direct[str(n)].items():
            p = [x for x in v["parts_ns"] if x is not None]
            if len(p) >= 3:
                steps.append({"subset": n, "receiver": int(r), "range_ns": float(max(p) - min(p))})
    steps.sort(key=lambda s: -s["range_ns"])
    out = {
        "method": "direct: tau_i minus median of >=3 other receivers in the report; receivers sharing a large "
                  "constant offset excluded from each other's reference; gauge = median over receivers",
        "subsets": SUBSETS,
        "common_receivers": common,
        "between_days": {"receivers": len(common), "median_ns": float(np.median(days)),
                         "q90_ns": float(np.quantile(days, 0.9)), "max_ns": float(days.max()),
                         "per_receiver_ns": dict(zip(common, days.tolist()))},
        "within_hour_largest_ranges": steps[:12],
        "direct": direct,
        "alternating_median_trusted_fit": fitted,
        "calibration_table": calibration_table(sets),
    }
    path = ROOT / "reports" / "clock" / "clock_check_dev.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ["between_days", "within_hour_largest_ranges"]}, indent=1))


if __name__ == "__main__":
    main()
