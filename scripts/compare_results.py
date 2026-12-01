#!/usr/bin/env python3
"""Compare a re-run test_results.json with the published one.

Usage: python compare_results.py PUBLISHED.json RERUN.json

Prints the headline numbers side by side and the largest differences per
result group. Rates are shown in percent (differences in percentage points).
"""
import json
import sys

STRATA = ["2", "3", "4", "5-6", "7+"]


def leaves(d, path=()):
    """All numeric leaves of a nested result, with their path."""
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from leaves(v, path + (str(i),))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield path, float(d)


def get(r, *keys):
    for k in keys:
        r = r[k]
    return r


def headline(r):
    """Numbers quoted in the text, as (label, value in percent or raw)."""
    out = []
    s = STRATA.index
    out.append(("FAR subset 7, DeepSets seed 0, per-stratum, 1%", 100 * get(r, "far", "7", "mondrian_0.01", "deepsets_seed0", "overall")))
    out.append(("FAR subset 8, DeepSets seed 0, per-stratum, 1%", 100 * get(r, "far", "8", "mondrian_0.01", "deepsets_seed0", "overall")))
    out.append(("FAR subset 8, MAD, per-stratum, 1%", 100 * get(r, "far", "8", "mondrian_0.01", "B_RF_mad", "overall")))
    for off, st in [(300, "3"), (300, "4"), (1000, "3"), (100, "3")]:
        out.append((f"Offset {off} m, {st} rx, DeepSets (mean of seeds)", 100 * get(r, "a0", f"{off}_0.01", "deepsets_mean")[s(st)]["tpr"]))
        out.append((f"Offset {off} m, {st} rx, position GLRT", 100 * get(r, "a0", f"{off}_0.01", "B2b_pos_glrt")[s(st)]["tpr"]))
    for h in r["h1"]:
        if h["stratum"] in ("3", "4", "5-6"):
            out.append((f"H1 delta {h['offset_m']} m, {h['stratum']} rx (pp)", 100 * h["delta"]))
    for k in ["deepsets_seed0_1000", "B2b_pos_glrt_1000"]:
        out.append((f"Aware attacker {k}, 4 rx", 100 * r["a3"][k][s("4")]["tpr"]))
    for k in ["integer_second", "drift", "position"]:
        out.append((f"Stress {k}, DeepSets mean FAR", 100 * r["stress"][k]["far"]["deepsets_mean"]))
    out.append(("Track A1T, B5r", 100 * r["track"]["A1T"]["B5r_baege_robust"]))
    out.append(("Track A1T, DeepSets mean", 100 * r["track"]["A1T"]["deepsets_mean"]))
    out.append(("AUROC 100 m, DeepSets mean", r["a0_auc"]["100"]["deepsets_mean"]["auroc"]))
    return out


def main():
    a = json.load(open(sys.argv[1]))
    b = json.load(open(sys.argv[2]))
    print(f"{'Result':58s} {'published':>10s} {'re-run':>10s} {'diff':>8s}")
    for (lab, x), (_, y) in zip(headline(a), headline(b)):
        print(f"{lab:58s} {x:10.2f} {y:10.2f} {y - x:+8.2f}")
    print("\nLargest absolute differences per result group (all numeric values, raw units):")
    la = dict(leaves(a))
    lb = dict(leaves(b))
    groups = {}
    for p, x in la.items():
        if p in lb and p[0] not in ("started", "finished", "latency_batch1"):
            d = abs(lb[p] - x)
            g = p[0]
            if g not in groups or d > groups[g][0]:
                groups[g] = (d, p)
    for g, (d, p) in sorted(groups.items()):
        print(f"  {g:16s} max |diff| = {d:.4g}   at {'/'.join(p)}")
    missing = [p for p in la if p not in lb]
    if missing:
        print(f"\n{len(missing)} values of the published file are missing in the re-run.")


if __name__ == "__main__":
    main()
