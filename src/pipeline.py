"""Shared steps: partitions, frozen clock, batches, scores for every verifier."""
import hashlib
import json
from pathlib import Path

import numpy as np

from calib import fit_clock_model, load_model, rolling_clock, save_model
from features import to_batch, geometry
from scores import all_scores
from sets import ReceiverSets

ROOT = Path(__file__).resolve().parents[1]
SETS = ROOT / "data" / "sets"
CFG = ROOT / "configs"
SPLIT_SEED = 2611
K = 16


def aircraft_group(subset, aircraft, seed=SPLIT_SEED):
    h = [int.from_bytes(hashlib.sha256(f"{seed}|{subset}|{int(a)}".encode()).digest()[:8], "big") % 2
         for a in aircraft]
    return np.array(["A" if x == 0 else "B" for x in h])


def load_sets(n):
    return ReceiverSets.load(SETS / f"subset_{n}_min2.npz")


def benign_sets(n, trusted=True):
    rs = load_sets(n)
    return rs.take(np.where(rs.trusted)[0]) if trusted else rs


def subset6_groups(trusted=True):
    rs = benign_sets(6, trusted)
    ac = np.unique(rs.aircraft)
    grp = dict(zip(ac.tolist(), aircraft_group(6, ac)))
    g = np.array([grp[int(a)] for a in rs.aircraft])
    return rs.take(np.where(g == "A")[0]), rs.take(np.where(g == "B")[0])


def frozen_clock(path=CFG / "clock_subset6A.json"):
    if path.exists():
        return load_model(path)
    a, _ = subset6_groups()
    clock = fit_clock_model(a)
    clock["source"] = "LocaRDS subset 6, aircraft group A, trusted, >=3 good receivers"
    save_model(clock, path)
    return clock


def batch_for(rs, clock, seed=0):
    b = to_batch(rs, clock, K=K, seed=seed)
    return b.subset(np.where(b.n >= 2)[0])


def training_degree(batches):
    deg = {}
    for b in batches:
        s, c = np.unique(b.sensor[b.mask], return_counts=True)
        for k, v in zip(s.tolist(), c.tolist()):
            deg[k] = deg.get(k, 0) + v
    return deg


def summary_features(b, S):
    """Report-level summaries for B6 (gradient-boosted trees)."""
    _, _, hdop = geometry(b)
    cols = [np.nan_to_num(S[k], nan=-1.0) for k in sorted(S)]
    cols += [b.n.astype(float), b.alt_m / 1000.0, np.log10(hdop + 1e-3)]
    return np.stack(cols, axis=1)


def manifest_entry(name, rs_or_batch, row_ids):
    ids = np.sort(np.asarray(row_ids, dtype=np.int64))
    return {"name": name, "reports": int(len(ids)),
            "row_id_sha256": hashlib.sha256(ids.tobytes()).hexdigest()}


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=float)


WINDOW_S, STEP_S = 900.0, 300.0


def flat_index(rs, idx):
    starts, stops = rs.ptr[idx], rs.ptr[idx + 1]
    return np.concatenate([np.arange(a, b) for a, b in zip(starts, stops)]) if len(idx) else np.zeros(0, int)


def rolling_batch(n, trusted=True, seed=0, save_models=True):
    """Batch of subset n with the causal rolling clock.

    The clock uses every report (all aircraft). The returned batch keeps
    reports at or after the first full window, and only trusted aircraft
    when trusted=True.
    """
    rs = load_sets(n)
    tau, ok, sig, models = rolling_clock(rs, WINDOW_S, STEP_S)
    if save_models:
        write_json({"subset": n, "window_s": WINDOW_S, "step_s": STEP_S, "blocks": models},
                   ROOT / "reports" / "clock" / f"rolling_clock_subset_{n}.json")
    keep = rs.t_server >= WINDOW_S
    if trusted:
        keep &= rs.trusted
    idx = np.where(keep)[0]
    fi = flat_index(rs, idx)
    sub = rs.take(idx)
    b = to_batch(sub, K=K, seed=seed, flat=(tau[fi], ok[fi], sig[fi]))
    return b.subset(np.where(b.n >= 2)[0])


def split_by_group(b, subset):
    ac = np.unique(b.aircraft)
    g = dict(zip(ac.tolist(), aircraft_group(subset, ac)))
    lab = np.array([g[int(a)] for a in b.aircraft])
    return b.subset(np.where(lab == "A")[0]), b.subset(np.where(lab == "B")[0])


def early_stop_split(b, subset, share_mod=10, seed=SPLIT_SEED):
    """Protocol v2: about 1 in share_mod aircraft of a training subset go to early stopping."""
    ac = np.unique(b.aircraft)
    h = {int(a): int.from_bytes(hashlib.sha256(f"{seed}|{subset}|{int(a)}|earlystop".encode()).digest()[:8], "big")
         % share_mod for a in ac}
    lab = np.array([h[int(a)] for a in b.aircraft])
    return b.subset(np.where(lab != 0)[0]), b.subset(np.where(lab == 0)[0])
