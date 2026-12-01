#!/usr/bin/env python3
"""Post-test throughput check on one CPU core (development data only).

How many reports per second can one CPU core verify, and how does this compare
with the rate of reports that need verification? Reports are scored in batches
of 1, 64, 1024 and 8192 on subset 6 (rolling 15-minute clock). The learned
verifier is the frozen DeepSets model (seed 0) on CPU; its time includes the
four analytic scores it uses as inputs, so it also covers the combination with
the position GLRT (which reuses the GLRT score). The incoming rate is the number
of reports with at least two GPS-synchronised receivers per second in the
development subsets 3 to 6 (each one hour). Test subsets are not read.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"

import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import model as model_mod  # noqa: E402
from model import build, featurize  # noqa: E402
from pipeline import load_sets, rolling_batch, write_json  # noqa: E402
from scores import score_chi2, score_pos_glrt  # noqa: E402
from train import predict  # noqa: E402

OUT = ROOT / "reports" / "throughput"
N_REPORTS = 16384
BATCHES = (1, 64, 1024, 8192)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"cpu": platform.processor() or platform.machine(), "threads": 1, "batches": list(BATCHES),
           "incoming": {}, "reports_per_s": {}}
    for n in (3, 4, 5, 6):
        rs = load_sets(n)
        span = float(np.nanmax(rs.t_server) - np.nanmin(rs.t_server))
        res["incoming"][str(n)] = {"reports": int(len(rs)), "span_s": span, "per_s": len(rs) / span}
        log("incoming", n, round(len(rs) / span, 1))

    model_mod.HYBRID = True
    b = rolling_batch(6, save_models=False)
    rng = np.random.default_rng(0)
    b = b.subset(np.sort(rng.choice(len(b), min(N_REPORTS, len(b)), replace=False)))
    x0, g0, _ = featurize(b.subset(np.arange(2)))
    ds = build("deepsets", x0.shape[-1], g0.shape[-1])
    ds.load_state_dict(torch.load(ROOT / "models" / "v2" / "deepsets_seed0.pt", map_location="cpu"))
    ds = ds.to("cpu")
    fns = {"chi2": score_chi2, "glrt": score_pos_glrt,
           "deepsets_with_inputs": (lambda bb: predict(ds, bb, "cpu", bs=len(bb)))}
    for name, fn in fns.items():
        res["reports_per_s"][name] = {}
        for bs in BATCHES:
            n_use = min(len(b), 512 if bs == 1 else len(b))
            chunks = [b.subset(np.arange(i, min(i + bs, n_use))) for i in range(0, n_use, bs)]
            fn(chunks[0])
            t0 = time.perf_counter()
            for c in chunks:
                fn(c)
            dt = time.perf_counter() - t0
            res["reports_per_s"][name][str(bs)] = n_use / dt
            log(name, bs, round(n_use / dt, 1), "reports/s")
        write_json(res, OUT / "throughput_dev.json")
    log("THROUGHPUT DONE")


if __name__ == "__main__":
    main()
