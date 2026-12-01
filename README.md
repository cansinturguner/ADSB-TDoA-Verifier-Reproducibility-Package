# Learned and analytic verification of ADS-B position claims — reproducibility package

This package reproduces every number and figure of the study "Learned and
Analytic Verification of ADS-B Position Claims in Crowdsourced IoT Sensor
Networks at Fixed False-Alarm Rates". It compares eight analytic and three learned
verifiers of ADS-B position claims on nanosecond arrival times from
GPS-synchronised OpenSky receivers in the LocaRDS data set, under one causal
clock calibration and at matched false-alarm rates.

## What is in the package

| Path | Content |
|---|---|
| `src/` | Data conversion, receiver sets, clock calibration, verifiers, attacks, models, conformal thresholds |
| `scripts/` | Download, development run, track-level run, freeze and test, ablations, figures |
| `configs/PROTOCOL.md` | Pre-registered protocol with dated amendments A1–A9 (frozen) |
| `configs/PROTOCOL_POSTTEST_NOTES.md` | What was done after the single test run |
| `configs/FROZEN.txt` | SHA-256 of the protocol, code, models and frozen files at freeze time |
| `configs/frozen/` | Thresholds, rank maps, boosted-tree model, training degrees, test manifest |
| `models/v2/` | Learned verifiers used in the test (DeepSets and Set Transformer, five seeds each) |
| `models/ablation/` | Models retrained for the ablations (development data only) |
| `reports/test/test_results.json` | All test results (subsets 7 and 8) |
| `reports/dev_v2/`, `reports/dev_history/` | Development runs, including superseded runs kept for transparency |
| `reports/ablation/` | Ablation results (development data only) |
| `reports/throughput/` | Reports verified per second on one CPU core (development data only; not pre-registered) |
| `reports/window/` | Calibration window length, 5 to 30 minutes (development data only; not pre-registered) |
| `reports/combination/` | Exploratory combination of DeepSets and the position GLRT (development data only; not pre-registered) |
| `reports/clock/` | Rolling clock models per subset; direct check of receiver offsets (development data only; not pre-registered) |
| `reports/prep/` | Conversion reports with SHA-256 of every LocaRDS file and output |
| `figures/` | Figures of the paper |
| `run_all.sh` | Full reproduction in two modes (`check`, `full`); see below |
| `requirements.lock.txt` | Exact Python package versions |

## Data

LocaRDS (Zenodo record 4739276, CC BY-SA) is not redistributed.
`scripts/download_locards.sh` downloads subsets 3 to 8 and checks their MD5
sums. Subsets 1 and 2 are not used.

## Environment

Python 3.14 with the packages in `requirements.lock.txt`. All runs used one
laptop: MacBook Air, Apple M3 (8-core CPU, 10-core GPU), 16 GB memory, macOS.
The learned models were trained on its GPU (PyTorch MPS backend); they also
run on CPU. Latency and throughput figures were measured on this machine.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt
```

## Reproduction

Run the package in a copy, so that the published files stay as they are.
`run_all.sh` has two modes:

| Mode | Steps | Time on an Apple M3 | Expected result |
|---|---|---|---|
| `./run_all.sh check` | Download, conversion, test with the frozen models and thresholds in this package | about 2 h | Same as the published results |
| `./run_all.sh full` | Download, conversion, training (five seeds per model), track-level development run, freeze, test, post-test analyses, figures | about 3.5 h | Same as the published results on the original machine; learned results may differ slightly on other hardware |

A full run in a clean copy on the original machine (Apple M3, macOS) reproduced
every number of the test and the development analyses exactly. On other
hardware, GPU training may not be bit-reproducible, so learned results may
differ slightly.

Both modes first move the published test results to `reports/test_published/`
and end with `scripts/compare_results.py`, which prints the main results of
the new run next to the published ones and the largest difference in each
result group.

The test step (`scripts/run_test.py --test`) first checks every hash in
`configs/FROZEN.txt`. It refuses to run if a frozen file changed, and it
refuses to run a second time in the same folder unless `--force` is given.
In full mode, `scripts/run_test.py --freeze` re-creates `configs/frozen/` and
`configs/FROZEN.txt` from development data before the test.

## Protocol and single test

The protocol, code, models and thresholds were frozen on 28 November 2026
before subsets 7 and 8 were read. The test ran once. All changes to the
protocol before the test are listed with their reasons in
`configs/PROTOCOL.md` (amendments A1–A9). Work done after the test (ablations and other checks on development data) is listed in
`configs/PROTOCOL_POSTTEST_NOTES.md`.

## Where the results come from

| Result | Source |
|---|---|
| Realised false-alarm rates (`fig_far_strata.pdf`) | `reports/test/test_results.json` → `far` |
| Offset detection and pre-registered differences (`fig_tpr_offset.pdf`; table of pre-registered differences) | → `a0`, `a0_per_subset`, `a0_auc`, `h1` |
| Detector-aware attacker (`fig_adaptive.pdf`) | → `a3` |
| Faulty receivers (`fig_stress_col.pdf`) | → `stress` |
| Track level (`fig_track_col.pdf`) | → `track` |
| Spoofers, untrusted traffic, latency | → `spoofer`, `untrusted_far`, `latency_batch1` |
| Receiver offsets across days (`fig_clock_days.pdf`) and clock-spread table | `reports/clock/clock_check_dev.json` (`scripts/run_clock_check.py`, development subsets 3–6) |
| Ablations | `reports/ablation/ablation_dev.json` |
| Exploratory combination | `reports/combination/combination_dev.json` (`scripts/run_combination.py`) |
| Combination at an equal false-alarm rate | `reports/combination/combination_matched_dev.json` (`scripts/run_combination_matched.py`) |
| Calibration window length | `reports/window/window_sensitivity_dev.json` (`scripts/run_window_sensitivity.py`) |
| Throughput | `reports/throughput/throughput_dev.json` (`scripts/run_throughput.py`) |
| System overview figure | `scripts/make_arch_figure.py` |

## Citation

Archived on Zenodo: https://doi.org/10.5281/zenodo.24710927 (version 1.0.0).
Source repository: https://github.com/cansinturguner/ADSB-TDoA-Verifier
Citation metadata are in `CITATION.cff`.

## License

Code: MIT. Derived results from LocaRDS: CC BY-SA 4.0. See `LICENSE`.
