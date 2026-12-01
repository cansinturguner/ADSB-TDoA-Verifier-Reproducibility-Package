# Post-test notes (after the single test run of 28-29 Nov 2026)

PROTOCOL.md is frozen (its SHA-256 is in FROZEN.txt) and is not edited.
Everything below happened after the test run and is reported as such.

**P1 (29 Nov 2026) Ablations.** Amendment A6 placed all ablations on
development data. They were run after the test, on subsets 3-6 only, with
seed 0 and layout v2 (scripts/run_ablation.py, reports/ablation/). No test
subset was read. Arms: no hybrid inputs, RSSI added, training offsets of
1-20 km only, no clock calibration, Gaussian spoofer noise, and all
receivers (non-GPS-synchronised receivers kept; evaluation only). The
DeepSets / Set Transformer and global / per-stratum comparisons are already
covered by the development and test runs.

**P2 (29 Nov 2026) One-class ablation dropped.** Protocol section 5 listed
a benign-only (one-class) learned verifier as ablation (5). It needs a
different model and training objective, not a switch on the existing one,
and was not built. It is reported as not done.

**P3 (29 Nov 2026) All-receiver sensitivity.** Protocol section 2 named
"all receivers" as a sensitivity check. It is run as ablation arm
all_receivers on subset 6 (development), not on the test subsets.

**P4 (29 Nov 2026) Exploratory combination of DeepSets and the position
GLRT.** Not pre-registered. Development data only (scripts/run_combination.py,
reports/combination/). The frozen DeepSets model (seed 0) and the position
GLRT are scored on subset 6, split by aircraft into rank (25%), threshold
(25%) and evaluation (50%) parts. The combined score is the larger of the
two per-stratum benign ranks; one split-conformal threshold per stratum is
set at 1%. All three verifiers use the same threshold and evaluation parts.
No test subset was read. The first run stopped ranks at 1, so the threshold
of the small 7+ stratum reached 1.0 and no report could exceed it; ranks
now keep growing above the reference maximum. That run is kept as
reports/combination/combination_dev_superseded_rank_tie.json.

**P5 (29 Nov 2026) System figure.** scripts/make_arch_figure.py draws the
system overview figure. It contains no results.

**P6 (29 Nov 2026) Calibration window length.** Not pre-registered.
Development data only (scripts/run_window_sensitivity.py, reports/window/).
Windows of 5, 10, 15 and 30 minutes, each with a 5-minute step, compared on
the last 30 minutes of each development hour (subsets 3, 5 and 6 for the
clock spread; subset 6, split by aircraft into threshold and evaluation
halves, for detection). The frozen 15-minute clock and models are unchanged.

**P7 (29 Nov 2026) Throughput on one CPU core.** Not pre-registered.
Development data only (scripts/run_throughput.py, reports/throughput/).
Reports of subset 6 are scored on one CPU thread in batches of 1, 64, 1024
and 8192, and compared with the rate of reports with at least two
GPS-synchronised receivers in development subsets 3 to 6.

**P8 (30 Nov 2026) Combination at an equal false-alarm rate.** Not
pre-registered. Development data only (scripts/run_combination_matched.py,
reports/combination/combination_matched_dev.json). Same splits, rank maps,
attacks and seeds as P4, but the thresholds of DeepSets, the position GLRT
and the combination are set on the evaluation part itself, so each raises a
realised false-alarm rate of 1% there. With part-C thresholds the realised
rates had differed (0.66%, 1.19%, 1.24%).

**P9 (30 Nov 2026) Direct check of receiver offsets.** Not pre-registered.
Development data only (scripts/run_clock_check.py,
reports/clock/clock_check_dev.json). Each receiver's offset is measured
directly: its emission-time estimate minus the median of at least three other
receivers in the same report, with receivers that share a large constant
offset left out of each other's reference. This replaces the offsets in the
figure of receiver offsets across days, which had come from the
alternating-median fit on trusted reports. That fit placed three receivers
sharing an offset of about 120 us 1.7 to 2.1 us away from their direct
offsets on subset 5, so the earlier between-day spread (up to 2.0 us) was
partly an artefact of the fit. The same script recomputes the clock-spread
table with offset-only fits on all reports, compared on the same receptions,
and adds a row with subset-3 offsets applied to later days. The frozen
rolling clock, models, thresholds and test results are unchanged.
