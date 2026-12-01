# Evaluation protocol (v1.0, frozen before any test run; see amendments)

This file fixes the data, splits, methods, metrics and decision rules before
the test subsets are read. Once frozen, its SHA-256 and the split manifest
hash are recorded in `configs/FROZEN.txt`. Any later change is listed in a
dated amendment section at the end, with its reason.

## 1. Question

At matched per-report false-alarm rates, how do analytic and learned
verifiers compare when they check an ADS-B position claim against the arrival
times at several GPS-synchronised receivers? How well does per-stratum
conformal calibration hold the false-alarm rate on new hours? What can an
attacker who knows the verifier still hide?

## 2. Data

- LocaRDS (Zenodo record 4739276, version 1.0), subsets 3 to 8 only.
  Subsets 1 and 2 are not used for anything.
- Receivers: only those flagged `good` (GPS-synchronised) in the subset's own
  sensor file. All receivers are a sensitivity check only.
- A report is used when it has a finite position and altitude (geometric,
  else barometric) and at least two good receivers.
- Benign label: reports of aircraft flagged `trusted`. Reports of other
  aircraft are used only to report the false-alarm rate on unverified traffic.
- Receiver sets are capped at K = 16 receivers (random drop, fixed seed);
  the number of dropped receivers is reported.

## 3. Partitions

| Use | Data |
|---|---|
| Training | subsets 3, 4, 5 |
| Clock calibration and early stopping | subset 6, aircraft group A |
| Conformal thresholds | subset 6, aircraft group B |
| Test | subsets 7 and 8, each reported on its own and pooled |

Aircraft groups in subset 6 come from SHA-256(seed | aircraft id), seed 2611,
50/50. Aircraft ids are anonymised per subset, so aircraft-disjointness
between subsets holds by construction but cannot be checked. The test
subsets are read once, after this file and the manifest are frozen.

## 4. Clock model

Reference-free and causal: tau = T + b_i. Each 5-minute block of a subset
hour uses an offset-only fit on the 15 minutes before it, over every report
with at least three good receivers, whatever the aircraft (no trust label is
used). Robust fit: 5 microsecond gate around the receiver median, then the
median. The gauge sets the median offset to zero. Receivers with fewer than
100 observations in the window are left out. The first 15 minutes of each
hour only feed the clock and are not evaluated. The same rule runs in every
partition. Attacks are injected only into evaluated blocks.

Why not one frozen clock: on development data the offsets of the same
receivers changed between days (median spread 353 ns, up to 2.0 us over 25
receivers in subsets 3-6), and one receiver group jumped by about 2 us within
subset 5. A clock fitted on another day would make benign reports look
inconsistent. The superseded single-clock fit is kept in
reports/dev/clock_subset6A_superseded.json.

## 5. Verifiers

Analytic (no training):
- B_RF: median absolute deviation of emission estimates (the score family of [SAM]).
- B1: direct TDoA against one reference receiver per report (highest training count).
- B2: chi-square GLRT with per-receiver noise scales from the clock fit.
- B2b: position GLRT (chi-square at the claim minus chi-square at the best
  altitude-fixed point).
- B3: altitude-fixed multilateration, distance of the fitted point (4+ receivers).
- B4: Huber M-estimate, robust chi-square.
- B5: Baege et al. 2023, re-implemented from the paper. It works per track,
  not per report. For each track f (one aircraft in one subset hour) and each
  receiver pair (i, j) with at least m_pair common reports and a baseline of
  at least d_pair km, it takes the sample variance of the measured minus the
  expected TDoA (their Eq. 9). A receiver k is kept if the median of its pair
  variances is at most T_sensor (their Eq. 12). A track is flagged if the
  median variance over kept pairs exceeds T_track (their Eq. 13). The paper
  gives no values for m_pair, d_pair or T_sensor; we set them on subset 6
  group A and report them. T_track comes from the conformal step at the
  track level. B5 needs no clock model, because constant offsets do not
  change a variance.

Learned (trained on subsets 3 to 5 with generated attacks):
- B6: gradient-boosted trees on report-level summaries (the analytic scores,
  receiver count, altitude, DOP).
- L1: Set Transformer (two self-attention blocks, d = 64, 4 heads, attention pooling).
- L2: DeepSets (ablation).
Five seeds per learned model.

## 6. Attacks and stress (generated the same way in every partition)

- A0 offset: real timing, claim moved horizontally by 100 m, 300 m, 1 km,
  3 km or 10 km (training draws log-uniform 30 m to 20 km).
- A1 ground spoofer: transmitter at 10 m within 300 km of the claim; only
  receivers inside radio line of sight (4/3 Earth) remain.
- A2 airborne spoofer: as A1 at 1 to 3 km altitude.
- A3 detector-aware: claim on the iso-TDoA locus of the transmitter, then a
  gradient-free search (CMA-ES) against each verifier's score, with a minimum
  distance from the true track. Test only.
- A4 benign stress: drift, integer-second jumps, or 500 m receiver position
  errors in 5% of receivers. These reports are benign and must not alert.

- A1T stationary track spoofer (track level, as in Baege et al. 2023,
  Sec. 5.2.1): one fixed transmitter at a point of the claimed track sends the
  whole track. Their simulation uses a 250 km range, 70% reception and
  100 ns Gaussian noise; we keep the real receiver sets and noise instead,
  and report this difference.

Timing noise always comes from the source report's own receiver residuals.

## 6b. Track-level comparison

A track is all reports of one aircraft in one subset hour. Per-report scores
are combined per track by their mean after a rank transform fitted on
subset 6 group B. Track-level thresholds use the same conformal step at the
track level. This part compares B5 with the per-report verifiers on equal
terms. A0 at the track level moves every report of the track by the same
offset in the same direction.

## 7. Thresholds

Per receiver-count stratum (2, 3, 4, 5-6, 7+): the split-conformal
(1 - alpha) quantile of benign scores in subset 6 group B, with the
finite-sample correction. Alpha = 0.01 and 0.001. A single global threshold
is the comparison for RQ2. All verifiers use the same procedure.

## 8. Metrics

TPR at FAR 1% and 0.1%; AUROC; AUPRC at 10% attack prevalence; realised FAR
per test subset; benign alerts per aircraft-hour; minimum detectable offset
(TPR >= 0.9 at FAR 1%); latency per report.

## 9. Statistics

95% CIs from 2,000 aircraft-cluster bootstrap resamples of the test reports.
Paired bootstrap for the difference to the best analytic verifier. Holm
correction across strata. Seed spread reported separately.

## 10. Hypotheses and how they are judged

- H1: TPR(L1) - TPR(best analytic) at FAR 1% is above zero, with the CI above
  zero, in the 3 to 5 receiver strata for offsets of 1 km or less.
- H2: per-stratum conformal keeps the realised FAR within +-0.5 percentage
  points of 1% on both test subsets; a single global threshold does not.
- H3 (restated, amendment A8): against A3 with two receivers, no verifier's
  TPR exceeds its FAR by more than the CI width. With three or more
  receivers the detectable share is reported.
- H4: with 5% corrupted receivers, the FAR rise of L1 is no larger than that of B2.

Each hypothesis is reported as supported or not supported. The paper reports
all outcomes, including those against the learned verifier.

## Amendments

All amendments below were made on development data (subsets 3-6) before
any test subset was read.

**A1 (27 Nov 2026) Causal rolling clock.** Section 4 now uses a causal
rolling offset-only clock instead of one frozen clock. Reason: receiver
offsets changed between days by a median of 353 ns (up to 2.0 us).

**A2 (27 Nov 2026) Partitions, layout v2.** Early stopping uses about 10% of
the training aircraft of subsets 3-5 (SHA-256(2611 | subset | aircraft |
earlystop) mod 10 = 0). Conformal thresholds use all of subset 6. Reason:
subset 6 has only 65 trusted aircraft. With the 50/50 split, the 7+ stratum
of group B held 825 benign reports, too few for alpha = 0.001.

**A3 (27 Nov 2026) Hybrid inputs and primary learned model.** The learned
verifiers also get four analytic scores as global inputs (log chi-square,
log Huber, log position GLRT, log MAD). DeepSets is the primary learned
verifier; the Set Transformer is reported as a second learned verifier.
Reason: on development data, hybrid DeepSets beat the best analytic test in
7 of 9 gate cells and closed the 2-receiver gap. The hybrid Set Transformer
was worse than the best analytic test in 5 cells.

**A4 (27 Nov 2026) Primary learned result.** The headline number for a
learned verifier is the mean TPR over its five seeds. Its CI comes from the
cluster bootstrap of the per-report hit rate averaged over seeds. Per-seed
results are also reported.

**A5 (27 Nov 2026) Track-level unit.** A track is one aircraft in one 120-s
window with at least 10 reports (not the whole hour). Reason: whole-hour
tracks give too few benign units on subset 6 for a 1% threshold. B5
parameters (m_pair in {5, 10}, d_pair in {0, 20, 50} km, T_sensor at the
0.8/0.9/0.95 quantile of receiver median variances) are chosen on the
early-stop partition by mean segment TPR at FAR 1% over A1T and A0 (300 m,
1 km).

**A6 (27 Nov 2026) Ablations.** Ablations are run on development data only
(early stopping and subset 6), not on the test subsets. The test subsets
are used once for the main comparison, H1-H4, A1-A4, the track level and
latency.

**A8 (27 Nov 2026) H3 restated.** H3 now reads: against A3, with two
receivers no verifier's TPR exceeds its FAR by more than the CI width (one
TDoA leaves a whole hyperbola of consistent claims). With three or more
receivers, the detectable share under A3 is reported per verifier and
stratum. Reason: on development data, with three receivers and the altitude
held fixed, the second consistent point often lies closer than d_min, so
Huber and position-GLRT still caught 54-81% (Section 10 of the TİK report).
The old H3 assumed a blind spot that the geometry does not guarantee.

**A9 (27 Nov 2026) B5r added.** B5 as published uses the sample variance.
On development data its 1% segment threshold sat in a tail made by single
timestamp artefacts (benign q99 about 1e17 ns^2), and it detected nothing.
B5r, our labelled change, uses (1.4826 MAD)^2. Both are reported. Chosen on
the early-stop partition: B5 m_pair 5, d_pair 0 km, T_sensor quantile 0.95;
B5r m_pair 10, d_pair 50 km, T_sensor quantile 0.95.

**A7 (27 Nov 2026) Score bug fixed before any test run.** The chi-square
tail returned +inf for large values and the decision step counted +inf as
"no decision". Both were fixed; all development numbers were recomputed.
