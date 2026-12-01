#!/bin/zsh
# Reproduction, in order. Each step reads only what earlier steps wrote.
#
#   ./run_all.sh check   Download, convert, then run the test with the frozen
#                        models and thresholds shipped in configs/ and models/v2/
#                        (no training). Should match the published results.
#   ./run_all.sh full    Everything from the data: training, freeze (development
#                        data only), test, post-test analyses and figures.
#                        Training on Apple MPS is not bit-reproducible, so learned
#                        results may differ slightly from the published ones.
#
# Run it in a copy of the package. Both modes first move the published test
# results to reports/test_published/ and compare the new run with them at the
# end. The test step reads subsets 7 and 8 and refuses to run twice in one folder.
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
MODE=${1:-}
if [[ "$MODE" != check && "$MODE" != full ]]; then
  echo "usage: ./run_all.sh check|full"; exit 1
fi

# 0. Keep the published test results for the comparison at the end
if [[ -d reports/test && ! -d reports/test_published ]]; then
  mv reports/test reports/test_published
fi
if [[ -f reports/test/RUN_STARTED ]]; then
  echo "reports/test already holds a run made in this folder; move it away first"; exit 1
fi

# 1. Download LocaRDS subsets 3-8 from Zenodo record 4739276 (MD5-checked)
scripts/download_locards.sh

# 2. Convert each subset and build receiver sets (GPS-synchronised receivers)
mkdir -p data/processed data/sets
for n in 3 4 5 6 7 8; do
  $PY src/prep_locards.py --zip data/raw/locards/zips/subset_$n.zip --subset $n --out data/processed/subset_$n
  $PY -c "import sys; sys.path.insert(0,'src'); from sets import build_sets; build_sets('data/processed/subset_$n',$n,min_rx=2).save('data/sets/subset_${n}_min2.npz')"
done

if [[ "$MODE" == full ]]; then
  # 3. Development run (layout v2, hybrid inputs, five seeds) and track-level development run
  $PY scripts/run_dev.py --seeds 5 --epochs 8 --tag v2 --models deepsets,set_transformer
  $PY scripts/run_track_dev.py
  # 4. Freeze from development data only; rewrites configs/frozen/ and configs/FROZEN.txt
  $PY scripts/run_test.py --freeze
fi

# 5. Single test run on subsets 7 and 8 (checks every hash in configs/FROZEN.txt first)
$PY scripts/run_test.py --test

if [[ "$MODE" == full ]]; then
  # 6. Post-test analyses on development data only, then figures
  $PY scripts/run_ablation.py
  $PY scripts/run_combination.py
  $PY scripts/run_combination_matched.py
  $PY scripts/run_window_sensitivity.py
  $PY scripts/run_throughput.py
  $PY scripts/run_clock_check.py
  $PY scripts/make_figures.py
  $PY scripts/make_arch_figure.py
fi

# 7. Compare with the published test results
$PY scripts/compare_results.py reports/test_published/test_results.json reports/test/test_results.json
