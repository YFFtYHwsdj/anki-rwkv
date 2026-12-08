#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py=data/text-data/mps-env/bin/python
case "${1:-check}" in
  check) "$py" -m unittest -v scripts.text.check_core scripts.text.check_legacy ;;
  ad17) "$py" -m scripts.text.ad17_qa ;;
  ad46)
    # Use a fresh directory. Scoring reads other arms from the original panel.
    output=${2:?Usage: bash scripts/text/run.sh ad46 NEW_DIRECTORY}
    mkdir "$output"
    for fold in 2 3 4; do
      for seed in 2041 2042 2043; do
        echo "$fold R50 $seed"
      done
    done | xargs -P 9 -n 3 "$py" -W error::RuntimeWarning -m scripts.text.ad46 --output "$output"
    "$py" -m scripts.text.score_ad46 --rerun "$output"
    ;;
  score) "$py" -m unittest scripts.text.check_core.LockedBenchmarks.test_ad46_scores ;;
  ad49) "$py" -m unittest scripts.text.check_core.LockedBenchmarks.test_ad49_replay ;;
  *) echo "Expected check, ad17, ad46, score or ad49" >&2; exit 2 ;;
esac
