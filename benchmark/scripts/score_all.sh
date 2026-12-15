#!/bin/bash
# Pipeline contract, last step: write truth files, score every predictions_*.csv under
# $QR_RESULTS/<split>/ (attaching $QR_RESULTS/<split>/hw_<model>.json when present, for the
# hardware track), and build $QR_RESULTS/LEADERBOARD.md.
#
#   source scripts/env.sh && bash scripts/score_all.sh
#
# A participant's model plugs in by writing $QR_RESULTS/<split>/predictions_<name>.csv
# (sample_id,label for every sample) and re-running this script; nothing else changes.
set -euo pipefail
: "${QR_RESULTS:?source scripts/env.sh first}"
: "${QR_SPLITS:=val test}"
PY="${QR_PYTHON:-python}"

for split in $QR_SPLITS; do
    dir="$QR_RESULTS/$split"
    mkdir -p "$dir"
    "$PY" -m qrbench.truth --split "$split" --out "$dir/truth.csv"
    shopt -s nullglob
    for pred in "$dir"/predictions_*.csv; do
        name=$(basename "$pred" .csv); name=${name#predictions_}
        hw=()
        [ -f "$dir/hw_$name.json" ] && hw=(--hw "$dir/hw_$name.json")
        "$PY" -m qrbench.score --pred "$pred" --truth "$dir/truth.csv" --out "$dir/$name" \
            --title "$name on $split" "${hw[@]}"
    done
done
"$PY" -m qrbench.report --results "$QR_RESULTS" --out "$QR_RESULTS/LEADERBOARD.md" > /dev/null
echo "wrote $QR_RESULTS/LEADERBOARD.md"
