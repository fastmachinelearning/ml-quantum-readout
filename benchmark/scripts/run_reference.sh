#!/bin/bash
# Full reference run: predictions of every reference model on every scored split, the
# hardware build + report of the reference firmware (if Vivado is available), then scoring.
#
#   source scripts/env.sh && bash scripts/run_reference.sh [--no-hw]
#
# Expects $QR_WEIGHTS to hold the files of weights/MANIFEST.json (scripts/fetch_weights.py).
set -euo pipefail
: "${QR_RESULTS:?source scripts/env.sh first}"
: "${QR_SPLITS:=val test}"
PY="${QR_PYTHON:-python}"
HW=1; [ "${1:-}" = "--no-hw" ] && HW=0

for split in $QR_SPLITS; do
    for model in mlp_ternary mlp_ternary-hls boxcar_threshold matched_filter; do
        "$PY" -m qrbench.predict --model "$model" --split "$split" \
            --out "$QR_RESULTS/$split/predictions_$model.csv"
    done
done

if [ "$HW" = 1 ]; then
    command -v vivado_hls >/dev/null || { echo "vivado_hls not on PATH (see scripts/env.sh), use --no-hw" >&2; exit 1; }
    prj="$QR_RESULTS/hw/mlp_ternary-hls"
    "$PY" -m qrbench.hw build --prj "$prj"
    "$PY" -m qrbench.hw report --prj "$prj" --model mlp_ternary-hls --out "$QR_RESULTS/test/hw_mlp_ternary-hls.json"
fi

QR_PYTHON="$PY" bash "$(dirname "$0")/score_all.sh"
