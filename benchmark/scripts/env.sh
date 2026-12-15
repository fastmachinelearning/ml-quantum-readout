# Source me:  source scripts/env.sh
# Sets the benchmark's paths (override any of them before sourcing) and, if present,
# Vivado 2020.1 for the hardware track.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export QR_REPO="$_here"
: "${QR_DATA:=$_here/work/data}"            # the four Zenodo .npy files (scripts/fetch_data.py)
: "${QR_WEIGHTS:=$_here/work/weights}"      # checkpoints + baseline parameters (scripts/fetch_weights.py)
: "${QR_RESULTS:=$_here/work/results}"      # predictions, truth, metrics, hardware reports
: "${QR_SPLITS:=val test}"                  # splits scored by scripts/score_all.sh
: "${QR_VIVADO_SETTINGS:=/data/Xilinx/2020.1/Vivado/2020.1/settings64.sh}"
export QR_DATA QR_WEIGHTS QR_RESULTS QR_SPLITS QR_VIVADO_SETTINGS
export PYTHONPATH="$_here/src${PYTHONPATH:+:$PYTHONPATH}"
export TF_CPP_MIN_LOG_LEVEL=2

if [ -f "$QR_VIVADO_SETTINGS" ]; then
    # shellcheck disable=SC1090
    source "$QR_VIVADO_SETTINGS" >/dev/null
    # site license server; override XILINXD_LICENSE_FILE before sourcing for another site
    : "${XILINXD_LICENSE_FILE:=2100@xilinx-lic}"
    export XILINXD_LICENSE_FILE LM_LICENSE_FILE="${LM_LICENSE_FILE:-$XILINXD_LICENSE_FILE}"
else
    echo "env.sh: Vivado settings not found at $QR_VIVADO_SETTINGS (hardware track 'build' unavailable)" >&2
fi
unset _here
