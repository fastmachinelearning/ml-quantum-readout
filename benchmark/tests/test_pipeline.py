"""Golden-output test: real fixture traces -> every reference model -> recorded goldens.

The portable form of the per-sample checks in docs/VALIDATION.md. Run it on every new
machine before a full run:

    source scripts/env.sh && python -m pytest tests -q

Needs the reference weights in $QR_WEIGHTS (scripts/fetch_weights.py); skipped otherwise.
mlp_ternary-hls needs hls4ml + a C++ compiler (not Vivado); skipped if hls4ml is missing.

Tolerances: labels must match exactly for every model. Scores: the bit-accurate firmware
and the float64 baselines are deterministic (exact / 1e-9); the float32 Keras logits get
rtol 1e-5, atol 1e-5. The goldens were recorded on an x86-64 CPU (Intel, AVX2/AVX-VNNI,
TF 2.11.1 oneDNN); measured spread across hardware is not yet available, so widen RTOL_KERAS
only with a recorded measurement in docs/VALIDATION.md.
"""

import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

from qrbench.models import MODELS

HERE = os.path.dirname(__file__)
FIX = os.path.join(HERE, "fixtures")
WEIGHTS = os.environ.get("QR_WEIGHTS", os.path.join(HERE, "..", "weights"))
HAVE_WEIGHTS = all(os.path.exists(os.path.join(WEIGHTS, f))
                   for f in ("mlp_ternary.h5", "boxcar_threshold.json", "matched_filter.json"))
HAVE_HLS4ML = importlib.util.find_spec("hls4ml") is not None
TOL = {"mlp_ternary": (1e-5, 1e-5), "mlp_ternary-hls": (0, 0),
       "boxcar_threshold": (1e-9, 1e-12), "matched_filter": (1e-9, 1e-9)}


def load(split):
    z = np.load(os.path.join(FIX, f"{split}.npz"))
    gold = pd.read_csv(os.path.join(FIX, f"golden_{split}.csv"), dtype={"sample_id": str})
    assert list(z["sample_id"]) == list(gold["sample_id"])
    return z["X"].astype(np.float64), z["y"], gold


@pytest.mark.skipif(not HAVE_WEIGHTS, reason=f"reference weights not in {WEIGHTS}")
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("split", ["val", "test"])
def test_matches_golden(model, split):
    if model.endswith("-hls") and not HAVE_HLS4ML:
        pytest.skip("hls4ml not installed")
    from qrbench.predict import predict_arrays
    X, _, gold = load(split)
    label, score = predict_arrays(model, X, WEIGHTS)
    np.testing.assert_array_equal(label, gold[f"{model}:label"].to_numpy())
    rtol, atol = TOL[model]
    np.testing.assert_allclose(score, gold[f"{model}:score"].to_numpy(), rtol=rtol, atol=atol)


def test_fixture_traces_are_valid():
    for split in ("val", "test"):
        X, y, _ = load(split)
        assert X.shape[1] == 1540 and set(np.unique(y)) <= {0, 1}


def test_firmware_disagreement_cases_present():
    """The test fixtures include float-vs-firmware boundary cases, so a firmware change shows up."""
    _, _, gold = load("test")
    assert (gold["mlp_ternary:label"] != gold["mlp_ternary-hls:label"]).sum() >= 4
