"""Write a model's predictions for every sample of a split.

    python -m qrbench.predict --model mlp_ternary     --split test --out $QR_RESULTS/test/predictions_mlp_ternary.csv
    python -m qrbench.predict --model mlp_ternary-hls --split test --out $QR_RESULTS/test/predictions_mlp_ternary-hls.csv

Models (qrbench.models):
  mlp_ternary        reference solution, QKeras float inference
  mlp_ternary-hls    the same network as hls4ml bit-accurate firmware (C simulation of the
                     fixed-point design; needs a C++ compiler, not Vivado). Hardware-track entry.
  boxcar_threshold   classical baseline: boxcar-integrated IQ + threshold
  matched_filter     classical baseline: time-resolved matched filter + threshold

Output CSV columns: sample_id, label (0 = |g>, 1 = |e>), score (real; label = score >= 0).
Only sample_id and label are scored. A participant's model plugs in by writing the same
file; nothing else changes.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from . import data as D


def predict_arrays(model: str, X, weights_dir: str, hls_prj: str | None = None,
                   checkpoint: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(label, score) for a (n, 1540) trace array. ``checkpoint`` (mlp models) overrides the
    reference checkpoint file name inside ``weights_dir``, e.g. a retrained seed."""
    if model == "mlp_ternary":
        from .models import mlp_ternary
        kw = {"checkpoint": checkpoint} if checkpoint else {}
        z = mlp_ternary.predict_logits(mlp_ternary.load(weights_dir, sigmoid=False, **kw), X)
    elif model == "mlp_ternary-hls":
        import tempfile
        from . import hw
        prj = hls_prj or tempfile.mkdtemp(prefix="qrbench_hls_")
        z = hw.hls_predict_logits(hw.convert_reference(weights_dir, prj, checkpoint), X)
    elif model in ("boxcar_threshold", "matched_filter"):
        from .models import classical
        return classical.predict(model, classical.load(weights_dir, model), X)
    else:
        raise SystemExit(f"unknown model {model!r}")
    z = np.asarray(z, dtype=np.float64)
    return (z >= 0).astype(np.int8), z


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--split", required=True, choices=list(D.SPLITS))
    p.add_argument("--data-dir")
    p.add_argument("--weights", default=os.environ.get("QR_WEIGHTS"))
    p.add_argument("--hls-prj", help="(mlp_ternary-hls) where to write the hls4ml project")
    p.add_argument("--checkpoint", help="(mlp models) checkpoint file in --weights instead of the reference")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    X = D.load_X(D.data_dir(a.data_dir), a.split)
    t0 = time.perf_counter()
    label, score = predict_arrays(a.model, X, a.weights, a.hls_prj, a.checkpoint)
    dt = time.perf_counter() - t0
    if len(label) != len(X):
        raise SystemExit(f"{a.model}: {len(label)} predictions for {len(X)} samples")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame({"sample_id": D.sample_ids(a.split), "label": label, "score": score}).to_csv(a.out, index=False)
    print(f"{a.model}/{a.split}: {len(label)} predictions in {dt:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
