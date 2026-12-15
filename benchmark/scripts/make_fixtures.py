#!/usr/bin/env python3
"""Regenerate tests/fixtures/ (provenance only; the committed fixtures are what tests use).

    source scripts/env.sh && python scripts/make_fixtures.py

Fixture samples are REAL traces: from the test split, 2 |g> and 2 |e> shots of every block
plus the first 8 shots where the float reference and its bit-accurate firmware disagree
(boundary cases); from val, 6 shots of the |e>-only block train-b85 and 6 of block train-b89.
Stored as int16 (the ADC counts are integers, |x| < 2**13, so this is exact).
Golden outputs: label and score of every reference model, recorded from the validated run.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qrbench import data as D  # noqa: E402
from qrbench.models import MODELS  # noqa: E402
from qrbench.predict import predict_arrays  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "fixtures")


def pick(split):
    meta = D.metadata(split)
    if split == "test":
        idx = []
        for b, d in meta.groupby("block"):
            idx += list(d.index[d.state == "g"][:2]) + list(d.index[d.state == "e"][:2])
        res = os.environ["QR_RESULTS"]
        k = pd.read_csv(f"{res}/test/predictions_mlp_ternary.csv")["label"].to_numpy()
        h = pd.read_csv(f"{res}/test/predictions_mlp_ternary-hls.csv")["label"].to_numpy()
        idx += list(np.flatnonzero(k != h)[:8])
    else:
        idx = list(meta.index[meta.block == "train-b85"][:6]) + list(meta.index[meta.block == "train-b89"][:3]) \
            + list(meta.index[(meta.block == "train-b89") & (meta.state == "e")][:3])
    return np.array(sorted(set(idx)))


def main():
    ddir = D.data_dir()
    w = os.environ["QR_WEIGHTS"]
    os.makedirs(OUT, exist_ok=True)
    for split in ("val", "test"):
        idx = pick(split)
        X = np.asarray(D.load_X(ddir, split)[idx])
        assert np.array_equal(X, np.round(X)) and np.abs(X).max() < 2 ** 15
        ids = D.sample_ids(split)[idx]
        y = D.load_y(ddir, split)[idx]
        np.savez_compressed(os.path.join(OUT, f"{split}.npz"), X=X.astype(np.int16), y=y, sample_id=ids)
        gold = {"sample_id": ids}
        for m in MODELS:
            lab, s = predict_arrays(m, X, w)
            gold[f"{m}:label"], gold[f"{m}:score"] = lab, s
        pd.DataFrame(gold).to_csv(os.path.join(OUT, f"golden_{split}.csv"), index=False)
        print(split, len(idx), "fixture samples")


if __name__ == "__main__":
    main()
