"""The single truth function, and a CLI that writes it to a file.

    python -m qrbench.truth --split test --out $QR_RESULTS/test/truth.csv

Ground truth is the state the qubit was *prepared* in (0 = |g>, 1 = |e>). Every sample has
it, so every sample of the split is scored (no exclusions). Columns: sample_id, label,
block (acquisition block, the per-group key).
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from . import data as D


def truth_frame(data_dir: str, split: str) -> pd.DataFrame:
    meta = D.metadata(split)
    tf = pd.DataFrame({"sample_id": meta["sample_id"], "label": D.load_y(data_dir, split),
                       D.GROUP_COLUMN: meta[D.GROUP_COLUMN]})
    if not tf["sample_id"].is_unique:
        raise AssertionError("sample_id not unique")
    return tf


def scored_ids(data_dir: str, split: str) -> pd.Series:
    return truth_frame(data_dir, split)["sample_id"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", required=True, choices=list(D.SPLITS))
    p.add_argument("--data-dir")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    tf = truth_frame(D.data_dir(a.data_dir), a.split)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tf.to_csv(a.out, index=False)
    print(f"{a.split}: {len(tf)} truth rows -> {a.out}")


if __name__ == "__main__":
    main()
