"""Dataset access, canonical splits, sample IDs and ground truth.

The dataset is Zenodo record 10.5281/zenodo.14427490 (CC-BY-4.0): four .npy files of raw
ADC samples recorded on a QICK ZCU216 RFSoC reading out one transmon qubit. See
data/SCHEMA.md for the full field-by-field description; the facts the code relies on are:

* ``0528_X_<file>_0_770.npy``: float64, shape (n, 1540). Each row is one single-shot
  readout trace of 770 time samples with I and Q interleaved: column 2t is I(t), column
  2t+1 is Q(t). Values are integer ADC counts (|x| < 2**13), so float32/int16 are exact.
* ``0528_y_<file>_0_770.npy``: float64, shape (n,). 0 = qubit prepared in |g>, 1 = |e>.
  This preparation label is the ground truth.
* Row order is (block, state, shot): blocks of 10,000 rows, 5,000 |g> shots followed by
  5,000 |e> shots. The train file has 90 blocks, the test file 10.

Canonical splits (row ranges of the Zenodo files, non-overlapping, verified to share no
identical trace; docs/VALIDATION.md section 1):

    train  train file rows      0 .. 854,999   855,000 shots
    val    train file rows 855,000 .. 899,999   45,000 shots (the last 5%, = upstream Keras
                                                 validation_split=0.05; 20,000 g / 25,000 e)
    test   test file  rows      0 ..  99,999   100,000 shots (10 held-out blocks, 50/50)

sample_id = "<file>-<row:06d>", the row index in the Zenodo file (e.g. "test-000042",
"train-855000"). It is unique across the whole dataset.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

ZENODO_RECORD = "14427490"
ZENODO_DOI = "10.5281/zenodo.14427490"
FILES = {  # Zenodo file name -> md5 published by Zenodo (verified 2026-12-05)
    "0528_X_train_0_770.npy": "44a2e9d9d28284f257e18578ac6c3af4",
    "0528_y_train_0_770.npy": "6e88a8afc3c75d45942f12a1350250eb",
    "0528_X_test_0_770.npy": "1616ed987b5bbb279cbe25d23f0e4b09",
    "0528_y_test_0_770.npy": "74f5f7ddd92fa414ef518ee7dba4f1b6",
}

N_TIME = 770                 # time samples per trace
N_FEATURES = 2 * N_TIME      # I/Q interleaved
SHOTS_PER_STATE = 5000
BLOCK = 2 * SHOTS_PER_STATE  # rows per acquisition block

# split -> (source file, first row, end row)
SPLITS = {
    "train": ("train", 0, 855_000),
    "val": ("train", 855_000, 900_000),
    "test": ("test", 0, 100_000),
}
OUTPUT_COLUMNS = ("label",)  # every prediction file: sample_id + label (0 = g, 1 = e)
GROUP_COLUMN = "block"       # per-group metrics: one group per acquisition block


def data_dir(path: str | None = None) -> str:
    d = path or os.environ.get("QR_DATA")
    if not d:
        raise SystemExit("set QR_DATA (or pass --data-dir) to the directory holding the Zenodo .npy files")
    return d


def _file(kind: str, src: str) -> str:
    return f"0528_{kind}_{src}_0_770.npy"


def load_X(ddir: str, split: str) -> np.ndarray:
    """Memory-mapped (rows, 1540) float64 view of the split's traces (no copy)."""
    src, lo, hi = SPLITS[split]
    X = np.load(os.path.join(ddir, _file("X", src)), mmap_mode="r")
    if X.shape[1] != N_FEATURES:
        raise ValueError(f"unexpected trace length {X.shape[1]}")
    return X[lo:hi]


def load_y(ddir: str, split: str) -> np.ndarray:
    src, lo, hi = SPLITS[split]
    y = np.load(os.path.join(ddir, _file("y", src)))[lo:hi]
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels outside {0, 1}")
    return y.astype(np.int8)


def rows(split: str) -> np.ndarray:
    _, lo, hi = SPLITS[split]
    return np.arange(lo, hi)


def sample_ids(split: str) -> np.ndarray:
    src = SPLITS[split][0]
    return np.array([f"{src}-{r:06d}" for r in rows(split)])


def metadata(split: str) -> pd.DataFrame:
    """sample_id, block (acquisition block within its file), state, shot. Derived from row order."""
    src = SPLITS[split][0]
    r = rows(split)
    return pd.DataFrame({
        "sample_id": sample_ids(split),
        "block": [f"{src}-b{b:02d}" for b in r // BLOCK],
        "state": np.where((r % BLOCK) < SHOTS_PER_STATE, "g", "e"),
        "shot": r % SHOTS_PER_STATE,
    })


def window(X: np.ndarray, start: int, size: int, dtype=np.float32) -> np.ndarray:
    """Traces restricted to time samples [start, start+size): 2*size features, I/Q interleaved."""
    if start < 0 or size <= 0 or start + size > N_TIME:
        raise ValueError(f"window [{start}, {start + size}) outside [0, {N_TIME})")
    return np.ascontiguousarray(X[:, 2 * start: 2 * (start + size)], dtype=dtype)


def iter_window(X: np.ndarray, start: int, size: int, chunk: int = 50_000):
    """Yield float32 windowed chunks of a (memory-mapped) trace array."""
    for i in range(0, len(X), chunk):
        yield window(X[i:i + chunk], start, size)
