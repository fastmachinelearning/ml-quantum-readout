"""Split definitions, sample IDs and (if $QR_DATA is set) the dataset itself."""

import os

import numpy as np
import pytest

from qrbench import data as D
from qrbench.hw import _vivado_synth

HAVE_DATA = bool(os.environ.get("QR_DATA")) and os.path.exists(
    os.path.join(os.environ.get("QR_DATA", ""), "0528_y_test_0_770.npy"))


def test_splits_are_disjoint_and_cover_files():
    rows = {s: set(f"{D.SPLITS[s][0]}-{r}" for r in D.rows(s)) for s in D.SPLITS}
    assert not rows["train"] & rows["val"]
    assert len(rows["train"]) + len(rows["val"]) == 900_000 and len(rows["test"]) == 100_000


def test_sample_ids_unique_across_dataset():
    ids = np.concatenate([D.sample_ids(s) for s in D.SPLITS])
    assert len(ids) == len(set(ids)) == 1_000_000
    assert D.sample_ids("val")[0] == "train-855000" and D.sample_ids("test")[-1] == "test-099999"


def test_metadata_layout():
    m = D.metadata("test")
    assert (m.state.iloc[:5000] == "g").all() and (m.state.iloc[5000:10000] == "e").all()
    assert m.block.nunique() == 10
    v = D.metadata("val")
    assert (v[v.block == "train-b85"].state == "e").all()  # val starts mid-block, |e> half only


def test_window():
    X = np.arange(2 * 1540, dtype=float).reshape(2, 1540)
    w = D.window(X, 100, 400)
    assert w.shape == (2, 800) and w[0, 0] == 200 and w[0, -1] == 999
    with pytest.raises(ValueError):
        D.window(X, 500, 400)


@pytest.mark.skipif(not HAVE_DATA, reason="QR_DATA not set")
def test_labels_follow_block_layout():
    for s in D.SPLITS:
        y = D.load_y(os.environ["QR_DATA"], s)
        expect = (D.metadata(s).state == "e").to_numpy().astype(np.int8)
        np.testing.assert_array_equal(y, expect)


def test_vivado_report_parser(tmp_path):
    rpt = tmp_path / "vivado_synth.rpt"
    rpt.write_text("""1. CLB Logic
------------
+----------------------------+------+-------+-----------+-------+
|          Site Type         | Used | Fixed | Available | Util% |
+----------------------------+------+-------+-----------+-------+
| CLB LUTs*                  | 1234 |     0 |    425280 |  0.29 |
| CLB Registers              |  567 |     0 |    850560 |  0.07 |
2. BLOCKRAM
-----------
| Block RAM Tile    |    0 |     0 |      1080 |  0.00 |
| URAM              |    0 |     0 |        80 |  0.00 |
3. ARITHMETIC
-------------
| DSPs           |    4 |     0 |      4272 |  0.09 |
""")
    assert _vivado_synth(str(rpt)) == {"LUT": 1234, "FF": 567, "BRAM_36K_tiles": 0, "URAM": 0, "DSP": 4}
