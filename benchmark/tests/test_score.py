"""Edge cases of the benchmark's metrics and of prediction validation."""

import math

import numpy as np
import pandas as pd
import pytest

from qrbench.score import ScoreError, fidelity_stats, score


def truth(labels, blocks=None):
    n = len(labels)
    return pd.DataFrame({"sample_id": [f"s{i}" for i in range(n)], "label": labels,
                         "block": blocks or ["b0"] * n})


def pred(labels, ids=None):
    return pd.DataFrame({"sample_id": ids or [f"s{i}" for i in range(len(labels))], "label": labels})


def test_fidelity_definition():
    y = np.array([0] * 4 + [1] * 6)
    yhat = np.array([0, 0, 0, 1] + [1, 1, 1, 0, 0, 1])  # P(g|g)=3/4, P(e|e)=4/6
    m = fidelity_stats(y, yhat)
    assert m["p_gg"] == pytest.approx(0.75) and m["p_ee"] == pytest.approx(4 / 6)
    assert m["fidelity"] == pytest.approx(0.5 * (0.75 + 4 / 6))
    assert m["separation_fidelity"] == pytest.approx(0.75 + 4 / 6 - 1)
    assert m["accuracy"] == pytest.approx(0.7)  # differs from F: unbalanced classes
    se = 0.5 * math.sqrt(0.75 * 0.25 / 4 + (4 / 6) * (2 / 6) / 6)
    assert m["fidelity_se"] == pytest.approx(se)


def test_fidelity_matches_sklearn_balanced_accuracy():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    yhat = np.where(rng.random(5000) < 0.9, y, 1 - y)
    assert fidelity_stats(y, yhat)["fidelity"] == pytest.approx(sk.balanced_accuracy_score(y, yhat), abs=1e-12)


def test_perfect_and_inverted():
    y = np.array([0, 0, 1, 1])
    assert fidelity_stats(y, y)["fidelity"] == 1.0
    assert fidelity_stats(y, 1 - y)["fidelity"] == 0.0
    assert fidelity_stats(y, 1 - y)["separation_fidelity"] == -1.0
    assert fidelity_stats(y, np.ones(4, int))["fidelity"] == 0.5  # constant guess is 0.5, not 0


def test_single_state_block_has_no_fidelity_and_is_skipped_in_min():
    t = truth([0, 1, 1, 1], blocks=["a", "a", "b", "b"])
    r = score(t, pred([0, 1, 1, 0]))
    assert math.isnan(r["groups"]["b"]["fidelity"])  # no |g> shots in block b
    assert r["groups"]["all"]["min_block_fidelity"] == 1.0  # only block a counts


def test_missing_prediction_is_an_error():
    with pytest.raises(ScoreError, match="no prediction"):
        score(truth([0, 1, 1]), pred([0, 1]))


@pytest.mark.parametrize("bad", [[0, 2, 1], [0, 0.5, 1], [0, None, 1], [0, "e", 1]])
def test_invalid_labels_are_errors(bad):
    with pytest.raises(ScoreError):
        score(truth([0, 1, 1]), pred(bad))


def test_duplicate_ids_are_errors():
    with pytest.raises(ScoreError, match="duplicate"):
        score(truth([0, 1]), pred([0, 1, 1], ids=["s0", "s1", "s1"]))


def test_extra_predictions_are_counted_not_scored():
    r = score(truth([0, 1]), pred([0, 1, 1], ids=["s0", "s1", "zzz"]))
    assert r["coverage"] == {"n_truth": 2, "n_scored": 2, "n_truth_without_prediction": 0,
                             "n_predictions_without_truth": 1}
    assert r["groups"]["all"]["fidelity"] == 1.0
