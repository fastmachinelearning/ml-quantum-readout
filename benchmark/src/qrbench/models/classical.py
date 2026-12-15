"""Classical readout baselines (no neural network), fitted on the train split only.

Both use the same readout window as the reference MLP (time samples [100, 500)) so the
comparison isolates the discriminator, not the window. Parameters are a few numbers,
written by ``python -m qrbench.train --model <name>`` to ``$QR_WEIGHTS/<name>.json``.

boxcar_threshold
    The standard method the upstream paper compares against
    (``notebooks/MF_TH_NN_method-with-moving-window.ipynb``): average I and Q over the
    window (boxcar integration), project the averaged point onto the line from the mean
    |g> point to the mean |e> point, and threshold the projection. The threshold maximises
    assignment fidelity on the train split.

matched_filter
    A time-resolved linear filter: score = sum_t w_I(t) I(t) + w_Q(t) Q(t) with
    w = (mu_e - mu_g) / (var_g + var_e) / 2 per feature (diagonal-covariance Fisher /
    matched filter), threshold maximising train fidelity. Weights the parts of the
    trace where the states separate most, which boxcar integration cannot.
"""

from __future__ import annotations

import json
import os

import numpy as np

from ..data import iter_window

WINDOW_START = 100
WINDOW_SIZE = 400


def _best_threshold(s_g: np.ndarray, s_e: np.ndarray) -> tuple[float, float]:
    """Threshold t maximising (P(s<t | g) + P(s>=t | e)) / 2, scanned over all distinct scores."""
    s = np.concatenate([s_g, s_e])
    is_e = np.concatenate([np.zeros(len(s_g), bool), np.ones(len(s_e), bool)])
    order = np.argsort(s, kind="stable")
    s, is_e = s[order], is_e[order]
    # threshold placed before index k: g correct = #g in [0,k), e correct = #e in [k,n)
    g_below = np.concatenate([[0], np.cumsum(~is_e)])
    e_at_or_above = len(s_e) - np.concatenate([[0], np.cumsum(is_e)])
    fid = 0.5 * (g_below / len(s_g) + e_at_or_above / len(s_e))
    # only cut between distinct values
    valid = np.ones(len(s) + 1, bool)
    valid[1:-1] = s[1:] != s[:-1]
    k = int(np.argmax(np.where(valid, fid, -1)))
    t = s[0] - 1.0 if k == 0 else (s[-1] + 1.0 if k == len(s) else 0.5 * (s[k - 1] + s[k]))
    return float(t), float(fid[k])


def _class_moments(X, y):
    """Per-feature mean and variance for each class, streamed over the window."""
    n = {0: 0, 1: 0}
    s1 = {0: 0.0, 1: 0.0}
    s2 = {0: 0.0, 1: 0.0}
    i = 0
    for xw in iter_window(X, WINDOW_START, WINDOW_SIZE):
        yy = y[i:i + len(xw)]
        i += len(xw)
        for c in (0, 1):
            xc = xw[yy == c].astype(np.float64)
            n[c] += len(xc)
            s1[c] = s1[c] + xc.sum(0)
            s2[c] = s2[c] + (xc ** 2).sum(0)
    mu = {c: s1[c] / n[c] for c in (0, 1)}
    var = {c: s2[c] / n[c] - mu[c] ** 2 for c in (0, 1)}
    return mu, var


def _boxcar(xw: np.ndarray) -> np.ndarray:
    """(n, 2) mean I, mean Q over the window."""
    return np.stack([xw[:, 0::2].mean(1), xw[:, 1::2].mean(1)], 1).astype(np.float64)


def score_raw(name: str, params: dict, X) -> np.ndarray:
    out = []
    for xw in iter_window(X, WINDOW_START, WINDOW_SIZE):
        if name == "boxcar_threshold":
            iq = _boxcar(xw)
            out.append((iq - params["mu_g"]) @ np.asarray(params["direction"]))
        elif name == "matched_filter":
            out.append(xw.astype(np.float64) @ np.asarray(params["weights"]))
        else:
            raise KeyError(name)
    return np.concatenate(out) if out else np.zeros(0)


def fit(name: str, X, y) -> dict:
    mu, var = _class_moments(X, y)
    if name == "boxcar_threshold":
        mu_g = np.array([mu[0][0::2].mean(), mu[0][1::2].mean()])
        mu_e = np.array([mu[1][0::2].mean(), mu[1][1::2].mean()])
        params = {"mu_g": mu_g.tolist(), "direction": ((mu_e - mu_g) / np.sum((mu_e - mu_g) ** 2)).tolist()}
    elif name == "matched_filter":
        w = (mu[1] - mu[0]) / (0.5 * (var[0] + var[1]))
        params = {"weights": w.tolist()}
    else:
        raise KeyError(name)
    s = score_raw(name, params, X)
    t, f = _best_threshold(s[y == 0], s[y == 1])
    params.update({"threshold": t, "train_fidelity": f, "window": [WINDOW_START, WINDOW_SIZE]})
    return params


def load(weights_dir: str, name: str) -> dict:
    with open(os.path.join(weights_dir, f"{name}.json")) as f:
        return json.load(f)


def predict(name: str, params: dict, X) -> tuple[np.ndarray, np.ndarray]:
    """(label, score) with score = projection - threshold, label = score >= 0."""
    s = score_raw(name, params, X) - params["threshold"]
    return (s >= 0).astype(np.int8), s
