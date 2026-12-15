"""Score one predictions file against the truth file.

    python -m qrbench.score --pred $QR_RESULTS/test/predictions_mlp_ternary.csv \
        --truth $QR_RESULTS/test/truth.csv --out $QR_RESULTS/test/mlp_ternary [--hw hw_<model>.json]

Metrics (README section 3). With P(a|b) the fraction of shots prepared in |b> assigned to a:

  fidelity             F   = 1 - [P(e|g) + P(g|e)] / 2 = [P(g|g) + P(e|e)] / 2     (PRIMARY)
                           single-shot assignment fidelity; equals accuracy on a 50/50 split
  fidelity_se              binomial standard error of F: 0.5 * sqrt(pgg(1-pgg)/n_g + pee(1-pee)/n_e)
  p_gg, p_ee               per-state assignment probabilities P(g|g), P(e|e)
  separation_fidelity  F_s = 1 - P(e|g) - P(g|e) = 2F - 1  (reported for comparison with
                           papers that use this convention; never ranked)
  min_block_fidelity       min of F over acquisition blocks (stability across runs)
  accuracy                 plain accuracy (differs from F when classes are unbalanced, e.g. val)

Every scored sample must have exactly one prediction with label 0 or 1; anything else is an
error (no silent skipping). If --hw is given (the hardware JSON from ``qrbench.hw report``),
it is copied into metrics.json so the leaderboard can rank fidelity against latency/resources.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

from .data import GROUP_COLUMN


class ScoreError(ValueError):
    pass


def fidelity_stats(y: np.ndarray, yhat: np.ndarray) -> dict:
    y = np.asarray(y).astype(int)
    yhat = np.asarray(yhat).astype(int)
    n_g, n_e = int((y == 0).sum()), int((y == 1).sum())
    p_gg = float((yhat[y == 0] == 0).mean()) if n_g else math.nan
    p_ee = float((yhat[y == 1] == 1).mean()) if n_e else math.nan
    f = 0.5 * (p_gg + p_ee)
    se = 0.5 * math.sqrt(p_gg * (1 - p_gg) / n_g + p_ee * (1 - p_ee) / n_e) if n_g and n_e else math.nan
    return {"fidelity": f, "fidelity_se": se, "p_gg": p_gg, "p_ee": p_ee,
            "separation_fidelity": 2 * f - 1, "accuracy": float((y == yhat).mean()) if len(y) else math.nan,
            "n_g": n_g, "n_e": n_e}


def validate(truth: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Join on sample_id; raise ScoreError on any invalid prediction for a scored sample."""
    for c in ("sample_id", "label"):
        if c not in pred.columns:
            raise ScoreError(f"predictions lack column {c!r}")
    if pred["sample_id"].duplicated().any():
        raise ScoreError("duplicate sample_id in predictions")
    j = truth.merge(pred[["sample_id", "label"]].rename(columns={"label": "pred"}), on="sample_id", how="left")
    missing = j["pred"].isna()
    if missing.any():
        raise ScoreError(f"no prediction for {int(missing.sum())} of {len(j)} scored samples "
                         f"(e.g. {list(j.loc[missing, 'sample_id'][:3])})")
    vals = pd.to_numeric(j["pred"], errors="coerce")
    if vals.isna().any() or not vals.isin([0, 1]).all():
        raise ScoreError("labels must be 0 or 1")
    j["pred"] = vals.astype(int)
    return j


def score(truth: pd.DataFrame, pred: pd.DataFrame) -> dict:
    j = validate(truth, pred)
    extra = int((~pred["sample_id"].isin(truth["sample_id"])).sum())
    res = {"coverage": {"n_truth": len(truth), "n_scored": len(j), "n_truth_without_prediction": 0,
                        "n_predictions_without_truth": extra},
           "groups": {"all": fidelity_stats(j["label"], j["pred"])}}
    if GROUP_COLUMN in j.columns:
        for g, d in j.groupby(GROUP_COLUMN, sort=True):
            res["groups"][g] = fidelity_stats(d["label"], d["pred"])
        # only blocks containing both states have a fidelity (val holds the |e> half of block train-b85)
        blocks = [v["fidelity"] for k, v in res["groups"].items() if k != "all" and v["n_g"] and v["n_e"]]
        res["groups"]["all"]["min_block_fidelity"] = min(blocks) if blocks else math.nan
    return res


def write(res: dict, out: str, title: str) -> None:
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    a, c = res["groups"]["all"], res["coverage"]
    lines = [f"# {title}", "",
             f"Coverage: {c['n_scored']}/{c['n_truth']} scored, "
             f"{c['n_predictions_without_truth']} predictions without truth.", "",
             "| group | n_g | n_e | fidelity | ± se | P(g|g) | P(e|e) | separation F_s | accuracy |",
             "|---|---|---|---|---|---|---|---|---|"]
    f5 = lambda v: "N/A" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.5f}"
    for g, m in res["groups"].items():
        lines.append(f"| {g} | {m['n_g']} | {m['n_e']} | {f5(m['fidelity'])} | {f5(m['fidelity_se'])} | "
                     f"{f5(m['p_gg'])} | {f5(m['p_ee'])} | {f5(m['separation_fidelity'])} | {f5(m['accuracy'])} |")
    if "min_block_fidelity" in a:
        lines += ["", f"Minimum per-block fidelity: {a['min_block_fidelity']:.5f}"]
    hw = res.get("hardware")
    if hw:
        lines += ["", "## Hardware (hls4ml Vivado backend, Vivado 2020.1, xczu49dr @ 3.225 ns)", "",
                  f"valid: {hw['valid']} ({', '.join(k for k, v in hw['checks'].items() if not v) or 'all checks pass'})",
                  f"latency: {hw['latency_cycles']} cycles = {hw['latency_ns']} ns; II: {hw['ii_cycles']} cycles",
                  f"resources (post-synthesis): {hw['resources']}",
                  f"utilization %: { {k: round(v, 3) for k, v in hw['utilization_pct'].items()} }"]
    with open(os.path.join(out, "METRICS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    _plot(res, os.path.join(out, "assignment_matrix.png"), title)


def _plot(res: dict, path: str, title: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    a = res["groups"]["all"]
    m = np.array([[a["p_gg"], 1 - a["p_ee"]], [1 - a["p_gg"], a["p_ee"]]])  # rows: assigned, cols: prepared
    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=150)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for k in range(2):
            ax.text(k, i, f"{m[i, k]:.4f}", ha="center", va="center", color="white" if m[i, k] > 0.5 else "black")
    ax.set_xticks([0, 1], ["|g>", "|e>"]), ax.set_yticks([0, 1], ["g", "e"])
    ax.set_xlabel("prepared"), ax.set_ylabel("assigned")
    ax.set_title(f"{title}\nF = {a['fidelity']:.4f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--hw", help="hardware JSON (qrbench.hw report) for this entry")
    a = p.parse_args(argv)
    truth = pd.read_csv(a.truth, dtype={"sample_id": str})
    pred = pd.read_csv(a.pred, dtype={"sample_id": str})
    res = score(truth, pred)
    if a.hw:
        with open(a.hw) as f:
            res["hardware"] = json.load(f)
    write(res, a.out, a.title or os.path.basename(a.out))
    m = res["groups"]["all"]
    print(f"{a.title}: F={m['fidelity']:.5f}±{m['fidelity_se']:.5f} Pgg={m['p_gg']:.5f} Pee={m['p_ee']:.5f}")


if __name__ == "__main__":
    main()
