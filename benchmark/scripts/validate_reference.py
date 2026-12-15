#!/usr/bin/env python3
"""Reference-solution checks recorded in docs/VALIDATION.md (sections 3-5).

    source scripts/env.sh && python scripts/validate_reference.py [--train-dir $QR_WEIGHTS/train]

1. identity: the reference checkpoint loads into qrbench.models.mlp_ternary.build() and its
   sha256 matches weights/MANIFEST.json;
2. reproduction of the published number: test fidelity of the reference vs the paper's 96%;
3. float vs bit-accurate firmware: per-sample label agreement and logit differences;
4. training reproduction: test fidelity of each retrained seed in --train-dir, and the
   seed-32 history vs the upstream history shipped with the checkpoint.
Prints a JSON report.
"""

import argparse
import glob
import hashlib
import json
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qrbench import data as D  # noqa: E402
from qrbench.predict import predict_arrays  # noqa: E402
from qrbench.score import fidelity_stats  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir")
    ap.add_argument("--weights", default=os.environ.get("QR_WEIGHTS"))
    ap.add_argument("--train-dir")
    ap.add_argument("--results", default=os.environ.get("QR_RESULTS"))
    a = ap.parse_args()
    ddir = D.data_dir(a.data_dir)
    out = {}

    man = json.load(open(os.path.join(REPO, "weights", "MANIFEST.json")))
    ref = man["files"]["mlp_ternary.h5"]
    out["identity"] = {"sha256_ok": sha256(os.path.join(a.weights, "mlp_ternary.h5")) == ref["sha256"]}

    X, y = D.load_X(ddir, "test"), D.load_y(ddir, "test")
    lab_k, z_k = predict_arrays("mlp_ternary", X, a.weights)  # loads with topology check
    out["identity"]["loads_into_architecture"] = True
    out["reference_test"] = fidelity_stats(y, lab_k)

    hls_csv = os.path.join(a.results, "test", "predictions_mlp_ternary-hls.csv")
    if os.path.exists(hls_csv):
        h = pd.read_csv(hls_csv, dtype={"sample_id": str})
        assert (h["sample_id"].to_numpy() == D.sample_ids("test")).all()
        lab_h, z_h = h["label"].to_numpy(), h["score"].to_numpy()
        dis = lab_h != lab_k
        out["float_vs_firmware"] = {
            "n": int(len(dis)), "label_disagreements": int(dis.sum()),
            "disagreements_correct_firmware": int((lab_h[dis] == y[dis]).sum()),
            "disagreements_correct_float": int((lab_k[dis] == y[dis]).sum()),
            "max_abs_logit_diff": float(np.abs(z_h - z_k).max()),
            "median_abs_logit_diff": float(np.median(np.abs(z_h - z_k))),
            "median_abs_float_logit": float(np.median(np.abs(z_k))),
            "max_abs_float_logit_at_disagreement": float(np.abs(z_k[dis]).max()) if dis.any() else 0.0,
        }

    if a.train_dir:
        seeds = {}
        for ck in sorted(glob.glob(os.path.join(a.train_dir, "mlp_ternary_seed*.h5"))):
            s = int(re.search(r"seed(\d+)", ck).group(1))
            lab, _ = predict_arrays("mlp_ternary", X, a.train_dir, checkpoint=os.path.basename(ck))
            hist = json.load(open(ck.replace(".h5", "_history.json")))
            seeds[s] = {"test": fidelity_stats(y, lab), "epochs_run": hist["epochs_run"],
                        "best_val_loss": min(hist["history"]["val_loss"]),
                        "sha256": sha256(ck), "seconds": hist["seconds"]}
        fs = [v["test"]["fidelity"] for v in seeds.values()]
        out["training_reproduction"] = {"seeds": seeds, "mean_fidelity": float(np.mean(fs)),
                                        "std_fidelity": float(np.std(fs, ddof=1)) if len(fs) > 1 else None,
                                        "reference_fidelity": out["reference_test"]["fidelity"]}
        up = pickle.load(open(os.path.join(REPO, "weights", "mlp_ternary_training_history.pkl"), "rb"))
        out["upstream_history"] = {"epochs_run": len(up["loss"]), "best_val_loss": float(min(up["val_loss"])),
                                   "final_val_accuracy": float(up["val_accuracy"][-1])}
        if 32 in seeds:
            h32 = json.load(open(os.path.join(a.train_dir, "mlp_ternary_seed32_history.json")))["history"]
            n = min(len(h32["val_loss"]), len(up["val_loss"]))
            out["upstream_history"]["seed32_first_epochs_val_loss"] = [round(v, 5) for v in h32["val_loss"][:5]]
            out["upstream_history"]["upstream_first_epochs_val_loss"] = [round(float(v), 5) for v in up["val_loss"][:5]]
            out["upstream_history"]["max_abs_val_loss_diff_common_epochs"] = float(
                np.max(np.abs(np.array(h32["val_loss"][:n]) - np.array(up["val_loss"][:n]))))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
