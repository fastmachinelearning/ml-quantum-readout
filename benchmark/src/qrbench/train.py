"""Train the reference MLP or fit a classical baseline. Uses train (+ val for early stopping) only.

    python -m qrbench.train --model mlp_ternary --seed 32 --out $QR_WEIGHTS/train
    python -m qrbench.train --model boxcar_threshold --out $QR_WEIGHTS
    python -m qrbench.train --model matched_filter   --out $QR_WEIGHTS

mlp_ternary reproduces upstream ``final/train.ipynb`` exactly: keras.utils.set_random_seed(seed)
before building the model, Adam(1e-3), binary cross-entropy on the sigmoid output, batch 256,
up to 50 epochs, EarlyStopping(val_loss, patience 10, restore_best_weights), and Keras
``validation_split=0.05`` on the 900,000-row train file, which is precisely this benchmark's
train (first 855,000 rows) / val (last 45,000 rows) split. Writes
``mlp_ternary_seed<seed>.h5`` and ``mlp_ternary_seed<seed>_history.json``.

Seed policy (docs/VALIDATION.md section 4): the reference checkpoint corresponds to seed 32;
training reproduction is checked over seeds 32, 1, 2 against the reference test fidelity.
The baselines are deterministic closed-form fits (no seed).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import data as D


def train_mlp(ddir: str, seed: int, out: str, epochs: int | None = None) -> str:
    import keras
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.losses import BinaryCrossentropy
    from tensorflow.keras.optimizers import Adam

    from .models import mlp_ternary as M

    src, _, _ = D.SPLITS["train"]
    assert D.SPLITS["val"] == (src, 855_000, 900_000), "val must be the last 5% of the train file"
    Xall = np.load(os.path.join(ddir, "0528_X_train_0_770.npy"), mmap_mode="r")
    yall = np.load(os.path.join(ddir, "0528_y_train_0_770.npy"))
    X = np.concatenate(list(D.iter_window(Xall, M.WINDOW_START, M.WINDOW_SIZE)))  # (900000, 800) float32, exact

    keras.utils.set_random_seed(seed)
    model = M.build(sigmoid=True)
    model.compile(optimizer=Adam(learning_rate=M.LEARNING_RATE), loss=BinaryCrossentropy(from_logits=False),
                  metrics=["accuracy"])
    t0 = time.perf_counter()
    hist = model.fit(X, yall, batch_size=M.BATCH_SIZE, epochs=epochs or M.EPOCHS, validation_split=0.05,
                     shuffle=True, verbose=2,
                     callbacks=[EarlyStopping(monitor="val_loss", patience=M.EARLY_STOPPING_PATIENCE,
                                              restore_best_weights=True)])
    os.makedirs(out, exist_ok=True)
    ckpt = os.path.join(out, f"mlp_ternary_seed{seed}.h5")
    model.save_weights(ckpt)
    with open(os.path.join(out, f"mlp_ternary_seed{seed}_history.json"), "w") as f:
        json.dump({"seed": seed, "seconds": time.perf_counter() - t0, "epochs_run": len(hist.history["loss"]),
                   "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()}}, f, indent=1)
    return ckpt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=["mlp_ternary", "boxcar_threshold", "matched_filter"])
    p.add_argument("--data-dir")
    p.add_argument("--seed", type=int, default=32)
    p.add_argument("--epochs", type=int, help="override (smoke tests only)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    ddir = D.data_dir(a.data_dir)
    if a.model == "mlp_ternary":
        print("wrote", train_mlp(ddir, a.seed, a.out, a.epochs))
        return
    from .models import classical
    params = classical.fit(a.model, D.load_X(ddir, "train"), D.load_y(ddir, "train"))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.model}.json")
    with open(path, "w") as f:
        json.dump(params, f)
    print(f"wrote {path} (threshold={params['threshold']:.6g}, train fidelity={params['train_fidelity']:.5f})")


if __name__ == "__main__":
    main()
