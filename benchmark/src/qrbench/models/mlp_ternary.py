"""Reference solution: ternary-quantized 800 -> 4 -> 1 MLP (QKeras).

Vendored from fastmachinelearning/ml-quantum-readout ``final/train.ipynb`` and
``final/hls4ml.ipynb`` (Di Guglielmo et al., arXiv:2501.14663). Architecture, window and
training hyperparameters are unchanged:

* input: time samples [100, 500) of the trace, i.e. 800 features (I/Q interleaved),
  raw integer ADC counts, no normalization;
* fc1: QDense(4), ternary kernel and bias, no activation;
* batchnorm1: BatchNormalization;
* fc2: QDense(1), ternary kernel and bias, sigmoid (dropped for the firmware, which
  thresholds the logit at 0; sigmoid(z) >= 0.5 <=> z >= 0, so the decision is identical).
"""

from __future__ import annotations

import os

import numpy as np

WINDOW_START = 100
WINDOW_SIZE = 400
N_INPUT = 2 * WINDOW_SIZE
CHECKPOINT = "mlp_ternary.h5"   # file name inside $QR_WEIGHTS (see weights/MANIFEST.json)

# training recipe (final/train.ipynb)
SEED = 32
LEARNING_RATE = 1e-3
BATCH_SIZE = 256
EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10


def build(sigmoid: bool = True):
    """Build the architecture. Weights load with h5 topology matching, so a wrong
    architecture fails loudly."""
    import keras
    from qkeras.qlayers import QDense
    from qkeras.quantizers import ternary
    from tensorflow.keras.layers import BatchNormalization

    m = keras.models.Sequential()
    m.add(QDense(4, activation=None, name="fc1", input_shape=(N_INPUT,),
                 kernel_quantizer=ternary(), bias_quantizer=ternary()))
    m.add(BatchNormalization(name="batchnorm1"))
    m.add(QDense(1, name="fc2", activation="sigmoid" if sigmoid else None,
                 kernel_quantizer=ternary(), bias_quantizer=ternary()))
    return m


def load(weights_dir: str, sigmoid: bool = False, checkpoint: str = CHECKPOINT):
    m = build(sigmoid=sigmoid)
    m.load_weights(os.path.join(weights_dir, checkpoint))
    return m


def predict_logits(model, X_full: np.ndarray, batch_size: int = 16384) -> np.ndarray:
    """Logits for full (n, 1540) traces. The model must be built with sigmoid=False."""
    from ..data import iter_window
    out = [model.predict(xw, batch_size=batch_size, verbose=0).reshape(-1)
           for xw in iter_window(X_full, WINDOW_START, WINDOW_SIZE)]
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
