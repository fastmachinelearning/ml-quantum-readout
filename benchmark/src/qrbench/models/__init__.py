"""Model registry. Every model maps a (n, 1540) trace array to (label, score):
label in {0, 1} (1 = excited), score a real number with label = (score >= threshold)."""

REFERENCE = ("mlp_ternary", "mlp_ternary-hls")  # the reference solution (float Keras, bit-accurate firmware)
BASELINES = ("boxcar_threshold", "matched_filter")  # classical baselines, also reference results
MODELS = REFERENCE + BASELINES
