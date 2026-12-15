# Reference solution and baselines

This page is documentation only; the code is in `src/qrbench/models/`. Every model reads
the same window, time samples [100, 500) (800 features), so the comparison isolates the
discriminator. Numbers are on the **test** split; the full tables are in
[`reference_results/LEADERBOARD.md`](../reference_results/LEADERBOARD.md).

| | **mlp_ternary** (reference) | **mlp_ternary-hls** (reference, firmware) | boxcar_threshold (baseline) | matched_filter (baseline) |
|---|---|---|---|---|
| Code | `models/mlp_ternary.py` | `hw.py` (`convert_reference`, `hls_predict_logits`) | `models/classical.py` | `models/classical.py` |
| Upstream | fastmachinelearning/ml-quantum-readout `final/train.ipynb` @ `2c7efad`; Di Guglielmo et al., IEEE TQE 2025 | same repo, `final/hls4ml.ipynb` | `notebooks/MF_TH_NN_method-with-moving-window.ipynb` | this benchmark (standard method) |
| Weights | `weights/mlp_ternary.h5`, sha256 `389810c5…` (identical to upstream `final/checkpoints/qkeras_model_best.h5`) | same checkpoint, converted by hls4ml | `weights/boxcar_threshold.json` (5 numbers) | `weights/matched_filter.json` (801 numbers) |
| Input | raw ADC counts, no normalization | `ap_fixed<14,14>` (14-bit ADC integers) | mean I and mean Q over the window | raw counts |
| Architecture | QDense(4, ternary w/b) → BatchNorm → QDense(1, ternary w/b) → sigmoid | the same in fixed point: fc1 `ap_fixed<20,20>`, BN scale/bias `<18,4>`, result `<10,4>`, fc2 `<21,21>`; Strategy Resource, ReuseFactor 1, io_parallel | projection onto the mean g→e direction, then a threshold | per-feature weights w = (μ_e − μ_g)/((σ²_g + σ²_e)/2), then a threshold |
| Parameters | 3,225 (fc1 800·4+4, BN 4·4 incl. 8 non-trainable, fc2 4+1); fc1/fc2 ternary | same | 5 | 801 |
| Training labels | preparation label `y` (verified: `0528_y_train` is the only label array) | n/a | `y` | `y` |
| Training | Adam 1e-3, BCE, batch 256, ≤ 50 epochs, EarlyStopping(val_loss, patience 10, restore best), val = last 5% of the train file, seed 32. Stopped after 15 epochs (≈37 s, i9-13900K CPU). | n/a | class means over train, then the threshold that maximizes train fidelity | class moments over train, then the threshold that maximizes train fidelity |
| Decision | label = logit ≥ 0 (≡ sigmoid ≥ 0.5) | label = firmware output ≥ 0 | label = projection ≥ threshold | label = filter output ≥ threshold |
| Test fidelity | 0.95999 ± 0.00062 | 0.96022 ± 0.00062 | 0.96009 ± 0.00062 | 0.95988 ± 0.00062 |
| Inference cost (CPU) | 1.5 s / 100k shots | 7.5 s / 100k (C simulation) | 0.1 s | 0.2 s |
| Hardware (xczu49dr, 3.225 ns) | n/a | **not yet run**: the device is not installed in the local Vivado 2020.1 (docs/VALIDATION.md §6). The paper reports 32 ns latency and < 16% LUT. | n/a | n/a |

## Why the hardware entry is a separate row

The float model and the firmware are the same network but are not numerically identical.
The firmware quantizes the BatchNorm output to `ap_fixed<10,4>` and runs fc1/fc2 on
integers, and its raw output is not on the float logit's scale. Their labels differ on 121
of 100,000 test shots, all close to the decision boundary (docs/VALIDATION.md §3). The
hardware track therefore scores the firmware's own bit-accurate predictions, never the
float model's.

## The classical baselines are reference results, not auxiliary

Upstream compares NNs against "traditional methods (match filtering and thresholding)"
(upstream README, `notebooks/scan_window_location_and_size_*`). Both classical methods are
scored here with the same code, data and window, so the NN's added value can be measured. On this dataset and window they match the NN to within statistical
error (paired McNemar p = 0.46–0.63; docs/VALIDATION.md §5). There are no auxiliary
models.

## Reproducing

```bash
source scripts/env.sh
python -m qrbench.train --model mlp_ternary --seed 32 --out $QR_WEIGHTS/train   # bit-identical to weights/mlp_ternary.h5
python -m qrbench.train --model boxcar_threshold --out $QR_WEIGHTS
python -m qrbench.train --model matched_filter   --out $QR_WEIGHTS
bash scripts/run_reference.sh            # add --no-hw without Vivado
```
