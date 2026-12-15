# Validation record

Every check here was run on 2026-12-05 by the benchmark maintainers. Setup unless stated
otherwise:

- **Host:** Intel i9-13900K (CPU only), AlmaLinux 9.4, gcc 11.4.1.
- **Software:** Python 3.10.14, TF 2.11.1, QKeras 0.9.0, hls4ml `jicampos/hls4ml@fdd9304`
  (pins in `requirements.txt`).
- **Raw output:** `reference_results/validate_reference.json`
  (`scripts/validate_reference.py --train-dir $QR_WEIGHTS/train`).

## 1. Dataset integrity and splits

- **Files match Zenodo.** All four local files (`/data/jcampos/xdr/ml-quantum-readout/data`,
  the copy the paper used) have exactly the md5 sums Zenodo publishes for record 14427490.
  `scripts/fetch_data.py` repeats this check on every download.
- **Array md5s match upstream.** The test arrays pass the in-memory md5 checks hard-coded
  in upstream `final/train.ipynb`: X_test `b7d85f42…`, y_test `8c9cce18…`. The train
  arrays' in-memory md5 was not recomputed; their file md5 matches Zenodo.
- **Label layout.** `y` follows (block, state, shot) exactly: 10,000-row blocks of 5,000 g
  then 5,000 e (90 train blocks, 10 test blocks). This is checked in
  `tests/test_data.py::test_labels_follow_block_layout`.
- **Values are exact in float32.** X values are integers in every row checked: the first
  2,000 test rows and a 1-in-50 subsample of train (18,000 rows). The range is
  [−4239, 4427], so float32 and int16 are exact. Bit-identical retraining (§4) also
  confirms float32 feeding loses nothing.
- **No overlap and no duplicates.** All 1,000,000 traces were hashed with blake2b-96:
  0 duplicates within train, 0 within test, 0 shared between train and test, and 0 shared
  between the train and val parts.
- **Val split.** Val is the last 45,000 train rows, which is what Keras
  `validation_split=0.05` holds out in upstream training. It holds 20,000 g and 25,000 e
  shots. Block `train-b85` is split by state between train (g) and val (e).

## 2. Reproduction of the published number (metric definition)

The paper reports "96% single-shot fidelity". The two upstream notebooks disagree on what
fidelity means:

| upstream code | formula | reference value on test |
|---|---|---|
| `final/train.ipynb` cell 13 | 0.5·(P(g\|g)+P(e\|e)), written as 2x−1 then ½+½(·) | **0.95999** |
| `final/hls4ml.ipynb` cell 10 | 2·accuracy − 1 | 0.91998 |

- **Benchmark definition:** F = [P(g|g)+P(e|e)]/2, the assignment fidelity, as the
  maintainers decided on 2026-12-05. With it the reference **reproduces the paper's 96%**.
  The other convention, F_s = 2F − 1 = P(g|g)+P(e|e)−1, is reported as
  `separation_fidelity` and never ranked.
- **Accuracy.** On the balanced test split F equals accuracy (0.95999). On val
  (20k g / 25k e) they differ, which is why F, not accuracy, is the metric.
- **Independent recomputation.** F agrees with `sklearn.metrics.balanced_accuracy_score`
  to 1e-12 (`tests/test_score.py`). The genesis `uq-metrics-evaluator` skill was not used:
  its `accuracy` is not this metric, and it has no balanced accuracy.

## 3. Reference solution: identity, inference procedure, firmware agreement

**Identity.** The reference checkpoint is upstream `final/checkpoints/qkeras_model_best.h5`.
`final/train.ipynb` loads `qkeras_ckp_model_best.h5` and `final/hls4ml.ipynb` loads
`qkeras_model_best.h5`, but the two files are byte-identical (sha256 `389810c5…`). Neither
is committed upstream; this repository ships it as `weights/mlp_ternary.h5`.

- **Architecture check.** It loads into `qrbench.models.mlp_ternary.build()`, which
  matches the h5 topology by layer name and shape.
- **Size.** 3,225 parameters, 8 of them non-trainable, matching the architecture in
  `final/train.ipynb` cell 8.

**Inference procedure.** The full upstream procedure is:

1. slice time samples [100, 500);
2. feed raw counts, with no normalization;
3. threshold sigmoid ≥ 0.5 (float) or logit ≥ 0 (firmware).

No statistics or post-processing live outside the checkpoint. The firmware config is
copied verbatim from `final/hls4ml.ipynb` cell 13, with two documented differences:

- **Backend:** Vivado (core IP) instead of VivadoAccelerator. This was the maintainers'
  choice on 2026-12-05 and changes only the AXI wrapper, not the network.
- **Project name:** `myproject` instead of `NN`.

**Float vs bit-accurate firmware** (hls4ml C-simulation library), 100,000 test shots:

| quantity | value |
|---|---|
| label disagreements | 121 (0.121%) |
| of which the firmware is right / the float model is right | 72 / 49 |
| largest \|float logit\| among disagreements | 11.2 |
| median \|float logit\| | 3.46 |
| firmware fidelity vs float fidelity | 0.96022 vs 0.95999 (paired McNemar p = 0.045, uncorrected) |

The firmware output is not on the float logit's scale: the median |difference| is 3.8e5. It
is an integer-domain value, and only its sign is meaningful. That is why the benchmark
scores labels only and treats `score` as model-specific.

**Golden outputs.** 60 real fixture traces are in `tests/fixtures/`: 4 per test block, the
first 8 float/firmware disagreements, and 12 val traces including the single-state block.
Golden labels and scores for every model are in `tests/test_pipeline.py`. Labels must match
exactly. Keras logits are held to rtol 1e-5; firmware and baselines are deterministic. All
27 tests pass on the host above. The cross-hardware spread has not been measured yet, so
the Keras tolerance is provisional.

## 4. Training label and training reproduction

**Training label.** `0528_y_train_0_770.npy` is the only label array in the dataset, and
upstream `final/train.ipynb` trains on it directly. The model is therefore trained on
exactly the label it is scored on.

**Reproduction.** `python -m qrbench.train --model mlp_ternary --seed S` reimplements
`final/train.ipynb` cells 0–11:

| seed | epochs (early stop) | best val_loss | test F | checkpoint sha256 |
|---|---|---|---|---|
| **32** (upstream) | 15 | 0.177007 | 0.95999 | `389810c5…` = **bit-identical to the reference checkpoint** |
| 1 | 35 | 0.176803 | 0.96012 | `32aa4114…` |
| 2 | 29 | 0.176304 | 0.95977 | `12e3d16b…` |

- **Seed 32 matches upstream exactly.** Its per-epoch val_loss equals the upstream history
  shipped with the checkpoint (`weights/mlp_ternary_training_history.pkl`, 15 epochs) at
  every epoch (max |Δ| = 0), and the weights are byte-identical.
- **Seed spread.** Over the three seeds F = 0.95996 ± 0.00018 (sample std). That is below
  the test split's binomial standard error (0.00062).
- **Tolerance.** A retrained reference reproduces if its test F is within 0.0012
  (≈ 2 s.e.) of 0.95999.

## 5. Classical baselines and discriminative power (metric quality)

Both baselines are fitted on train only and use the same window as the NN.

| | train F | val F | test F |
|---|---|---|---|
| boxcar_threshold | 0.96047 | 0.96013 | 0.96009 |
| matched_filter | 0.96015 | 0.95985 | 0.95988 |
| mlp_ternary | — | 0.95985 | 0.95999 |

Paired exact McNemar tests on test:

| comparison | only A correct | only B correct | p |
|---|---|---|---|
| mlp_ternary vs boxcar_threshold | 168 | 178 | 0.63 |
| mlp_ternary vs matched_filter | 217 | 206 | 0.63 |
| mlp_ternary-hls vs boxcar_threshold | 141 | 128 | 0.46 |

**Finding:** on this dataset, with the reference window, the ternary NN is statistically
indistinguishable from boxcar integration plus a threshold. The benchmark does not hide
this: it is stated in the README's known limitations.

- **What the numbers mean.** F ≈ 0.960 looks like the ceiling that linear decision rules
  reach on these 400 samples. The remaining errors are dominated by the P(e|e) deficit
  (0.945–0.948 vs P(g|g) 0.972–0.976), the signature of T1 decay during readout.
- **Where a better solution could show up.** It would have to exploit time structure that
  the linear rules cannot, or a different window. On fidelity, a 0.0012 gain is needed to
  stand out at about 2 s.e.
- **What the hardware track adds.** It still ranks solutions of equal fidelity by latency
  and resources.

## 6. Hardware track: status

- **Not run yet.** `python -m qrbench.hw build` stopped at C synthesis on 2026-12-05 with
  `ERROR: [HLS 200-70] Part 'xczu49dr-ffvf1760-2-e' is not installed`.
- **Cause.** The local Vivado 2020.1 install (`/data/Xilinx/2020.1`, installed 2026-12-05,
  edition `VivadoDesignEdition_Web`) has RFSoC devices only up to xczu39dr: in
  `get_parts`, xczu49dr gives 0 parts, xczu39dr 4, xczu28dr 36.
- **Fix.** Add the Zynq UltraScale+ RFSoC (Gen3) devices to the 2020.1 install through
  `xsetup` → *Add Design Tools or Devices*. Then:

  ```bash
  bash scripts/run_reference.sh
  ```

  That builds the project and writes `hw_mlp_ternary-hls.json`; record the latency and
  resources in this section.
- **Already verified.** The report parser (`qrbench.hw._vivado_synth`) is unit-tested on a
  Vivado 2020-format report. The bit-accurate predictions (§3) need only the C simulation,
  which works.
- **Paper claim, not yet reproduced:** 32 ns latency, < 16% LUT. The paper used the
  VivadoAccelerator backend and the full design; this benchmark's core-IP numbers will
  differ.

## 7. Runs per machine

| date | machine | what | result |
|---|---|---|---|
| 2026-12-05 | i9-13900K workstation, CPU | `run_reference.sh --no-hw` (val, test, 4 models), `score_all.sh`, `pytest` | `reference_results/` written; 27/27 tests pass |

## 8. Tools used

- **hls4ml:** `jicampos/hls4ml@fdd9304f721723f830125f3bf0cccaf1ada5e5fd`, for conversion
  and C simulation.
- **Vivado HLS 2020.1 (build 2902540):** C synthesis attempted; blocked by the missing
  part (§6).
- **Skill:** benchmark-builder, for structure and rubric. No genesis skills (datacard,
  croissant, uq-metrics, mlflow) were used in this version.
