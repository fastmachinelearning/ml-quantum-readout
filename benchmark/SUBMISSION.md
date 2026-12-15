# Submitting to the ML qubit readout benchmark

## How a model plugs in

1. **Train** on the `train` split only, using `val` for early stopping and model selection.
   Never fit anything on `test`, including thresholds and window choices (`data/SCHEMA.md`).
2. **Write one predictions file per scored split**, with one row for every sample:

   ```
   $QR_RESULTS/val/predictions_<name>.csv
   $QR_RESULTS/test/predictions_<name>.csv
   ```

   - Required columns: `sample_id`, `label` (0 = |g⟩, 1 = |e⟩).
   - An optional `score` column is kept but not scored.
   - Sample IDs come from `qrbench.data.sample_ids(split)`.
3. **Score:** `source scripts/env.sh && bash scripts/score_all.sh`.
4. **Check the result.** Your rows appear in `$QR_RESULTS/LEADERBOARD.md`, and
   `$QR_RESULTS/<split>/<name>/METRICS.md` has per-block results.

Nothing else changes. A missing sample, a duplicate ID or a label outside {0, 1} is an
error, not a skipped row.

**Hardware track (optional).** Also do the following:

1. Convert your model with **hls4ml, Vivado backend, io_parallel**, for part
   `xczu49dr-ffvf1760-2-e` at clock period **3.225 ns**.
2. Run C synthesis and logic synthesis with **Vivado / Vivado HLS 2020.1**:
   `hls_model.build(synth=True, vsynth=True)`.
3. Write the bit-accurate predictions of the firmware itself, from the compiled hls4ml
   model's `predict()`, as `predictions_<name>-hls.csv`.
4. Parse your project:

   ```bash
   python -m qrbench.hw report --prj <your hls4ml project dir> --model <name>-hls \
       --out $QR_RESULTS/test/hw_<name>-hls.json
   ```

5. Re-run `score_all.sh`.

An entry is valid only if the report shows that part, that clock, version 2020.1, and an
HLS-estimated clock period ≤ 3.225 ns.

---

# Submission report: {{SOLUTION_NAME}}

## Required

- [ ] **Predictions** for `val` and `test`, scored by `scripts/score_all.sh`, with the
      metric table below copied from the generated `METRICS.md` (not retyped).
- [ ] **Visual comparison.** The generated `assignment_matrix.png`, plus a histogram of your
      decision score for |g⟩ vs |e⟩ shots on test, with your threshold marked.
- [ ] **Readout window.** Which time samples the model reads (e.g. [100, 500)). Window
      length sets the minimum readout latency, so it must be stated.
- [ ] **Training data statement.** Train split only? Any augmentation? (External data is
      not allowed.)

## Strongly recommended

- [ ] **Architecture and method.** Layers, quantization, hyperparameters, threshold rule,
      and the seed(s).
- [ ] **Code and weights**, shared openly, plus the test F over at least 3 seeds
      (mean ± std), to compare with the reference's 0.95996 ± 0.00018.
- [ ] **Inference hardware and cost** for the software track (device, time per 100k
      shots).
- [ ] **Hardware track:** `hw_<name>-hls.json` and the hls4ml config.

## Suggested / as applicable

- [ ] **Paired comparison.** An exact McNemar test against `mlp_ternary` and
      `boxcar_threshold` on test (`docs/VALIDATION.md` §5 shows how). All current entries
      sit within one standard error of each other, so a claimed improvement needs this.
- [ ] **Per-block stability.** Minimum per-block F, already in `METRICS.md`.

## Metric results

| split | fidelity | ± se | P(g\|g) | P(e\|e) | min block F | separation F_s |
|---|---|---|---|---|---|---|
| val | | | | | | |
| test | | | | | | |

Hardware (if submitted): latency [cycles / ns], II, LUT, FF, DSP, BRAM, LUT %, valid.

## Reproduction

```bash
# exact commands from a clean checkout to this report's numbers
```
