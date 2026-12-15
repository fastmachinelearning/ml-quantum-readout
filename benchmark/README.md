# ML qubit readout benchmark (qrbench)

> Decide whether a superconducting qubit is in its ground or excited state from one raw
> readout trace, the 770-sample I/Q signal recorded by a QICK ZCU216 RFSoC. Solutions are
> compared on single-shot assignment fidelity. An optional hardware track adds latency and
> FPGA resources for the same model running as hls4ml firmware on the RFSoC.

- **Scientific motif:** Computational Science & AI (quantum computing / quantum control instrumentation)
- **AI/ML motif:** Classification
- **Computing motifs:** Latency Bound
- **Paper:** Di Guglielmo et al., "End-to-End Workflow for Machine-Learning-Based Qubit
  Readout With QICK and hls4ml", *IEEE Trans. Quantum Eng.* 6:1–10 (2025),
  [doi:10.1109/TQE.2025.3604712](https://doi.org/10.1109/TQE.2025.3604712)
  ([arXiv:2501.14663](https://arxiv.org/abs/2501.14663)).
- **Data:** [doi:10.5281/zenodo.14427490](https://doi.org/10.5281/zenodo.14427490).

This card follows the MLCommons Science Benchmarks Ontology (arXiv:2511.05614): five
elements, then the reproducible protocol. The self-score is in `rubric.yaml` and
`SCORE_REPORT.md`.

## Quick start

```bash
conda env create -f environment.yml && conda activate qrbench && pip install -e .
source scripts/env.sh                                  # sets QR_DATA, QR_WEIGHTS, QR_RESULTS (+ Vivado if present)
python scripts/fetch_data.py --out $QR_DATA            # 12.3 GB from Zenodo, md5-checked
python scripts/fetch_weights.py --out $QR_WEIGHTS      # sha256-checked
python -m pytest tests -q                              # golden outputs; run before anything else
bash scripts/run_reference.sh --no-hw                  # predict (4 models x val,test) -> score_all.sh
diff <(sed 1d $QR_RESULTS/LEADERBOARD.md) <(sed 1d reference_results/LEADERBOARD.md)
```

The full CPU run takes about 1 minute plus data loading. With Vivado 2020.1 and the
xczu49dr device installed, drop `--no-hw` to add the hardware track. To retrain instead of
using the shipped checkpoint, see
[reference_solution/README.md](reference_solution/README.md).

**To score your own model**, write `$QR_RESULTS/<split>/predictions_<name>.csv`
(`sample_id`, `label` for every sample) for `val` and `test`, then run
`bash scripts/score_all.sh`. Nothing else changes. See [SUBMISSION.md](SUBMISSION.md).

---

## 1. Problem specification and constraints

**Background.**

- **Readout.** A transmon qubit is read out by probing a resonator coupled to it. The
  reflected microwave signal depends slightly on the qubit's state, |g⟩ or |e⟩.
- **Digitization.** The QICK firmware digitizes the signal with the RFSoC's 14-bit ADCs
  and down-converts it to I/Q.
- **Single-shot discrimination.** Assigning a state to each individual readout is the
  first step of every quantum algorithm, and it limits the fidelity of mid-circuit
  measurement and error correction.
- **Latency matters too.** Feedback (active reset, error-correction decoding) needs the
  decision within tens of nanoseconds on the FPGA that controls the qubit. That is why the
  paper builds a tiny quantized NN that hls4ml compiles to firmware.

**Task.** Given one readout trace, predict the state the qubit was **prepared** in. This
is binary classification.

**Input.** A vector of 1540 integers: 770 time samples with I and Q interleaved (`[I0, Q0,
I1, Q1, …]`), raw ADC counts. Any sub-window may be used; choosing it is part of the
solution. Only the trace is a valid input. Row order and IDs encode the label and must not
be used (`data/SCHEMA.md`).

**Output.** One `label` per shot, 0 = |g⟩ or 1 = |e⟩, in a CSV keyed by `sample_id`.

**System constraints.**

- **Software track:** none. Any model and any hardware.
- **Hardware track:** fixed bounds that are not optimized:
  - target device `xczu49dr-ffvf1760-2-e`, the ZCU216's RFSoC;
  - clock period 3.225 ns;
  - Vivado / Vivado HLS 2020.1;
  - hls4ml Vivado backend, io_parallel;
  - HLS-estimated clock period ≤ 3.225 ns.

  An entry that violates any of these is shown as invalid and not ranked.

## 2. Dataset

**Provenance.** 1,000,000 single-shot traces of one transmon, recorded on 2024-05-28 with
QICK on a ZCU216. Each 10,000-shot acquisition block has 5,000 shots prepared in |g⟩ and
5,000 in |e⟩. The dataset is on Zenodo (CC-BY-4.0) as four `.npy` files.

| split | size | g / e | construction | purpose |
|---|---|---|---|---|
| train | 855,000 | 430,000 / 425,000 | train file rows 0–854,999 (85.5 blocks) | fitting |
| val | 45,000 | 20,000 / 25,000 | last 5% of the train file, = upstream `validation_split=0.05` | early stopping, selection |
| test | 100,000 | 50,000 / 50,000 | separate test file, 10 acquisition blocks | scoring |

No trace appears twice within or across splits (all rows hashed; docs/VALIDATION.md §1).
Every field, the `sample_id` rule (`<file>-<row:06d>`) and the derived `block`/`state`
fields are in [data/SCHEMA.md](data/SCHEMA.md).

**FAIR.**

- **Findable:** a DOI for the dataset, and every shot has a unique, stable `sample_id`
  plus documented block/state/shot coordinates.
- **Accessible:** Zenodo over HTTPS (open API), CC-BY-4.0.
- **Interoperable:** NumPy `.npy` (a documented, language-neutral binary array format),
  with the full schema in SCHEMA.md. No Croissant file yet.
- **Reusable:**
  - versioned Zenodo record with md5s pinned in `qrbench.data.FILES`;
  - `fetch_data.py` records the revision;
  - the split definition is code;
  - the windowing script is public upstream (`data/qick_data/generate_window.py`).

  The acquisition firmware/scripts that produced the raw arrays are not part of the record.

**Bounded.** Train the model on train, using val only for selection. No external data.
Train-split augmentation must be declared.

## 3. Performance metrics

P(a|b) is the fraction of shots prepared in |b⟩ that the solution assigns to |a⟩.

| Metric | Definition | Captures | Ranked? |
|---|---|---|---|
| **fidelity F** | [P(g\|g) + P(e\|e)] / 2 = 1 − [P(e\|g) + P(g\|e)] / 2 | single-shot assignment fidelity, insensitive to class balance | **primary** (both tracks) |
| fidelity_se | ½·√(P(g\|g)(1−P(g\|g))/n_g + P(e\|e)(1−P(e\|e))/n_e) | binomial uncertainty of F (0.0006 on test) | no |
| P(g\|g), P(e\|e) | per-state correct-assignment probabilities | asymmetric errors (T1 decay lowers P(e\|e)) | no |
| min block F | min of F over test acquisition blocks | stability across acquisitions | no |
| separation_fidelity F_s | P(g\|g) + P(e\|e) − 1 = 2F − 1 | the other convention found upstream; for comparison with the literature | never |
| latency | HLS worst-case latency (cycles), × 3.225 ns | decision time on the FPGA | hardware track |
| II | HLS initiation interval (cycles) | throughput | hardware track |
| LUT, FF, DSP, BRAM | post-logic-synthesis utilization (`vivado_synth.rpt`), absolute and % of xczu49dr | FPGA cost | hardware track |

Edge cases:

- A missing, duplicate or non-{0, 1} prediction is an error.
- A block containing only one state has no F and is skipped in the minimum.
- A constant classifier scores F = 0.5.

The **hardware track is a Pareto comparison**: entries are listed by fidelity among
valid entries, with latency and resources alongside. No single scalar merges them.
Hardware-track fidelity is computed from the firmware's bit-accurate predictions.

**Why this convention.** The paper's 96% reproduces only with F (0.95999). The hls4ml
notebook's "2·acc − 1" gives 0.920 (docs/VALIDATION.md §2).

## 4. Reference solution

The reference is the paper's ternary-quantized MLP, 800 → 4 → 1, reading time samples
[100, 500), with QKeras for training and hls4ml for firmware. Two classical baselines use
the same window. Details are in [reference_solution/README.md](reference_solution/README.md).

Reference results on **test** (2026-12-05, i9-13900K CPU; from
[reference_results/LEADERBOARD.md](reference_results/LEADERBOARD.md)):

| Model | fidelity | ± se | P(g\|g) | P(e\|e) | min block F | F_s |
|---|---|---|---|---|---|---|
| mlp_ternary-hls (firmware, bit-accurate) | 0.96022 | 0.00062 | 0.97354 | 0.94690 | 0.95570 | 0.92044 |
| boxcar_threshold (baseline) | 0.96009 | 0.00062 | 0.97524 | 0.94494 | 0.95560 | 0.92018 |
| **mlp_ternary** (reference) | **0.95999** | 0.00062 | 0.97210 | 0.94788 | 0.95600 | 0.91998 |
| matched_filter (baseline) | 0.95988 | 0.00062 | 0.97570 | 0.94406 | 0.95490 | 0.91976 |

Hardware track: **not yet run.** The local Vivado 2020.1 lacks the xczu49dr device
(docs/VALIDATION.md §6). The paper reports 32 ns latency and < 16% LUT for its
VivadoAccelerator build.

**How to read this.** All four entries are within one standard error of each other.
Paired McNemar p is 0.46–0.63 between the NN and either baseline. On this data and
window, the ternary NN matches integrate-and-threshold readout; it does not beat it. What
it buys is a learned, quantized discriminator that maps to very cheap firmware. A better
software solution has to clear about 0.9612 (≈ 2 s.e.) to be distinguishable.

**Verification** (docs/VALIDATION.md):

- the checkpoint is identical to upstream's;
- retraining with seed 32 reproduces it **bit for bit**;
- seeds 1 and 2 give 0.96012 and 0.95977;
- the firmware agrees with the float model on 99.879% of test labels;
- golden outputs on 60 real traces are in `tests/`.

**Requirements.**

- **Software track:** x86-64 Linux, Python 3.10, TF 2.11.1 / QKeras 0.9.0 (CPU is enough;
  training takes about 40 s per seed), roughly 16 GB RAM for training (it loads 900k×800
  float32), 13 GB disk.
- **Firmware C simulation:** hls4ml (pinned fork) and g++.
- **Hardware track:** Vivado 2020.1 with Zynq UltraScale+ RFSoC Gen3 device support, and a
  license covering xczu49dr.

## 5. Documentation and reproducible protocol

**Reproduction.**

1. `conda env create -f environment.yml && conda activate qrbench && pip install -e .`
   (exact pins in `requirements.txt`; hls4ml pinned to commit `fdd9304`).
2. `source scripts/env.sh` (set `QR_DATA`, `QR_WEIGHTS`, `QR_RESULTS`,
   `QR_VIVADO_SETTINGS` first to override the defaults).
3. `python scripts/fetch_data.py --out $QR_DATA` and
   `python scripts/fetch_weights.py --out $QR_WEIGHTS`.
4. `python -m pytest tests -q` (all must pass).
5. Optional retraining:
   - `python -m qrbench.train --model mlp_ternary --seed 32 --out $QR_WEIGHTS/train`
     (bit-identical checkpoint);
   - `python -m qrbench.train --model {boxcar_threshold,matched_filter} --out $QR_WEIGHTS`.
6. `bash scripts/run_reference.sh [--no-hw]`.
7. Compare `$QR_RESULTS/LEADERBOARD.md` with `reference_results/LEADERBOARD.md`. Fidelities
   must match exactly for the shipped weights; a retrained seed must be within 0.0012.
8. `python scripts/validate_reference.py --train-dir $QR_WEIGHTS/train` regenerates the
   checks in `reference_results/validate_reference.json`.

**Motivation.**

- **A shared yardstick.** ML readout papers report fidelity under different conventions,
  windows and datasets, so numbers are rarely comparable. This benchmark fixes the data,
  splits and metric definition, and ships classical baselines next to the NN.
- **Latency and resources.** Readout ML only matters if it fits the real-time FPGA
  budget, so the hardware track makes the firmware's latency and resources part of the
  comparison.
- **Who it is for:**
  - quantum-control groups choosing a discriminator;
  - ML researchers who want a real, small, latency-bound classification task;
  - FPGA/HLS tool developers who want a workload with a fixed target device.

**Known limitations.**

1. **Small headroom.** On the reference window, linear rules reach F ≈ 0.960, and
   T1-limited P(e|e) caps any classifier. Entries are hard to tell apart (one s.e. =
   0.0006), so report seeds and paired tests (SUBMISSION.md).
2. **Hardware results are missing** until Vivado 2020.1 gets xczu49dr support. The
   pipeline and the report parser are tested, but not on a real xczu49dr report.
3. **Core IP only.** Hardware numbers are for the hls4ml core with Vivado's
   out-of-context logic synthesis. They exclude QICK integration, the AXI wrapper and
   place-and-route timing, so they won't equal the paper's integrated-design figures.
4. **One qubit, one day.** Generalization to other qubits, readout powers or days is not
   measured.
5. **Uneven val split.** Val is unbalanced (20k/25k) and holds half of block `train-b85`,
   inherited from upstream training.
6. **Provisional Keras tolerance.** The golden-test logit tolerance was measured on one
   CPU type only.
7. **Model-specific score.** The `score` column is not comparable across models (the
   firmware's output is integer-scaled), so it is not scored.

**Citation.** See [CITATION.cff](CITATION.cff). Cite the paper, doi:10.1109/TQE.2025.3604712,
and the dataset, doi:10.5281/zenodo.14427490.

**Licenses.**

- **Code:** Apache-2.0 ([LICENSE](LICENSE)).
- **Dataset:** CC-BY-4.0 (Zenodo).
- **Vendored code:** the reference architecture and hls4ml configuration are reproduced
  from fastmachinelearning/ml-quantum-readout, which has no LICENSE file; see the note in
  `rubric.yaml`.
