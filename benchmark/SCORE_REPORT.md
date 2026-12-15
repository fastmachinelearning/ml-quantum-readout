# Rubric score: ML qubit readout (qrbench, QICK ZCU216)

Scored: 2026-12-05

| Category | Score |
|---|---|
| Software Environment | 4.0 / 5 |
| Problem Specification and Constraints | 5.0 / 5 |
| Reference Solution | 3.0 / 5 |
| Documentation | 5.0 / 5 |
| Dataset | 4.0 / 5 |
| Performance Metrics | 4.0 / 5 |
| **Overall (mean of categories)** | **4.17 / 5** |

Below the MLCommons Science Benchmark Endorsement threshold (overall >= 4.5) by 0.33 points.

## Gaps and next steps

### Software Environment
- [ ] The code is available to reproduce the baseline reference solution.

### Reference Solution
- [ ] A reference solution is publicly available.
- [ ] All metrics defined as part of the benchmark are evaluated as part of the reference solution.

### Dataset
- [ ] Formats and metadata follow community standards (Interoperable).

### Performance Metrics
- quality_level=1/2 -- Fidelity plus per-state errors and firmware latency/resources capture discrimination quality and FPGA cost. But the readout window length, which sets the dominant part of real readout latency (400 samples is about 1 us, vs about 30 ns of NN latency), is only self-reported (SUBMISSION.md), not measured or ranked. Hardware latency covers the NN core only. And the test split cannot separate current entries (all within 1 s.e., docs/VALIDATION.md section 5). Partial capture.

## Evidence to re-check

These strings use provisional wording (pending / not yet / TODO / will be). If the fact has changed since they were written, update the evidence and re-score:
- `(top level)` notes: "2026-12-05 first score. Caveats that do not flip an item: (1) the Keras golden-test tolerance was measured on one CPU type only; (2) all entries are within 1..."
- `publicly_available` evidence: "The reference checkpoint was never committed upstream (final/checkpoints is local only); it is in weights/mlp_ternary.h5 of this package, which is not yet pu..."

## Motif tags
- Scientific motif(s): Computational Science & AI
- AI/ML motif: Classification
- Computing motif(s): Latency Bound
