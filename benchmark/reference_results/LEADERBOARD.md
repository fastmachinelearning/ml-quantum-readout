# ML qubit readout benchmark leaderboard

Primary metric: single-shot assignment fidelity F = [P(g|g) + P(e|e)] / 2 (± binomial s.e.).
Per-block tables are in `<split>/<model>/METRICS.md`.

## Software track: test

| Model | coverage | fidelity | ± se | P(g\|g) | P(e\|e) | min block F | separation F_s |
|---|---|---|---|---|---|---|---|
| mlp_ternary-hls | 100000/100000 | 0.96022 | 0.00062 | 0.97354 | 0.94690 | 0.95570 | 0.92044 |
| boxcar_threshold (baseline) | 100000/100000 | 0.96009 | 0.00062 | 0.97524 | 0.94494 | 0.95560 | 0.92018 |
| mlp_ternary | 100000/100000 | 0.95999 | 0.00062 | 0.97210 | 0.94788 | 0.95600 | 0.91998 |
| matched_filter (baseline) | 100000/100000 | 0.95988 | 0.00062 | 0.97570 | 0.94406 | 0.95490 | 0.91976 |

## Software track: val

| Model | coverage | fidelity | ± se | P(g\|g) | P(e\|e) | min block F | separation F_s |
|---|---|---|---|---|---|---|---|
| boxcar_threshold (baseline) | 45000/45000 | 0.96013 | 0.00090 | 0.97690 | 0.94336 | 0.95780 | 0.92026 |
| mlp_ternary-hls | 45000/45000 | 0.96012 | 0.00091 | 0.97480 | 0.94544 | 0.95830 | 0.92024 |
| mlp_ternary | 45000/45000 | 0.95985 | 0.00091 | 0.97350 | 0.94620 | 0.95790 | 0.91970 |
| matched_filter (baseline) | 45000/45000 | 0.95985 | 0.00091 | 0.97765 | 0.94204 | 0.95770 | 0.91969 |

## Hardware track: test (hls4ml Vivado backend, Vivado 2020.1, xczu49dr-ffvf1760-2-e, 3.225 ns)

No hardware entries (no metrics.json with a hardware block).
