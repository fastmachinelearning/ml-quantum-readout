"""Collect every <results>/<split>/<model>/metrics.json into LEADERBOARD.md.

    python -m qrbench.report --results $QR_RESULTS --out $QR_RESULTS/LEADERBOARD.md

Software track: one table per split, ranked by fidelity. Hardware track: entries whose
metrics.json carries a hardware block (test split), ranked by fidelity among valid entries,
with latency and resources alongside (a Pareto view: no single scalar combines them).
"""

from __future__ import annotations

import argparse
import glob
import json
import os

TITLE = "ML qubit readout benchmark leaderboard"
BASELINES = {"boxcar_threshold", "matched_filter"}  # classical baselines (reference results, not NNs)
AUXILIARY: set[str] = set()                          # comparison models that aren't reference solutions


def _name(model: str) -> str:
    if model in AUXILIARY:
        return f"*{model} (auxiliary)*"
    if model in BASELINES:
        return f"{model} (baseline)"
    return model


def build(results_dir: str) -> str:
    lines = [f"# {TITLE}", "",
             "Primary metric: single-shot assignment fidelity F = [P(g|g) + P(e|e)] / 2 (± binomial s.e.).",
             "Per-block tables are in `<split>/<model>/METRICS.md`.", ""]
    hw_rows = []
    for split_dir in sorted(glob.glob(os.path.join(results_dir, "*", ""))):
        split = os.path.basename(os.path.normpath(split_dir))
        runs = []
        for path in glob.glob(os.path.join(split_dir, "*", "metrics.json")):
            with open(path) as f:
                runs.append((os.path.basename(os.path.dirname(path)), json.load(f)))
        if not runs:
            continue
        runs.sort(key=lambda r: -r[1]["groups"]["all"]["fidelity"])
        lines += [f"## Software track: {split}", "",
                  "| Model | coverage | fidelity | ± se | P(g\\|g) | P(e\\|e) | min block F | separation F_s |",
                  "|---|---|---|---|---|---|---|---|"]
        for model, m in runs:
            a, c = m["groups"]["all"], m["coverage"]
            mb = a.get("min_block_fidelity")
            lines.append(f"| {_name(model)} | {c['n_scored']}/{c['n_truth']} | {a['fidelity']:.5f} | "
                         f"{a['fidelity_se']:.5f} | {a['p_gg']:.5f} | {a['p_ee']:.5f} | "
                         f"{'N/A' if mb is None else f'{mb:.5f}'} | {a['separation_fidelity']:.5f} |")
            if m.get("hardware") and split == "test":
                hw_rows.append((model, a, m["hardware"]))
        lines.append("")
    lines += ["## Hardware track: test (hls4ml Vivado backend, Vivado 2020.1, xczu49dr-ffvf1760-2-e, 3.225 ns)", ""]
    if not hw_rows:
        lines += ["No hardware entries (no metrics.json with a hardware block).", ""]
    else:
        hw_rows.sort(key=lambda r: (not r[2]["valid"], -r[1]["fidelity"]))
        lines += ["| Model | valid | fidelity (bit-accurate) | latency [cycles] | latency [ns] | II | LUT | FF | DSP | BRAM36 | LUT % |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for model, a, hw in hw_rows:
            r, u = hw.get("resources") or {}, hw.get("utilization_pct") or {}
            fmt = lambda v, p="": "N/A" if v is None else (f"{v:{p}}" if p else f"{v:g}")
            lines.append(f"| {_name(model)} | {'yes' if hw['valid'] else 'NO'} | {a['fidelity']:.5f} | "
                         f"{fmt(hw['latency_cycles'])} | {fmt(hw['latency_ns'], '.2f')} | {fmt(hw['ii_cycles'])} | "
                         f"{fmt(r.get('LUT'))} | {fmt(r.get('FF'))} | {fmt(r.get('DSP'))} | "
                         f"{fmt(r.get('BRAM_36K_tiles'))} | {fmt(u.get('LUT'), '.3f')} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    md = build(a.results)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
