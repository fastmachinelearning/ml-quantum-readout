"""Hardware track: hls4ml (Vivado backend) firmware for the ZCU216 RFSoC, and its reports.

    # convert + C-synthesis (vivado_hls) + out-of-context logic synthesis (vivado), reference model
    python -m qrbench.hw build  --weights $QR_WEIGHTS --prj $QR_RESULTS/hw/mlp_ternary-hls
    # parse ANY hls4ml Vivado-backend project into the benchmark's hardware JSON
    python -m qrbench.hw report --prj $QR_RESULTS/hw/mlp_ternary-hls --model mlp_ternary-hls \
                                --out $QR_RESULTS/test/hw_mlp_ternary-hls.json

Fixed constraints of the hardware track (README section 1; a project violating one is
reported as invalid and is not ranked):

    part            xczu49dr-ffvf1760-2-e   (the RFSoC on the ZCU216 used by QICK)
    clock period    3.225 ns                (QICK fabric clock used in the paper)
    toolchain       Vivado / Vivado HLS 2020.1, hls4ml Vivado backend, io_parallel
    timing          HLS estimated clock period <= target clock period

The scored hardware quantities are the HLS worst-case latency (cycles, and ns = cycles x
3.225), the initiation interval, and post-logic-synthesis resources (LUT, FF, DSP, BRAM)
from ``vivado_synth.rpt``. The fidelity of a hardware entry is computed from the
bit-accurate predictions of the same firmware (``predict --model <name>-hls``), never from
the floating-point Keras model.

Vivado must be on PATH for ``build`` (source /data/Xilinx/2020.1/Vivado/2020.1/settings64.sh
or set QR_VIVADO_SETTINGS; scripts/env.sh does it). ``report`` only reads files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

PART = "xczu49dr-ffvf1760-2-e"
CLOCK_PERIOD_NS = 3.225
TOOL_VERSION = "2020.1"
BACKEND = "Vivado"
IO_TYPE = "io_parallel"


def reference_hls_config(keras_model):
    """hls4ml config of the reference firmware, verbatim from upstream final/hls4ml.ipynb."""
    import hls4ml
    cfg = hls4ml.utils.config_from_keras_model(keras_model, granularity="name")
    cfg["Model"]["Precision"] = "ap_fixed<16,6>"
    cfg["Model"]["ReuseFactor"] = 1
    cfg["Model"]["Strategy"] = "Resource"
    for layer in ["fc1", "fc1_alpha", "fc1_linear", "batchnorm1", "fc2", "fc2_alpha", "fc2_linear"]:
        cfg["LayerName"][layer] = {"Precision": {}}
        if "alpha" not in layer:
            cfg["LayerName"][layer]["Trace"] = True
    # input: the ZCU216 ADCs deliver 14-bit integers
    cfg["LayerName"]["fc1_input"] = {"Precision": "ap_fixed<14,14>", "Trace": False}
    cfg["LayerName"]["fc1"]["Precision"]["result"] = "ap_fixed<20,20>"
    cfg["LayerName"]["fc1"]["accum_t"] = "ap_fixed<20,20>"
    cfg["LayerName"]["fc1_alpha"]["Precision"]["result"] = "ap_fixed<20,20>"
    cfg["LayerName"]["fc1_linear"]["Precision"]["result"] = "ap_fixed<20,20>"
    cfg["LayerName"]["batchnorm1"]["Precision"].update(
        {"scale": "ap_fixed<18,4>", "bias": "ap_fixed<18,4>", "result": "ap_fixed<10,4>"})
    cfg["LayerName"]["batchnorm1"]["accum_t"] = "ap_fixed<10,4>"
    cfg["LayerName"]["fc2"]["Precision"]["result"] = "ap_fixed<21,21>"
    cfg["LayerName"]["fc2"]["accum_t"] = "ap_fixed<21,21>"
    cfg["LayerName"]["fc2_alpha"]["Precision"]["result"] = "ap_fixed<21,21>"
    cfg["LayerName"]["fc2_linear"]["Precision"]["result"] = "ap_fixed<21,21>"
    return cfg


def convert_reference(weights_dir: str, prj: str, checkpoint: str | None = None):
    """Keras reference (logit output) -> compiled hls4ml model (C-simulation library)."""
    import hls4ml
    from .models import mlp_ternary
    km = mlp_ternary.load(weights_dir, sigmoid=False, **({"checkpoint": checkpoint} if checkpoint else {}))
    hm = hls4ml.converters.convert_from_keras_model(
        model=km, hls_config=reference_hls_config(km), output_dir=prj, project_name="myproject",
        part=PART, clock_period=CLOCK_PERIOD_NS, backend=BACKEND, io_type=IO_TYPE)
    hm.compile()
    return hm


def hls_predict_logits(hm, X_full, chunk: int = 50_000):
    import numpy as np
    from .data import iter_window
    from .models.mlp_ternary import WINDOW_SIZE, WINDOW_START
    out = [np.asarray(hm.predict(np.ascontiguousarray(xw))).reshape(-1)
           for xw in iter_window(X_full, WINDOW_START, WINDOW_SIZE, chunk=chunk)]
    return np.concatenate(out)


# ---------------------------------------------------------------- report parsing
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _vivado_synth(path: str) -> dict:
    """LUT/FF/BRAM/URAM/DSP 'Used' column of a Vivado 2020.x utilization report."""
    out, section = {}, 0
    with open(path) as f:
        for line in f:
            m = re.match(r"^(\d)\.", line)
            if m:
                section = int(m.group(1))
            if "|" not in line:
                continue
            cells = [c.strip() for c in line.split("|")]
            name, used = cells[1], cells[2] if len(cells) > 2 else None
            if section == 1 and name in ("CLB LUTs*", "CLB LUTs", "Slice LUTs*", "Slice LUTs"):
                out["LUT"] = _num(used)
            elif section == 1 and name in ("CLB Registers", "Slice Registers"):
                out["FF"] = _num(used)
            elif section == 2 and name == "Block RAM Tile":
                out["BRAM_36K_tiles"] = _num(used)
            elif section == 2 and name == "URAM":
                out["URAM"] = _num(used)
            elif section == 3 and name == "DSPs":
                out["DSP"] = _num(used)
    return out


def parse_project(prj: str) -> dict:
    """Read the C-synthesis XML and the Vivado synthesis report of an hls4ml project."""
    tcl = os.path.join(prj, "project.tcl")
    if not os.path.isfile(tcl):
        raise FileNotFoundError(f"{tcl} not found: not an hls4ml Vivado-backend project")
    txt = open(tcl).read()
    name = re.search(r'set project_name "?(\w+)"?', txt).group(1)
    xmls = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(prj, f"{name}_prj"))
            for f in fs if f == f"{name}_csynth.xml" and os.sep + "syn" + os.sep in dp]
    if not xmls:
        raise FileNotFoundError(f"no {name}_csynth.xml under {prj}/{name}_prj: run C synthesis first")
    root = ET.parse(sorted(xmls)[0]).getroot()
    perf = root.find("./PerformanceEstimates")
    res = {c.tag.replace("DSP48E", "DSP"): _num(c.text) for c in root.find("./AreaEstimates/Resources")}
    avail = {c.tag.replace("DSP48E", "DSP"): _num(c.text) for c in root.find("./AreaEstimates/AvailableResources")}
    rep = {
        "tool_version": root.findtext("./ReportVersion/Version"),
        "part": root.findtext("./UserAssignments/Part"),
        "target_clock_ns": _num(root.findtext("./UserAssignments/TargetClockPeriod")),
        "estimated_clock_ns": _num(perf.findtext("./SummaryOfTimingAnalysis/EstimatedClockPeriod")),
        "latency_best_cycles": _num(perf.findtext("./SummaryOfOverallLatency/Best-caseLatency")),
        "latency_worst_cycles": _num(perf.findtext("./SummaryOfOverallLatency/Worst-caseLatency")),
        "ii_min_cycles": _num(perf.findtext("./SummaryOfOverallLatency/Interval-min")),
        "ii_max_cycles": _num(perf.findtext("./SummaryOfOverallLatency/Interval-max")),
        "hls_estimate": res,
        "available": avail,
        "csynth_xml": os.path.relpath(sorted(xmls)[0], prj),
    }
    rpt = os.path.join(prj, "vivado_synth.rpt")
    rep["synth"] = _vivado_synth(rpt) if os.path.isfile(rpt) else None
    return rep


def hardware_entry(prj: str, model: str) -> dict:
    """The benchmark's hardware JSON for one firmware project, with validity checks."""
    r = parse_project(prj)
    checks = {
        "part": r["part"] == PART,
        "clock_period": r["target_clock_ns"] is not None and abs(r["target_clock_ns"] - CLOCK_PERIOD_NS) < 1e-9,
        "tool_version": (r["tool_version"] or "").startswith(TOOL_VERSION),
        "hls_timing_met": (r["estimated_clock_ns"] is not None and r["target_clock_ns"] is not None
                           and r["estimated_clock_ns"] <= r["target_clock_ns"]),
        "logic_synthesis_done": r["synth"] is not None and r["synth"].get("LUT") is not None,
    }
    syn, av = r["synth"] or {}, r["available"]
    util = {}
    if syn:
        for k, a in (("LUT", "LUT"), ("FF", "FF"), ("DSP", "DSP")):
            if syn.get(k) is not None and av.get(a):
                util[k] = 100.0 * syn[k] / av[a]
        if syn.get("BRAM_36K_tiles") is not None and av.get("BRAM_18K"):
            util["BRAM"] = 100.0 * 2 * syn["BRAM_36K_tiles"] / av["BRAM_18K"]
    lat = r["latency_worst_cycles"]
    return {
        "model": model,
        "valid": all(checks.values()),
        "checks": checks,
        "constraints": {"part": PART, "clock_period_ns": CLOCK_PERIOD_NS, "tool_version": TOOL_VERSION,
                        "backend": BACKEND},
        "latency_cycles": lat,
        "latency_ns": None if lat is None else lat * CLOCK_PERIOD_NS,
        "ii_cycles": r["ii_max_cycles"],
        "resources": syn,
        "utilization_pct": util,
        "report": r,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="convert the reference model and run C + logic synthesis")
    b.add_argument("--weights", default=os.environ.get("QR_WEIGHTS"))
    b.add_argument("--checkpoint", help="checkpoint file name in --weights (default: the reference)")
    b.add_argument("--prj", required=True)
    b.add_argument("--no-vsynth", action="store_true", help="C synthesis only")
    r = sub.add_parser("report", help="parse an hls4ml project into the hardware JSON")
    r.add_argument("--prj", required=True)
    r.add_argument("--model", required=True, help="entry name; must match predictions_<model>.csv")
    r.add_argument("--out", required=True)
    a = p.parse_args(argv)

    if a.cmd == "build":
        hm = convert_reference(a.weights, a.prj, a.checkpoint)
        hm.build(csim=False, synth=True, cosim=False, export=False, vsynth=not a.no_vsynth)
        print(json.dumps(hardware_entry(a.prj, os.path.basename(os.path.normpath(a.prj))), indent=2))
    else:
        entry = hardware_entry(a.prj, a.model)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(entry, f, indent=2)
        print(json.dumps({k: entry[k] for k in ("model", "valid", "checks", "latency_cycles", "latency_ns",
                                                  "ii_cycles", "resources", "utilization_pct")}, indent=2))
        sys.exit(0 if entry["valid"] else 2)


if __name__ == "__main__":
    main()
