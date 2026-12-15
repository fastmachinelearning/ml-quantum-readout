"""qrbench: ML single-shot superconducting-qubit readout benchmark (QICK / ZCU216 RFSoC).

Pipeline contract:
    fetch_data -> [train] -> predict (per model, per split) -> [hw: hls4ml + Vivado 2020.1]
               -> scripts/score_all.sh (truth, score, leaderboard)
"""

__version__ = "1.0.0"
