#!/usr/bin/env python3
"""Reproduce the processor selection table (Section 5.3) from the four raw X1 session archives.

For each frozen rule it reports the predicted crossover, the number of correct choices over the seven
request sizes, the mean absolute percentage error in process energy over the 14 combinations of processor
and size, the decision cost against always using the GPU, and the energy of each rule's choices (means over
24 blocks, J per seven requests, one request at each size).

Usage: python3 -I reproduce_processor_table.py DIR
DIR holds the extracted archives MLB_X1_SQ192_Crossover_session_{1..4}.
Standard library only.
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

RULES = {"M1_frozen_eq11": "Mean outside loop, primary", "M2_loop_intercept": "Loop intercept",
         "M3_median_outside": "Median outside loop", "B1_affine_energy": "Direct affine fit",
         "B2_choose_fastest": "Shortest predicted runtime (Fastest)"}


def main(root):
    sessions = sorted(Path(root).glob("*/session_*"))
    if len(sessions) != 4:
        raise SystemExit(f"expected four sessions under {root}, found {len(sessions)}")
    frozen = json.loads((sessions[0] / "source" / "x1_frozen_predictions.json").read_text())
    for s in sessions[1:]:
        if json.loads((s / "source" / "x1_frozen_predictions.json").read_text()) != frozen:
            raise SystemExit("frozen predictions differ between sessions")
    pred = {p["count"]: p for p in frozen["predictions"]}
    counts = sorted(pred)
    energy = {}
    for s in sessions:
        for r in csv.DictReader(open(s / "trials.csv")):
            energy[(s.name, r["block"], int(r["count"]), r["processor"])] = float(r["task_J"])
    blocks = sorted({(s, b) for s, b, _, _ in energy})
    pooled = {(n, p): st.mean(energy[(s, b, n, p)] for s, b in blocks) for n in counts for p in ("cpu", "gpu")}
    better = {n: min(("cpu", "gpu"), key=lambda p: pooled[(n, p)]) for n in counts}

    def choice(rule, n):
        if rule == "B2_choose_fastest":
            return pred[n]["B2_choose_fastest_choice"]
        return "cpu" if pred[n][rule + "_cpu_J"] < pred[n][rule + "_gpu_J"] else "gpu"

    print(f"{len(blocks)} blocks, {len(energy)} processes, sizes {counts}")
    print(f"{'Rule':40s} {'Crossover':>10s} {'Correct':>8s} {'Error %':>8s} {'Cost J':>8s} {'Energy J':>9s}")
    gpu_energy = st.mean(sum(energy[(s, b, n, "gpu")] for n in counts) for s, b in blocks)
    print(f"{'Always GPU':40s} {'':>10s} {sum(better[n] == 'gpu' for n in counts):8d} {'':>8s} {0:+8.3f} {gpu_energy:9.2f}")
    for rule, label in RULES.items():
        picks = {n: choice(rule, n) for n in counts}
        correct = sum(picks[n] == better[n] for n in counts)
        if rule == "B2_choose_fastest":
            mape = None
        else:
            mape = 100 * st.mean(abs(pred[n][f"{rule}_{p}_J"] - pooled[(n, p)]) / pooled[(n, p)]
                                 for n in counts for p in ("cpu", "gpu"))
        cost = st.mean(sum(energy[(s, b, n, picks[n])] - energy[(s, b, n, "gpu")] for n in counts) for s, b in blocks)
        cross = frozen["predicted_crossover_count"][rule]
        print(f"{label:40s} {int(cross + 0.5):10,d} {correct:8d} {('%.2f' % mape) if mape is not None else '':>8s} {cost:+8.3f} {gpu_energy + cost:9.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
