#!/usr/bin/env python3
"""Retrospective timing sensitivity of the processor selection experiment (supplement, Platform and
Numerical Checks).

Re-integrates every process window of the four X1 sessions from the raw tegrastats VDD_IN trace
(trapezoidal rule, window edges linearly interpolated), first at the recorded launch and exit
timestamps and then with both edges moved 100 ms earlier or later. Processor choices stay fixed at the
frozen predictions. Reports, per alignment, the mean over 24 blocks of

  primary rule minus always GPU            (J per seven requests)
  loop intercept rule minus primary rule   (J per seven requests)

and the largest difference between the re-integrated and archived process energies.

Usage: python3 -I x1_timing_shift_check.py DIR
DIR holds the extracted archives MLB_X1_SQ192_Crossover_session_{1..4}.
Standard library only.
"""
import bisect
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

VDD_IN = re.compile(r"VDD_IN (\d+)mW/")
OFFSETS_NS = (-100_000_000, 0, 100_000_000)
RULES = ("M1_frozen_eq11", "M2_loop_intercept")


def trace(path):
    """(monotonic ns, watts) from telemetry.csv. Session 1 stores tegrastats with unquoted commas, so each
    line is split on its first two commas instead of being parsed as CSV."""
    t, p = [], []
    for line in path.read_text().splitlines()[1:]:
        if not line.strip():
            continue
        _, mono, rest = line.split(",", 2)
        m = VDD_IN.search(rest)
        if m:
            t.append(int(mono))
            p.append(int(m.group(1)) / 1000)
    return t, p


def energy(t, p, start, end):
    def at(x):
        i = bisect.bisect_left(t, x)
        if i == 0 or i >= len(t):
            raise ValueError("window outside the telemetry trace")
        return p[i - 1] + (p[i] - p[i - 1]) * (x - t[i - 1]) / (t[i] - t[i - 1])
    lo, hi = bisect.bisect_right(t, start), bisect.bisect_left(t, end)
    xs = [start, *t[lo:hi], end]
    ys = [at(start), *p[lo:hi], at(end)]
    return sum((xs[k + 1] - xs[k]) * (ys[k] + ys[k + 1]) / 2 for k in range(len(xs) - 1)) / 1e9


def main(root):
    sessions = sorted(Path(root).glob("*/session_*"))
    if len(sessions) != 4:
        raise SystemExit(f"expected four sessions under {root}, found {len(sessions)}")
    results = {off: [] for off in OFFSETS_NS}
    worst, windows = 0.0, 0
    for sess in sessions:
        pred = json.loads((sess / "source" / "x1_frozen_predictions.json").read_text())["predictions"]
        choice = {(r, p["count"]): "cpu" if p[r + "_cpu_J"] < p[r + "_gpu_J"] else "gpu" for p in pred for r in RULES}
        archived = {(r["block"], int(r["count"]), r["processor"]): float(r["task_J"])
                    for r in csv.DictReader(open(sess / "trials.csv"))}
        for blk in sorted(sess.glob("block_*")):
            attempt = json.loads((blk / "complete.json").read_text())["attempt"]
            t, p = trace(blk / attempt / "telemetry.csv")
            block = str(int(blk.name.split("_")[1]))
            e = {}
            for w in csv.DictReader(open(blk / attempt / "windows.csv")):
                n, proc = int(w["count"]), w["processor"]
                for off in OFFSETS_NS:
                    e[(off, n, proc)] = energy(t, p, int(w["launch_ns"]) + off, int(w["exit_ns"]) + off)
                worst = max(worst, abs(e[(0, n, proc)] - archived[(block, n, proc)]))
                windows += 1
            counts = sorted({k[1] for k in e})
            for off in OFFSETS_NS:
                def cost(rule):
                    return sum(e[(off, n, choice[(rule, n)])] for n in counts)
                gpu = sum(e[(off, n, "gpu")] for n in counts)
                results[off].append((cost(RULES[0]) - gpu, cost(RULES[1]) - cost(RULES[0])))
    print(f"{windows} windows re-integrated, largest difference from archived energy {worst:.1e} J")
    print(f"{'shift':>8s} {'blocks':>7s} {'primary - GPU':>14s} {'intercept - primary':>20s} {'smallest block':>15s}")
    for off, v in results.items():
        print(f"{off / 1e6:+6.0f} ms {len(v):7d} {st.mean(a for a, _ in v):+12.3f} J {st.mean(b for _, b in v):+18.3f} J"
              f" {min(b for _, b in v):+13.3f} J")


if __name__ == "__main__":
    main(sys.argv[1])
