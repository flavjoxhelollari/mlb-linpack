#!/usr/bin/env python3
"""Print the four headline results of the paper from the outputs of reproduce.sh and check them.

    python3 -I analysis/headlines.py build/reproduce

Reads what the earlier steps of reproduce.sh wrote: the frozen G2 and T2 analyses, the K5 summary and the
processor table. Each value is printed at the precision the paper reports and compared with the paper.
Exit status 0 means every value matches. Standard library only.
"""
import csv
import json
from pathlib import Path
import re
import statistics
import sys


def check(label, got, expected):
    ok = got == expected
    print(f"  {label}: {got}" + ("" if ok else f"   PAPER: {expected}   MISMATCH"))
    return ok


def main(work):
    work = Path(work)
    ok = True

    print("1. CUDA Graph grouping, Jetson, q=2 against q=64, total module energy per update (Section 5.1, Table 4)")
    g2 = json.loads((work / "g2" / "g2_summary.json").read_text())
    p = g2["primary_session_level"]["gross_uJ"]
    low_q = []
    for session in sorted((work / "g2" / "extracted").glob("*/*")):
        values = [float(r["gross_uJ"]) for f in session.glob("block_*/slopes.csv")
                  for r in csv.DictReader(f.open()) if int(r["q"]) == 2]
        low_q.append(statistics.fmean(values))
    blocks = list(csv.DictReader((work / "g2" / "g2_blocks.csv").open()))
    saved = sum(float(b["gross_uJ"]) > 0 for b in blocks)
    ok &= check("saving", f"{p['mean']:.2f} uJ [{p['low']:.2f}, {p['high']:.2f}]", "10.49 uJ [6.84, 14.15]")
    ok &= check("share of q=2 energy", f"{100 * p['mean'] / statistics.fmean(low_q):.1f}%", "4.9%")
    ok &= check("blocks that saved total energy", f"{saved} of {len(blocks)}", "12 of 12")

    print("2. Kria KV260, one request every 10 s, 0.67 minus 1.33 GHz (Section 5.1, Fig. 3)")
    k5 = (work / "kria_periodic.txt").read_text()
    period = re.search(r"energy per period: (\S+) J \[(\S+), (\S+)\]", k5).groups()
    share = re.search(r"relative difference per period: (\S+)% \[(\S+), (\S+)\]", k5).groups()
    ok &= check("energy per period", "{} J [{}, {}]".format(*period), "-0.200 J [-0.243, -0.157]")
    ok &= check("relative", "{}% [{}, {}]".format(*share), "-0.41% [-0.49, -0.32]")

    print("3. YOLO11n detector, FP32, task over synthetic forecast, energy above idle (Section 5.2)")
    t2 = json.loads((work / "t2" / "t2_result.json").read_text())
    paths = {"cpu1": "CPU, 1 thread", "cpu4": "CPU, 4 threads", "gpu": "TensorRT GPU"}
    ratios = {k: t2["F2"][k]["net"]["task_over_forecast"]["geometric_mean"] for k in paths}
    for k, name in paths.items():
        r = t2["F2"][k]["net"]["task_over_forecast"]
        print(f"  {name}: {r['geometric_mean']:.3f} [{r['low']:.3f}, {r['high']:.3f}], {t2['F2'][k]['net']['decision']}")
    ok &= check("range over the three paths", f"{min(ratios.values()):.2f} to {max(ratios.values()):.2f}", "0.97 to 1.09")
    ok &= check("largest convolution x 13.74, task over forecast",
                ", ".join(f"{t2['F1'][k]['net']['task_over_forecast']['geometric_mean']:.2f}" for k in paths),
                "1.58, 1.52, 2.63")

    print("4. Processor selection, energy of each rule's choices per seven requests (Section 5.3, Table 8)")
    table = (work / "processor_table.txt").read_text()
    energy = {name: float(re.search(rf"^{re.escape(name)}\s.*\s(\S+)$", table, re.M).group(1))
              for name in ("Always GPU", "Mean outside loop, primary", "Loop intercept")}
    shift = re.search(r"^\s+\+0 ms\s+\d+\s+(\S+) J\s+(\S+) J", (work / "timing_shift.txt").read_text(), re.M).groups()
    ok &= check("primary rule", f"{energy['Mean outside loop, primary']:.2f} J", "35.41 J")
    ok &= check("loop intercept rule", f"{energy['Loop intercept']:.2f} J", "37.14 J")
    ok &= check("always GPU", f"{energy['Always GPU']:.2f} J", "35.12 J")
    ok &= check("loop intercept minus primary", f"{shift[1]} J", "+1.731 J")

    print("All headline values match the paper." if ok else "Some values differ from the paper.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
