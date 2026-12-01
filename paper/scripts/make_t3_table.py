#!/usr/bin/env python3
"""Rows of Table 8 from data/t3/t3_result.json, the output of t3_detector/analyze_t3.py on the three T3 session archives."""
import json
from pathlib import Path

r = json.loads((Path(__file__).resolve().parents[1] / "data/t3/t3_result.json").read_text())
name = {"cpu1": "PyTorch CPU, 1 thread", "cpu4": "PyTorch CPU, 4 threads", "gpu": "TensorRT GPU"}
f2 = lambda x: f"{x:.2f}"  # noqa: E731
f3 = lambda x: f"{x:+.3f}".replace("+0.000", "0.000").replace("-", "$-$") if x < 0 else (f"{x:.3f}" if x >= 0 else "")  # noqa: E731
for c in ("cpu1", "cpu4", "gpu"):
    v = r["paths"][c]["net"]
    a, b, d = v["task_over_independent"], v["task_over_same_block"], v["abs_log_error_difference"]
    sign = lambda x: ("$-$" + f"{abs(x):.3f}") if x < 0 else (f"$+${x:.3f}" if x > 0 else "0.000")  # noqa: E731
    print(f"{name[c]} & {f2(a['geometric_mean'])} [{f2(a['low'])}, {f2(a['high'])}] & {f2(b['geometric_mean'])} [{f2(b['low'])}, {f2(b['high'])}]"
          f" & {sign(d['mean'])} [{sign(d['low'])}, {sign(d['high'])}] \\\\")
    print("   exact:", a["geometric_mean"], a["low"], a["high"], "|", b["geometric_mean"], b["low"], b["high"], "|", d["mean"], d["low"], d["high"])
