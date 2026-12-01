#!/usr/bin/env python3
"""T2 frozen analysis (PROTOCOL_T2.md). Standard library only.

Per block, candidate and rung, the marginal cost per item is (E(high) - E(low)) / (high - low) over process
windows, for energy above idle (net), gross energy and time. Items: one layer execution, one synthetic
inference, one task image. Forecasts of the task cost per image, fixed before data:
  F1  reference multiple   layer cost x 13.7352 (conv MACs of YOLO11n / MACs of the layer), reported
  F2  scale                synthetic cost per inference, decided on net, gross reported with the same rule
  F3  ranking              order of candidates by synthetic cost, decided per pair on the task contrast
Ratios are geometric means of block ratios with t intervals on the log scale (T1 convention). F2 is
consistent if the interval lies in [0.5, 2], inconsistent if wholly outside, unresolved otherwise, and
unresolved if any block ratio is not positive.
Usage: python3 analyze_t2.py TRIALS_CSV OUT_JSON
"""
import csv
import json
import math
from pathlib import Path
import sys
from statistics import mean, stdev

CANDIDATES = ("cpu1", "cpu4", "gpu")
RUNGS = ("layer", "synthetic", "task")
MAC_RATIO = 3240531200 / 235929600      # 13.7352
BAND = (0.5, 2.0)
KEYS = {"net": "net_J", "gross": "gross_J", "time": "process_s"}
T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622,
        10: 2.2281, 11: 2.2010}


def interval(v):
    m = mean(v)
    if len(v) < 2:
        return dict(n=len(v), mean=m, low=None, high=None)
    h = T975[len(v) - 1] * stdev(v) / math.sqrt(len(v))
    return dict(n=len(v), mean=m, sd=stdev(v), low=m - h, high=m + h)


def ratio_interval(r):
    if any(x <= 0 for x in r):
        return dict(n=len(r), geometric_mean=None, low=None, high=None, nonpositive_blocks=sum(x <= 0 for x in r),
                    arithmetic_mean=mean(r))
    i = interval([math.log(x) for x in r])
    return dict(n=len(r), geometric_mean=math.exp(i["mean"]), low=math.exp(i["low"]) if i["low"] is not None else None,
                high=math.exp(i["high"]) if i["high"] is not None else None, nonpositive_blocks=0)


def band_decision(ri):
    if ri["geometric_mean"] is None or ri["low"] is None:
        return "unresolved"
    if BAND[0] <= ri["low"] and ri["high"] <= BAND[1]:
        return "consistent"
    if ri["high"] < BAND[0] or ri["low"] > BAND[1]:
        return "inconsistent"
    return "unresolved"


def marginals(rows):
    """{(block, candidate, rung): {net, gross, time}} per item."""
    out = {}
    groups = {}
    for r in rows:
        groups.setdefault((int(r["block"]), r["candidate"], r["rung"]), []).append(r)
    for key, g in groups.items():
        counts = sorted({int(r["count"]) for r in g})
        if len(counts) != 2 or len(g) != 2:
            raise ValueError(f"block {key} needs one process at each of two counts, found {len(g)}")
        lo, hi = (next(r for r in g if int(r["count"]) == c) for c in counts)
        out[key] = {k: (float(hi[col]) - float(lo[col])) / (counts[1] - counts[0]) for k, col in KEYS.items()}
    return out


def run(trials_csv, out_json=None):
    rows = list(csv.DictReader(open(trials_csv)))
    m = marginals(rows)
    blocks = sorted({k[0] for k in m})
    res = dict(blocks=len(blocks), mac_ratio=MAC_RATIO, per_item={}, F1={}, F2={}, outside_model={}, F3={})
    for c in CANDIDATES:
        if not all((b, c, r) in m for b in blocks for r in RUNGS):
            raise ValueError(f"candidate {c} lacks a rung in some block")
        res["per_item"][c] = {r: {k: interval([m[(b, c, r)][k] for b in blocks]) for k in KEYS} for r in RUNGS}
        res["F1"][c], res["F2"][c], res["outside_model"][c] = {}, {}, {}
        for k in ("net", "gross", "time"):
            task = [m[(b, c, "task")][k] for b in blocks]
            f1 = [MAC_RATIO * m[(b, c, "layer")][k] for b in blocks]
            f2 = [m[(b, c, "synthetic")][k] for b in blocks]
            res["F1"][c][k] = dict(forecast=interval(f1), task_over_forecast=ratio_interval([t / f for t, f in zip(task, f1)]))
            ri = ratio_interval([t / f for t, f in zip(task, f2)])
            res["F2"][c][k] = dict(forecast=interval(f2), task_over_forecast=ri, decision=band_decision(ri))
            res["outside_model"][c][k] = interval([t - f for t, f in zip(task, f2)])
    for k in ("net", "gross"):
        syn = {c: res["per_item"][c]["synthetic"][k]["mean"] for c in CANDIDATES}
        lay = {c: res["per_item"][c]["layer"][k]["mean"] for c in CANDIDATES}
        pairs = {}
        for i, a in enumerate(CANDIDATES):
            for bname in CANDIDATES[i + 1:]:
                d = interval([m[(b, a, "task")][k] - m[(b, bname, "task")][k] for b in blocks])
                predicted = "lower" if syn[a] < syn[bname] else "higher"
                layer_predicted = "lower" if MAC_RATIO * lay[a] < MAC_RATIO * lay[bname] else "higher"
                if d["low"] is not None and d["high"] < 0:
                    measured = "lower"
                elif d["low"] is not None and d["low"] > 0:
                    measured = "higher"
                else:
                    measured = "unresolved"
                pairs[f"{a}_minus_{bname}"] = dict(
                    task_contrast=d, synthetic_predicts=predicted, layer_predicts=layer_predicted, measured=measured,
                    decision="unresolved" if measured == "unresolved" else ("confirmed" if measured == predicted else "refuted"),
                    layer_agrees=None if measured == "unresolved" else measured == layer_predicted)
        res["F3"][k] = pairs
    res["decisions"] = {"F2_net": {c: res["F2"][c]["net"]["decision"] for c in CANDIDATES},
                        "F2_gross": {c: res["F2"][c]["gross"]["decision"] for c in CANDIDATES},
                        "F3_gross": {p: v["decision"] for p, v in res["F3"]["gross"].items()},
                        "F3_net": {p: v["decision"] for p, v in res["F3"]["net"].items()}}
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=1))
        write_table(res, Path(out_json).with_name("t2_table.tex"))
    print(json.dumps(res["decisions"], indent=1), flush=True)
    return res


def write_table(res, path):
    f = lambda v, d=2: "--" if v is None else f"{v:.{d}f}".replace("-", "$-$")  # noqa: E731
    lines = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrr@{}}", r"\toprule",
             r"Candidate & Task (J/image) & Synthetic & Task/synthetic & Layer multiple & Task/layer \\", r"\midrule"]
    for c in CANDIDATES:
        t = res["per_item"][c]["task"]["net"]["mean"]
        f2, f1 = res["F2"][c]["net"], res["F1"][c]["net"]
        r2, r1 = f2["task_over_forecast"], f1["task_over_forecast"]
        lines.append(f"{c} & {f(t, 3)} & {f(f2['forecast']['mean'], 3)} & {f(r2['geometric_mean'])} [{f(r2['low'])}, {f(r2['high'])}]"
                     f" & {f(f1['forecast']['mean'], 3)} & {f(r1['geometric_mean'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
