#!/usr/bin/env python3
"""T4 frozen analysis (PROTOCOL_T4.md). Standard library only.
Usage: python3 analyze_t4.py TRIALS_CSV OUT_JSON

Per block, precision and rung, the cost per item is (E(256) - E(16)) / 240 over process windows, for net
energy, gross energy and process time. Blocks are the units, six in total.
  E1 (primary, net, FP16): task over the synthetic call of the same block, geometric mean of block ratios with
     a t interval on the log scale. Consistent if inside [0.5, 2], inconsistent if wholly outside, unresolved
     otherwise or if any block ratio is not positive. Gross with the same rule, secondary.
  E2: FP16 minus FP32 task cost per image, paired over blocks (net, gross, time). FP16 saves if the interval
     lies below zero, costs more if above, unresolved otherwise.
  E3: share of the task outside the model call, (task - synthetic) / task, per precision; FP16 minus FP32
     paired. The share grows at FP16 if the interval lies above zero (gross primary for E3, net reported).
  E4: ln(task / synthetic) at FP16 minus the same at FP32, paired (gross primary, net reported). The synthetic
     forecast misses by more at FP16 if the interval lies above zero.
Also reported: the FP32 ratios next to the T2 and T3 values, and every per block value.
"""
import csv
import json
import math
from statistics import mean, stdev
import sys

LOW, HIGH = 16, 256
BAND = (0.5, 2.0)
T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622}
KEYS = {"net": "net_J", "gross": "gross_J", "time": "process_s"}


def interval(v):
    m = mean(v)
    if len(v) < 2:
        return dict(n=len(v), mean=m, low=None, high=None)
    h = T975[len(v) - 1] * stdev(v) / math.sqrt(len(v))
    return dict(n=len(v), mean=m, sd=stdev(v), low=m - h, high=m + h)


def ratio_interval(r):
    if any(x <= 0 for x in r):
        return dict(n=len(r), geometric_mean=None, low=None, high=None, nonpositive=sum(x <= 0 for x in r))
    i = interval([math.log(x) for x in r])
    return dict(n=len(r), geometric_mean=math.exp(i["mean"]),
                low=math.exp(i["low"]) if i["low"] is not None else None,
                high=math.exp(i["high"]) if i["high"] is not None else None, nonpositive=0)


def band(ri):
    if ri["geometric_mean"] is None or ri["low"] is None:
        return "unresolved"
    if BAND[0] <= ri["low"] and ri["high"] <= BAND[1]:
        return "consistent"
    if ri["high"] < BAND[0] or ri["low"] > BAND[1]:
        return "inconsistent"
    return "unresolved"


def sign(i, below="below zero", above="above zero"):
    if i["low"] is None:
        return "unresolved"
    return below if i["high"] < 0 else above if i["low"] > 0 else "unresolved"


def run(trials, out):
    rows = list(csv.DictReader(open(trials, newline="")))
    cost = {}
    for b in sorted({int(r["block"]) for r in rows}):
        for p in ("fp32", "fp16"):
            for g in ("synthetic", "task"):
                sel = {int(r["count"]): r for r in rows if int(r["block"]) == b and r["precision"] == p and r["rung"] == g}
                if LOW in sel and HIGH in sel:
                    cost[(b, p, g)] = {k: (float(sel[HIGH][c]) - float(sel[LOW][c])) / (HIGH - LOW) for k, c in KEYS.items()}
    blocks = sorted({b for b, p, g in cost if all((b, q, h) in cost for q in ("fp32", "fp16") for h in ("synthetic", "task"))})
    res = dict(blocks=blocks, per_block={f"{b}_{p}_{g}": v for (b, p, g), v in cost.items()}, cost={}, ratio={})
    for p in ("fp32", "fp16"):
        for g in ("synthetic", "task"):
            res["cost"][f"{p}_{g}"] = {k: interval([cost[(b, p, g)][k] for b in blocks]) for k in KEYS}
        for k in ("net", "gross"):
            ri = ratio_interval([cost[(b, p, "task")][k] / cost[(b, p, "synthetic")][k] for b in blocks])
            ri["decision"] = band(ri)
            res["ratio"][f"{p}_{k}"] = ri
    res["E1_fp16_net"] = res["ratio"]["fp16_net"]
    res["E1_fp16_gross_secondary"] = res["ratio"]["fp16_gross"]
    res["E2_fp16_minus_fp32_task"] = {}
    for k in KEYS:
        i = interval([cost[(b, "fp16", "task")][k] - cost[(b, "fp32", "task")][k] for b in blocks])
        i["decision"] = sign(i, "FP16 lower", "FP16 higher")
        res["E2_fp16_minus_fp32_task"][k] = i
    res["E3_outside_share"] = {}
    for k in ("gross", "net"):
        share = {p: [1 - cost[(b, p, "synthetic")][k] / cost[(b, p, "task")][k] for b in blocks] for p in ("fp32", "fp16")}
        i = interval([s16 - s32 for s16, s32 in zip(share["fp16"], share["fp32"])])
        i["decision"] = sign(i, "share smaller at FP16", "share grows at FP16")
        res["E3_outside_share"][k] = dict(fp32=interval(share["fp32"]), fp16=interval(share["fp16"]), difference=i,
                                          primary=k == "gross")
    res["E4_log_ratio_difference"] = {}
    for k in ("gross", "net"):
        d = []
        for b in blocks:
            r16 = cost[(b, "fp16", "task")][k] / cost[(b, "fp16", "synthetic")][k]
            r32 = cost[(b, "fp32", "task")][k] / cost[(b, "fp32", "synthetic")][k]
            d.append(math.log(r16) - math.log(r32) if r16 > 0 and r32 > 0 else float("nan"))
        if any(math.isnan(x) for x in d):
            res["E4_log_ratio_difference"][k] = dict(decision="unresolved", note="nonpositive block ratio")
            continue
        i = interval(d)
        i["decision"] = sign(i, "forecast misses less at FP16", "forecast misses more at FP16")
        i["ratio_of_ratios"] = math.exp(i["mean"])
        i["primary"] = k == "gross"
        res["E4_log_ratio_difference"][k] = i
    res["reference_values"] = dict(T2_T3_tensorrt_fp32_net_ratio="1.09 (paper, same block)",
                                   paper_tensorrt_fp32_gross_ratio=1.59)
    json.dump(res, open(out, "w"), indent=1)
    e1 = res["E1_fp16_net"]
    print(f"E1 FP16 task / synthetic, net: {e1['geometric_mean']:.3f} [{e1['low']:.3f}, {e1['high']:.3f}] {e1['decision']}")
    for p in ("fp32", "fp16"):
        for k in ("net", "gross"):
            r = res["ratio"][f"{p}_{k}"]
            print(f"  {p} {k:5s} ratio {r['geometric_mean']:.3f} [{r['low']:.3f}, {r['high']:.3f}]")
    for k, i in res["E2_fp16_minus_fp32_task"].items():
        print(f"E2 FP16 - FP32 task {k:5s} {i['mean']:+.4f} [{i['low']:+.4f}, {i['high']:+.4f}] {i['decision']}")
    for k, v in res["E3_outside_share"].items():
        print(f"E3 outside share {k:5s} FP32 {v['fp32']['mean']:.3f}, FP16 {v['fp16']['mean']:.3f}, {v['difference']['decision']}")
    for k, i in res["E4_log_ratio_difference"].items():
        if "mean" in i:
            print(f"E4 {k:5s} ratio FP16 / ratio FP32 {i['ratio_of_ratios']:.3f}, {i['decision']}")
    return res


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
