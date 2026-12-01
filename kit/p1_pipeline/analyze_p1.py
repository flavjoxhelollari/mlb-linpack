#!/usr/bin/env python3
"""P1 frozen analysis (PROTOCOL_P1.md). Standard library only.

Per block and rung, the marginal cost of one pass over the 54 logs is (E(3) - E(1)) / 2 over process
windows, for net energy, gross energy and process time, and per window it is that cost / 9,180.
  PF1, primary    forecast = the T1 Pi inference pass (prepared features, 2,040 windows) scaled to 9,180
                  windows. Decided on net: consistent if the 95% interval of measured over forecast lies
                  in [0.5, 2], inconsistent if wholly outside, unresolved otherwise.
  PF2             the model step alone, pipeline minus features, against the same forecast, same rule.
  Shares          parse, windowing and features, and model step as shares of the pipeline pass.
Ratios are geometric means of block ratios with log scale t intervals (T1 convention); a ratio with a
nonpositive block value is unresolved and reported as an arithmetic mean.
Usage: python3 analyze_p1.py TRIALS_CSV OUT_JSON
"""
import csv
import json
import math
from pathlib import Path
import sys
from statistics import mean, stdev

WINDOWS = 9180
T1_PI_PASS = dict(net=0.2890234481890646, gross=1.3104809379309699, time=0.5849149741649999)   # J or s per 2,040 windows
FORECAST = {k: v * WINDOWS / 2040 for k, v in T1_PI_PASS.items()}                                # per pass of 9,180
BAND = (0.5, 2.0)
KEYS = {"net": "net_J", "gross": "gross_J", "time": "process_s"}
T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622}


def interval(v):
    m = mean(v)
    if len(v) < 2:
        return dict(n=len(v), mean=m, low=None, high=None)
    h = T975[len(v) - 1] * stdev(v) / math.sqrt(len(v))
    return dict(n=len(v), mean=m, sd=stdev(v), low=m - h, high=m + h)


def ratio_interval(r):
    if any(x <= 0 for x in r):
        return dict(n=len(r), geometric_mean=None, low=None, high=None, arithmetic_mean=mean(r),
                    nonpositive_blocks=sum(x <= 0 for x in r))
    i = interval([math.log(x) for x in r])
    return dict(n=len(r), geometric_mean=math.exp(i["mean"]), low=math.exp(i["low"]) if i["low"] is not None else None,
                high=math.exp(i["high"]) if i["high"] is not None else None, nonpositive_blocks=0)


def decide(ri):
    if ri["geometric_mean"] is None or ri["low"] is None:
        return "unresolved"
    if BAND[0] <= ri["low"] and ri["high"] <= BAND[1]:
        return "consistent"
    if ri["high"] < BAND[0] or ri["low"] > BAND[1]:
        return "inconsistent"
    return "unresolved"


def run(trials_csv, out_json=None):
    rows = list(csv.DictReader(open(trials_csv)))
    per = {}
    for r in rows:
        per.setdefault((int(r["block"]), r["rung"]), {})[int(r["passes"])] = r
    blocks = sorted({b for b, _ in per})
    m = {}
    for (b, rung), d in per.items():
        if sorted(d) != [1, 3]:
            raise ValueError(f"block {b} {rung}: needs passes 1 and 3")
        m[(b, rung)] = {k: (float(d[3][c]) - float(d[1][c])) / 2 for k, c in KEYS.items()}
        m[(b, rung)].update({f"once_{k}": float(d[1][c]) for k, c in KEYS.items()})
    res = dict(blocks=len(blocks), windows=WINDOWS, forecast_per_pass=FORECAST, per_pass={}, PF1={}, PF2={}, shares={})
    for rung in ("parse", "features", "pipeline"):
        res["per_pass"][rung] = {k: interval([m[(b, rung)][k] for b in blocks]) for k in
                                 ("net", "gross", "time", "once_net", "once_gross", "once_time")}
    for k in ("net", "gross", "time"):
        pipe = [m[(b, "pipeline")][k] for b in blocks]
        model = [m[(b, "pipeline")][k] - m[(b, "features")][k] for b in blocks]
        r1 = ratio_interval([x / FORECAST[k] for x in pipe])
        r2 = ratio_interval([x / FORECAST[k] for x in model])
        res["PF1"][k] = dict(ratio=r1, decision=decide(r1))
        res["PF2"][k] = dict(model_step=interval(model), ratio=r2, decision=decide(r2))
        res["shares"][k] = dict(
            parse=interval([m[(b, "parse")][k] / m[(b, "pipeline")][k] for b in blocks]),
            windows_and_features=interval([(m[(b, "features")][k] - m[(b, "parse")][k]) / m[(b, "pipeline")][k] for b in blocks]),
            model_step=interval([(m[(b, "pipeline")][k] - m[(b, "features")][k]) / m[(b, "pipeline")][k] for b in blocks]))
        res["per_pass"]["pipeline"][f"{k}_per_window"] = interval([x / WINDOWS for x in pipe])
    res["decisions"] = {"PF1_net": res["PF1"]["net"]["decision"], "PF1_gross": res["PF1"]["gross"]["decision"],
                        "PF2_net": res["PF2"]["net"]["decision"], "PF2_gross": res["PF2"]["gross"]["decision"]}
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(decisions=res["decisions"], PF1_net=res["PF1"]["net"]["ratio"],
                          shares_net={k: v["mean"] for k, v in res["shares"]["net"].items()}), indent=1), flush=True)
    return res


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
