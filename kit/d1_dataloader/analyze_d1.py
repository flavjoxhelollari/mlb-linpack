#!/usr/bin/env python3
"""D1 analysis (PROTOCOL_D1.md). Frozen with the protocol at the first launch.

Usage: python3 analyze_d1.py RESULTS_DIR [RESULTS_DIR ...] [--out OUT_DIR]
Each RESULTS_DIR is an extracted MLB_D1_<board>_results folder holding trials.csv. Writes d1_summary.json and
d1_paired.csv (one row per path and block).
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from campaign_io import T95  # noqa: E402

# Frozen forecast: the DataLoader increment of L1 (Supplementary Table S3), loop energy above idle per update.
FORECAST_uJ = {"pi_cpu": 1296.0, "jetson_cpu": 2111.0, "jetson_cuda": 2970.0}
SCALE = (0.5, 2.0)
# T1 training process energy above idle (J, Table V): one process of 2,800 updates from prepared features.
T1_PROCESS_J = {"pi_cpu": 7.90, "jetson_cpu": 14.8, "jetson_cuda": 21.0}


def interval(values):
    n = len(values)
    m = mean(values)
    if n < 2:
        return m, None, None
    h = T95[n] * stdev(values) / math.sqrt(n)
    return m, m - h, m + h


def geo(ratios):
    if any(r <= 0 for r in ratios):
        return None, None, None
    m, lo, hi = interval([math.log(r) for r in ratios])
    return math.exp(m), (math.exp(lo) if lo is not None else None), (math.exp(hi) if hi is not None else None)


def load(folder):
    board = "jetson" if "jetson" in Path(folder).name else "pi"
    out = []
    for r in csv.DictReader((Path(folder) / "trials.csv").open(newline="")):
        units = int(r["units"])
        out.append(dict(path=f"{board}_{r['device']}", arm=r["arm"], block=int(r["block"]),
                        net_uJ=float(r["loop_net_J"]) / units * 1e6, gross_uJ=float(r["loop_gross_J"]) / units * 1e6,
                        time_us=float(r["loop_s"]) / units * 1e6, power_W=float(r["loop_gross_J"]) / float(r["loop_s"]),
                        process_net_J=float(r["process_net_J"]), process_gross_J=float(r["process_gross_J"]),
                        process_s=float(r["process_s"]),
                        weight_diff=float(r["weight_diff_between_arms"]), accuracy=float(r["test_accuracy"])))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="+")
    p.add_argument("--out", type=Path, default=Path("."))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = [r for f in a.results for r in load(f)]
    summary, paired = {}, []
    quantities = ("net_uJ", "gross_uJ", "time_us", "process_net_J", "process_gross_J", "process_s")
    for path in sorted({r["path"] for r in data}):
        get = {(r["arm"], r["block"]): r for r in data if r["path"] == path}
        blocks = sorted(b for (arm, b) in get if arm == "loader" and ("sliced", b) in get)
        s = summary[path] = dict(blocks=len(blocks), arms={}, saving={})
        for arm in ("loader", "sliced"):
            s["arms"][arm] = {q: interval([get[(arm, b)][q] for b in blocks]) for q in quantities + ("power_W",)}
        for b in blocks:
            row = dict(path=path, block=b)
            for q in quantities:
                row[f"saving_{q}"] = get[("loader", b)][q] - get[("sliced", b)][q]
            row["weight_diff"] = get[("loader", b)]["weight_diff"]
            paired.append(row)
        for q in quantities:
            d = [get[("loader", b)][q] - get[("sliced", b)][q] for b in blocks]
            m, lo, hi = interval(d)
            share = geo([get[("sliced", b)][q] / get[("loader", b)][q] for b in blocks])
            s["saving"][q] = dict(mean=m, lo=lo, hi=hi, all_blocks_positive=all(x > 0 for x in d),
                                  sliced_over_loader=share)
        # Primary: loop energy above idle per update, loader minus sliced, resolved if the interval excludes zero.
        prim = s["saving"]["net_uJ"]
        s["primary_resolved_saving"] = bool(prim["lo"] is not None and prim["lo"] > 0)
        # Frozen forecast: the L1 DataLoader increment. Measured over forecast, from the paired savings.
        f = FORECAST_uJ.get(path)
        if f:
            m, lo, hi = prim["mean"], prim["lo"], prim["hi"]
            s["forecast_uJ"] = f
            s["measured_over_forecast"] = (m / f, lo / f if lo is not None else None, hi / f if hi is not None else None)
            s["within_factor_two"] = bool(lo is not None and lo / f >= SCALE[0] and hi / f <= SCALE[1])
        # Translation to one T1 training process (2,800 updates), from the loop saving per update.
        if path in T1_PROCESS_J:
            per_run = [x * 2800 / 1e6 for x in (prim["mean"], prim["lo"], prim["hi"])]
            s["saving_per_T1_process_J"] = per_run
            s["share_of_T1_process"] = [x / T1_PROCESS_J[path] for x in per_run]
        s["max_weight_diff_between_arms"] = max(get[("loader", b)]["weight_diff"] for b in blocks)
    with (a.out / "d1_paired.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in paired for k in r)))
        w.writeheader()
        w.writerows(paired)
    (a.out / "d1_summary.json").write_text(json.dumps(summary, indent=1))
    for path, s in summary.items():
        n, g = s["saving"]["net_uJ"], s["saving"]["process_net_J"]
        print(f"\n{path}, {s['blocks']} blocks, arms differ in weights by at most {s['max_weight_diff_between_arms']:.2g}")
        for arm in ("loader", "sliced"):
            v = s["arms"][arm]
            print(f"  {arm:7s} loop {v['net_uJ'][0]:9.1f} uJ above idle, {v['gross_uJ'][0]:9.1f} uJ total, "
                  f"{v['time_us'][0]:8.1f} us per update")
        print(f"  saving per update above idle {n['mean']:+.1f} uJ [{n['lo']:+.1f}, {n['hi']:+.1f}], "
              f"sliced/loader {n['sliced_over_loader'][0]:.3f}")
        if "saving_per_T1_process_J" in s:
            j, sh = s["saving_per_T1_process_J"], s["share_of_T1_process"]
            print(f"  per T1 training process {j[0]:.2f} J [{j[1]:.2f}, {j[2]:.2f}], "
                  f"{100 * sh[0]:.0f}% [{100 * sh[1]:.0f}, {100 * sh[2]:.0f}] of its energy above idle in T1")
        if "measured_over_forecast" in s:
            mo = s["measured_over_forecast"]
            print(f"  measured over forecast {mo[0]:.2f} [{mo[1]:.2f}, {mo[2]:.2f}], within a factor of two: "
                  f"{s['within_factor_two']}")


if __name__ == "__main__":
    main()
