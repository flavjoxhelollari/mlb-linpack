#!/usr/bin/env python3
"""Kria K5: energy per 10 s request period at 0.67 and 1.33 GHz, from the archived K5 results folder.

Usage: python3 -I analysis/kria_k5_summary.py EXTRACTED_K5_FOLDER

Reads integrated_requests.csv of every unit (block and clock), averages its 24 scored requests, and pairs the
two clocks within each block. Prints the paired difference per period (0.67 minus 1.33 GHz) with its 95% t
interval over the eight blocks, the energy and duration of the active window, energy above each clock's own
idle during the request and the power between requests. Standard library only.
"""
import csv
import math
from pathlib import Path
from statistics import mean, stdev
import sys

T975 = {7: 2.364624251592785}   # t quantile, 7 degrees of freedom
CLOCKS = {"666MHz": "0.67 GHz", "1333MHz": "1.33 GHz"}


def interval(values):
    m = mean(values)
    h = T975[len(values) - 1] * stdev(values) / math.sqrt(len(values))
    return m, m - h, m + h


def main():
    root = Path(sys.argv[1])
    root = next(root.glob("k5_kria_experiment_*"), root)
    units = {}
    for folder in sorted(root.glob("block_*_*MHz")):
        _, block, clock = folder.name.split("_")
        rows = list(csv.DictReader((folder / "integrated_requests.csv").open(newline="")))
        units[(int(block), clock)] = {k: mean(float(r[k]) for r in rows)
                                      for k in ("period_J", "active_J", "active_s", "active_above_idle_J", "between_W")}
    blocks = sorted(b for b, c in units if c == "666MHz" and (b, "1333MHz") in units)
    print(f"K5, {len(blocks)} paired blocks, 24 scored requests per unit")
    for clock, label in CLOCKS.items():
        u = [units[(b, clock)] for b in blocks]
        print(f"  {label}: period {mean(x['period_J'] for x in u):.3f} J, active window {mean(x['active_s'] for x in u):.3f} s "
              f"and {mean(x['active_J'] for x in u):.3f} J, power between requests {mean(x['between_W'] for x in u):.3f} W")
    for key, name, unit in (("period_J", "energy per period", "J"), ("active_J", "energy during the request", "J"),
                            ("active_above_idle_J", "energy above own idle during the request", "J")):
        d = [units[(b, "666MHz")][key] - units[(b, "1333MHz")][key] for b in blocks]
        m, lo, hi = interval(d)
        print(f"  0.67 minus 1.33 GHz, {name}: {m:+.3f} {unit} [{lo:+.3f}, {hi:+.3f}]")
    p = [(units[(b, "666MHz")]["period_J"] - units[(b, "1333MHz")]["period_J"]) / units[(b, "1333MHz")]["period_J"] * 100
         for b in blocks]
    m, lo, hi = interval(p)
    print(f"  relative difference per period: {m:+.2f}% [{lo:+.2f}, {hi:+.2f}], prespecified margin +/-2%")


if __name__ == "__main__":
    main()
