#!/usr/bin/env python3
"""X1 figure: SQ192 whole process energy near the CPU/GPU crossover, Jetson 15 W, 24 blocks in four boots.

  (a) CPU minus GPU process energy against count: block means with nominal 95% block intervals, boot
      means, the forecasts frozen before acquisition, and the crossover fitted in each boot.
  (b) Decision cost of each rule minus that of always GPU, with block and boot level 95% intervals.
  (c) GPU energy outside the loop: the first GPU process of each boot against the scored processes.

Usage:  python scripts/make_x1_figure.py [--out .]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t as t_dist

from make_ieee_figures import WIDE, CPU, GPU, INK, GREY, RED, ci, panel, save

D = Path(__file__).resolve().parents[1] / "data"
MODELS = (("M1_frozen_eq11", "Mean outside loop, primary", INK, "-"),
          ("M3_median_outside", "Median outside loop", CPU, "--"),
          ("M2_loop_intercept", "Loop intercept", GPU, ":"),
          ("B1_affine_energy", "Direct affine fit", GREY, "-."))


def interval(v):
    v = np.asarray(v, float)
    h = t_dist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1])
    out = parser.parse_args().out
    frozen = json.loads((D / "x1_frozen_predictions.json").read_text())
    summary = json.loads((D / "x1_summary.json").read_text())
    counts = frozen["counts"]
    choice = {p["count"]: p for p in frozen["predictions"]}
    trials = list(csv.DictReader(open(D / "x1_trials.csv")))
    energy = {((r["session"], r["block"]), int(r["count"]), r["processor"]): float(r["task_J"]) for r in trials}
    blocks = sorted({b for b, _, _ in energy})
    boots = sorted({b[0] for b in blocks})

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDE, 2.35), gridspec_kw=dict(
        width_ratios=(1.5, 1.05, 0.8), wspace=0.45, left=0.065, right=0.99, top=0.88, bottom=0.2))

    k = np.array(counts) / 1000
    for key, label, col, ls in MODELS:
        a.plot(k, [choice[n][f"{key}_cpu_J"] - choice[n][f"{key}_gpu_J"] for n in counts],
               ls=ls, color=col, lw=0.9, label=label, zorder=2)
    for x, n in zip(k, counts):
        d = [energy[bl, n, "cpu"] - energy[bl, n, "gpu"] for bl in blocks]
        m, h = ci(d)
        a.errorbar(x, m, yerr=h, fmt="o", ms=3.0, color=RED, capsize=1.6, lw=0.9, zorder=4)
        bm = [np.mean([energy[bl, n, "cpu"] - energy[bl, n, "gpu"] for bl in blocks if bl[0] == s]) for s in boots]
        a.scatter(np.full(4, x + 1.6), bm, s=5, facecolor="white", edgecolor=GREY, lw=0.6, zorder=3)
        if n in (32000, 40000):  # the two counts where the primary rule differs from always GPU
            a.annotate(f"{m:+.3f} J", (x, m), xytext=(5, -9) if m < 0 else (-4, 7), textcoords="offset points",
                       ha="left" if m < 0 else "right", fontsize=5.5, color=RED, zorder=6)
    per_boot = summary["boot_level"]["crossover_by_boot"]
    a.axhline(0, color=INK, lw=0.55, zorder=1)
    a.plot(np.array(per_boot) / 1000, np.zeros(4), "|", color=RED, ms=7, mew=1.0, zorder=5)
    a.set_xlim(26, 100)
    a.set_ylim(-1.05, 3.4)
    a.set_xticks(k, [f"{int(x)}" for x in k])
    a.set_xlabel("Inferences per process (thousands)")
    a.set_ylabel("CPU $-$ GPU process energy (J)")
    first = a.legend(loc="upper left", fontsize=5.5, frameon=False, handlelength=2.2, borderaxespad=0.2)
    a.add_artist(first)
    from matplotlib.lines import Line2D
    marks = [Line2D([], [], marker="o", color=RED, ls="none", ms=3, label="Block mean, 95% interval"),
             Line2D([], [], marker="o", mfc="white", mec=GREY, ls="none", ms=3, label="Boot mean"),
             Line2D([], [], marker="|", color=RED, ls="none", ms=6, mew=1.0, label="Crossover fitted per boot")]
    a.legend(handles=marks, loc="lower right", fontsize=5.5, frameon=False, borderaxespad=0.2, handletextpad=0.3)
    panel(a, "a", "Measured and frozen forecasts")

    rules = (("M3_median_outside", "Median"), ("M1_frozen_eq11", "Primary"), ("B2_choose_fastest", "Fastest"),
             ("M2_loop_intercept", "Intercept, affine"))
    best = summary["better"]
    def cost(rule, bl):
        return sum(energy[bl, n, choice[n][f"{rule}_choice"]] - energy[bl, n, best[str(n)]] for n in counts)
    for y, (rule, label) in enumerate(reversed(rules)):
        d = [cost(rule, bl) - cost("B3_always_gpu", bl) for bl in blocks]
        bd = [np.mean([x for bl, x in zip(blocks, d) if bl[0] == s]) for s in boots]
        m = np.mean(d)
        col = RED if rule == "M1_frozen_eq11" else INK
        if np.ptp(d) > 0:
            _, hb = interval(d)
            _, hs = interval(bd)
            b.plot([m - hs, m + hs], [y, y], color=col, lw=0.7, zorder=3)
            b.plot([m - hb, m + hb], [y, y], color=col, lw=2.6, alpha=0.5, solid_capstyle="butt", zorder=3)
        b.plot(m, y, "D", ms=3.2, color=col, zorder=4)
        if m:
            b.text(m, y + 0.28, f"{m:+.2f}", ha="center", fontsize=5.6, color=col)
        else:
            b.text(0.12, y, "0, same choices as always GPU", ha="left", va="center", fontsize=5.6, color=col)
    b.axvline(0, color=INK, lw=0.55)
    b.set_yticks(range(len(rules)), [r[1] for r in reversed(rules)])
    b.tick_params(axis="y", length=0)
    b.grid(axis="y", visible=False)
    b.set_xlim(-0.4, 2.7)
    b.set_ylim(-0.6, len(rules) - 0.3)
    b.set_xlabel("Decision cost vs always GPU (J per seven requests)")
    panel(b, "b", "Decision cost")

    warm = [r for r in csv.DictReader(open(D / "x1_warmup.csv")) if r["processor"] == "gpu"]
    for i, s in enumerate(boots):
        scored = [float(r["boundary_J"]) for r in trials if r["processor"] == "gpu" and r["session"] == s]
        jitter = np.linspace(-0.18, 0.18, len(scored))
        c.scatter(i + 1 + jitter, scored, s=2.5, color=GREY, lw=0, alpha=0.8, zorder=3)
        first = float(next(r["boundary_J"] for r in warm if r["session"] == s))
        c.plot(i + 1, first, "o", ms=4, color=GPU, zorder=4)
    c.set_xticks(range(1, 5), [str(s) for s in boots])
    c.set_xlim(0.4, 4.6)
    c.set_ylim(0, 6.6)
    c.set_xlabel("Boot")
    c.set_ylabel("GPU energy outside loop (J)")
    c.text(2.5, 6.25, "first GPU process", color=GPU, fontsize=5.6, ha="center")
    c.text(2.5, 2.35, "scored processes", color=GREY, fontsize=5.6, ha="center")
    panel(c, "c", "Startup state")
    save(fig, out, "ieee_x1_crossover")
    print("X1 figure written")


if __name__ == "__main__":
    main()
