#!/usr/bin/env python3
"""Two figures for Section V.

convention_boards: total energy per operation split into energy above idle and idle energy during
the run on the Jetson and Pi (values of Table III and Table S2), and for the Kria one 10 s period of K5
split into energy during the request and between requests. The same data as the reversal table, drawn so the share above idle is visible.

ladder_steps: paired increments of the loop ladder (Table S?), stacked from the synthetic rung to the
task rung for each processor. Training per update and inference per inference.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

root = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})
NAVY, ORANGE, TEAL, GREY, INK = "#1f4e79", "#c0571b", "#2a9d8f", "#9aa3a7", "#222222"
IDLE = "#c9d6e3"

# ---------------------------------------------------------------- convention_boards
# (label, [(arm, above idle uJ, total uJ, time us)]) ; slower arm first
boards = [
    ("Jetson\none update", [("CPU", 28.40, 279.2), ("cuBLAS", 38.04, 200.1)]),
    ("Pi 5 (GHz)\none of each", [("1.5", 35.82, 114.7), ("2.4", 48.39, 106.1)]),
]
# Kria K5: one request of 9,000 updates and one inference every 10 s, board powered between requests.
# (arm, energy during execution J, energy per 10 s period J)
# Read from data/kria_k5_units.csv, written from the K5 archive (one row per block and clock, means over
# the 24 scored requests of each unit).
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
k5 = pd.read_csv(root / "data" / "kria_k5_units.csv")
k5m = k5.groupby("clock_GHz")[["active_J", "period_J"]].mean()
kria = ("Kria K5 (GHz)\nrequest and wait",
        [(f"{c:.2f}", round(k5m.loc[c, "active_J"], 2), k5m.loc[c, "period_J"]) for c in (0.67, 1.33)])
_p = k5.pivot(index="block", columns="clock_GHz", values="period_J")
_d = (_p[1.33] - _p[0.67]).to_numpy()
_h = student_t.ppf(0.975, len(_d) - 1) * _d.std(ddof=1) / np.sqrt(len(_d))
K5_DIFF = (_d.mean(), _d.mean() - _h, _d.mean() + _h)  # 1.33 minus 0.67 GHz, J per period
EXEC, BETWEEN = ORANGE, "#f2dccd"
fig, axes = plt.subplots(1, 3, figsize=(3.5, 2.15), gridspec_kw={"wspace": 0.62})
for ax, (title, arms) in zip(axes[:2], boards):
    x = [0, 1]
    net = [a[1] for a in arms]
    tot = [a[2] for a in arms]
    idle = [t - n for t, n in zip(tot, net)]
    ax.bar(x, net, width=0.62, color=NAVY, edgecolor="white", linewidth=0.6, zorder=3)
    ax.bar(x, idle, bottom=net, width=0.62, color=IDLE, edgecolor="white", linewidth=0.6, zorder=3)
    top = max(tot)
    for xi, n, t in zip(x, net, tot):
        ax.text(xi, t + 0.03 * top, f"{t:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.text(xi, -0.20 * top, f"{100 * n / t:.0f}%", ha="center", va="top", fontsize=6.4, color=NAVY,
                weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([a[0] for a in arms], fontsize=6.5)
    ax.set_ylim(0, top * 1.18)
    ax.set_title(title, fontsize=6.6, pad=3, linespacing=1.15)
    ax.tick_params(axis="y", labelsize=6.3, length=2)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#e3e6e8", lw=0.5, zorder=0)
ax = axes[2]
title, arms = kria
x = [0, 1]
ex = [a[1] for a in arms]
tot = [a[2] for a in arms]
ax.bar(x, ex, width=0.62, color=EXEC, edgecolor="white", linewidth=0.6, zorder=3)
ax.bar(x, [t - e for t, e in zip(tot, ex)], bottom=ex, width=0.62, color=BETWEEN, edgecolor="white", linewidth=0.6, zorder=3)
top = max(tot)
for xi, e, t in zip(x, ex, tot):
    ax.text(xi, t + 0.03 * top, f"{t:.2f}", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.text(xi, e / 2, f"{e:.2f}", ha="center", va="center", fontsize=6.0, color="white", weight="bold", zorder=4)
# K5 paired difference, 1.33 minus 0.67 GHz, eight blocks, 95% t interval (run_k4.summarize)
yb = 1.26 * top
ax.plot([0, 0, 1, 1], [yb - 0.025 * top, yb, yb, yb - 0.025 * top], color=INK, lw=0.6, clip_on=False)
ax.text(0.5, yb + 0.03 * top, f"{K5_DIFF[0]:+.2f} J\n[{K5_DIFF[1]:.2f}, {K5_DIFF[2]:.2f}]", ha="center", va="bottom", fontsize=5.6,
        color=INK, linespacing=1.1)
ax.set_xticks(x)
ax.set_xticklabels([a[0] for a in arms], fontsize=6.5)
ax.set_ylim(0, top * 1.60)
ax.set_title(title, fontsize=6.6, pad=3, linespacing=1.15)
ax.set_ylabel("Energy per 10 s period (J)", fontsize=6.5, labelpad=1)
ax.tick_params(axis="y", labelsize=6.3, length=2)
ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color="#e3e6e8", lw=0.5, zorder=0)
axes[0].set_ylabel("Energy per operation (µJ)", fontsize=6.8)
fig.text(0.40, 0.012, "Bold: share above idle", ha="center", va="bottom", fontsize=6.3, color=NAVY)
fig.legend(handles=[Patch(color=NAVY, label="Above idle"), Patch(color=IDLE, label="Idle power × time"),
                    Patch(color=EXEC, label="During request"), Patch(color=BETWEEN, label="Between requests")],
           loc="upper center", ncol=2, frameon=False, fontsize=6.4, bbox_to_anchor=(0.5, 1.02),
           handlelength=1.2, columnspacing=1.0)
fig.subplots_adjust(left=0.15, right=0.99, top=0.69, bottom=0.24)
fig.savefig(root / "figures/convention_boards.pdf")
fig.savefig(root / "figures/convention_boards.png", dpi=220)
plt.close(fig)

# ---------------------------------------------------------------- ladder_steps
train_steps = ["DataLoader", "Module with bias", "Adam", "Host reads"]
infer_steps = ["Module call", "Argmax", "Indexed store"]
procs = ["Pi CPU", "Jetson CPU", "Jetson CUDA"]
train = {"Pi CPU": [1296, 142, 205, 59], "Jetson CPU": [2111, 231, 597, 80],
         "Jetson CUDA": [2970, 339, 558, 419]}
infer = {"Pi CPU": [132.8, 10.6, -0.9], "Jetson CPU": [38.4, 20.2, 14.1],
         "Jetson CUDA": [75.9, 63.0, 44.5]}
colors = [NAVY, ORANGE, TEAL, GREY]
XMAX = {}

fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 2.75), gridspec_kw={"hspace": 1.05})
XMAX[id(a)], XMAX[id(b)] = 4900, 205
for ax, data, steps, unit, title in ((a, train, train_steps, "µJ per update", "(a) Training, per update"),
                                      (b, infer, infer_steps, "µJ per inference", "(b) Inference, per inference")):
    ax.set_xlim(0, XMAX[id(ax)])
    for yi, p in enumerate(procs):
        left, total = 0.0, sum(max(v, 0) for v in data[p])
        for k, v in enumerate(data[p]):
            if v <= 0:
                continue
            ax.barh(yi, v, left=left, height=0.62, color=colors[k], edgecolor="white", linewidth=0.7, zorder=3)
            share = v / sum(data[p])
            if v / XMAX[id(ax)] >= 0.075:
                ax.text(left + v / 2, yi, f"{100 * share:.0f}%", ha="center", va="center", fontsize=6.2,
                        color="white" if k in (0, 1) else INK)
            left += v
        ax.text(left + 0.015 * ax.get_xlim()[1], yi, f"{sum(data[p]):.0f}", va="center", fontsize=6.3, color=INK)
    ax.set_yticks(range(len(procs)))
    ax.set_yticklabels(procs, fontsize=6.6)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=6.3, length=2)
    ax.grid(axis="x", color="#e3e6e8", lw=0.5, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"Energy above idle added to the synthetic loop ({unit})", fontsize=6.6, labelpad=2)
    ax.set_title(title, fontsize=6.9, loc="left", pad=15)
    ax.legend(handles=[Patch(color=colors[k], label=s) for k, s in enumerate(steps)], loc="lower left",
              bbox_to_anchor=(-0.01, 1.01), ncol=len(steps), frameon=False, fontsize=6.1, handlelength=1.0,
              columnspacing=0.8, borderaxespad=0)
a.set_xlim(0, 4900)
b.set_xlim(0, 205)
# re-place totals now that limits are fixed
for ax, data in ((a, train), (b, infer)):
    for t in list(ax.texts):
        if t.get_text().isdigit():
            t.remove()
    for yi, p in enumerate(procs):
        end = sum(max(v, 0) for v in data[p])
        ax.text(end + 0.012 * ax.get_xlim()[1], yi, f"{sum(data[p]):.0f}", va="center", fontsize=6.3, color=INK)
fig.subplots_adjust(left=0.18, right=0.97, top=0.88, bottom=0.12)
fig.savefig(root / "figures/ladder_steps.pdf")
fig.savefig(root / "figures/ladder_steps.png", dpi=220)
plt.close(fig)
print("ok")
