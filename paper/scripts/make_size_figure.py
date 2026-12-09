"""Fig. ieee_size: energy above idle per logical FLOP for four measured workloads (descriptive size study)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

root = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(root / "data/ladder_two_devices.csv")))
plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#555555", "xtick.color": "#1d1d1d", "ytick.color": "#444444"})
NAVY, ORANGE, INK, GREY = "#1f4e79", "#c0571b", "#1d1d1d", "#7b858a"
work = ["Reference layer", "MLP 256", "MLP 1024", "YOLOv8n"]
names = ["Reference\nlayer", "Width\n256", "Width\n1024", "YOLOv8n\nconv."]
xpos = [0, 1, 2, 3.35]

def val(series, w, op):
    for r in rows:
        if r["series"] == series and r["workload"] == w and r["operation"] == op:
            return float(r["pJ_per_flop"]), float(r["flops"])

def flops_label(f):
    for unit, d in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if f >= d:
            v = f / d
            return (f"{v:.1f}" if v < 10 else f"{v:.0f}") + unit + " FLOPs"

fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.6), sharex=True)
fig.subplots_adjust(left=0.16, right=0.98, top=0.885, bottom=0.165, hspace=0.38)
specs = ((axs[0], "training", "(a) One training update", (6, 330), [10, 30, 100]),
         (axs[1], "inference", "(b) One inference", (6, 16000), [10, 100, 1000]))
for ax, op, title, ylim, ticks in specs:
    ax.axvspan(-0.5, 2.5, color="#f4f6f7", zorder=0, lw=0)
    for i, w in enumerate(work):
        gj, f = val("jetson_gpu", w, op); pc, _ = val("pi5_cpu", w, op)
        ax.plot(xpos[i] - 0.1, gj, "o", color=NAVY, ms=5.6, mec="white", mew=0.7, zorder=4)
        ax.plot(xpos[i] + 0.1, pc, "s", color=ORANGE, ms=5.0, mec="white", mew=0.7, zorder=4)
        ax.text(xpos[i], ylim[1] * 0.88, flops_label(f), ha="center", va="top", fontsize=6.2, color=GREY)
    ax.set_yscale("log"); ax.set_ylim(*ylim); ax.set_xlim(-0.5, 3.8)
    ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_major_formatter(FixedFormatter([f"{t:,}" for t in ticks]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#e2e6e8", lw=0.6, zorder=1)
    ax.tick_params(axis="x", length=0, pad=4); ax.tick_params(axis="y", length=0, pad=2)
    ax.set_title(title, loc="left", weight="bold", fontsize=7.6, pad=4, color=INK)
# Jetson CPU search estimate
cpu, _ = val("jetson_cpu", "Reference layer", "inference")
axs[1].plot(0.33, cpu, "^", color=INK, ms=5.0, mec="white", mew=0.6, zorder=5)
axs[1].text(0.33, cpu * 0.6, "Jetson CPU\n(search)", ha="center", va="top", fontsize=5.9, color=INK, linespacing=1.05)
axs[1].set_xticks(xpos); axs[1].set_xticklabels(names, fontsize=6.8, linespacing=1.15)
axs[1].text(1.0, -0.33, "Dense layers", transform=axs[1].get_xaxis_transform(), ha="center", va="top", fontsize=6.3, color=GREY)
axs[1].plot([-0.35, 2.35], [-0.29, -0.29], transform=axs[1].get_xaxis_transform(), color="#b8c0c4", lw=0.7, clip_on=False)
fig.supylabel("Energy above idle (pJ/FLOP)", fontsize=7, x=0.015, color=INK)
fig.legend(handles=[Line2D([], [], ls="", marker="o", color=NAVY, ms=5.6, mec="white", label="Jetson GPU"),
                    Line2D([], [], ls="", marker="s", color=ORANGE, ms=5.0, mec="white", label="Pi 5 CPU")],
           loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.57, 1.0), handletextpad=0.3, columnspacing=1.6)
out = root / "figures/ieee_size.pdf"
fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200)
print("wrote", out)
