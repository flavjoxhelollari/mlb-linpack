"""Fig. task_transfer: classifier forecasts with the calibration held fixed and with calibration uncertainty."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[1]
data = root / "data/t1"
secondary = json.loads((data / "t1_f2_secondary.json").read_text())
plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
NAVY, INK, GREY = "#1f4e79", "#222222", "#8c969b"
fig, ax = plt.subplots(figsize=(5.4, 2.55))
fig.subplots_adjust(left=0.2, right=0.97, top=0.86, bottom=0.17)
ax.axvspan(0.5, 2, color="#eef1f2", zorder=0, lw=0)
ax.axvline(1, color="#b3bbbf", lw=0.6, zorder=1)
ax.axvline(2, color=INK, lw=0.9, zorder=1)
ticks, labels, heads, y = [], [], [], 0.0
notes = {("pi", "cpu", "train_loop"): "Lower limit 1.904", ("jetson", "cuda", "infer_pass"): "Lower limit 1.994"}
for endpoint, head in (("train_loop", "Training"), ("infer_pass", "Inference")):
    heads.append((y, head)); y -= 1.0
    for board, device, label in (("pi", "cpu", "Pi CPU"), ("jetson", "cpu", "Jetson CPU"), ("jetson", "cuda", "Jetson CUDA")):
        primary = json.loads((data / f"final_{board}/t1_summary.json").read_text())["scale_forecast"][f"{device}/{endpoint}"]["ratio"]
        aware = secondary[f"{board}/{device}/{endpoint}"]
        lo2, hi2 = aware["delta_interval"]
        ax.plot([primary["low"], primary["high"]], [y + 0.16] * 2, color=GREY, lw=1.0, solid_capstyle="butt", zorder=2)
        ax.plot(primary["mean"], y + 0.16, "o", color=NAVY, ms=4.2, zorder=4)
        ax.plot([lo2, hi2], [y - 0.16] * 2, color=INK, lw=1.0, solid_capstyle="butt", zorder=2)
        ax.plot(aware["ratio"], y - 0.16, "s", mfc="white", mec=INK, mew=0.9, ms=3.8, zorder=4)
        key = (board, device, endpoint)
        if key in notes:
            ax.text(lo2 * 0.96, y - 0.16, notes[key], ha="right", va="center", fontsize=6.6, color=INK)
        ticks.append(y); labels.append(label); y -= 0.9
    y -= 0.25
ax.set_xscale("log"); ax.set_xlim(0.45, 18); ax.minorticks_off()
ax.set_xticks([0.5, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7); ax.tick_params(axis="y", length=0)
ax.set_ylim(y + 0.45, 0.45)
for yy, t in heads:
    ax.text(-0.012, yy, t, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, weight="bold", color=INK)
ax.set_xlabel("Measured / forecast energy above idle")
ax.legend(handles=[Line2D([], [], color=GREY, marker="o", mfc=NAVY, mec=NAVY, ms=4, lw=1.0, label="Calibration held fixed"),
                   Line2D([], [], color=INK, marker="s", mfc="white", mec=INK, ms=3.8, lw=1.0, label="Calibration uncertainty included")],
          loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.4,
          borderaxespad=0.2)
out = root / "figures/task_transfer.pdf"
fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200)
print("wrote", out)
