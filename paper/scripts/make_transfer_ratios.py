#!/usr/bin/env python3
"""Fig. transfer_ratios. (a) Measured over forecast energy above idle for every transfer test.
(b) Energy above idle of one raw log pipeline pass by stage, with its forecast.

Classifier rows: Table t1 (forecast held fixed). Raw log rows: p1 PF1 and PF2.
Detector rows: both forecasts of Table t2, evaluated on the same nine blocks (t3_result.json).
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
NAVY, ORANGE, INK, GREY = "#1f4e79", "#c0571b", "#222222", "#6b7378"

t3 = json.loads((root / "data/t3_result.json").read_text())["paths"]
def det(path, key):
    r = t3[path]["net"][key]
    return r["geometric_mean"], r["low"], r["high"]

groups = [
    ("Classifier training", [("Pi CPU", [(4.00, 3.81, 4.19)]), ("Jetson CPU", [(5.85, 5.80, 5.90)]),
                             ("Jetson CUDA", [(4.37, 4.31, 4.44)])]),
    ("Classifier inference", [("Pi CPU", [(13.7, 13.5, 14.0)]), ("Jetson CPU", [(3.60, 3.11, 4.17)]),
                              ("Jetson CUDA", [(2.105, 2.004, 2.211)])]),
    ("Cached log pipeline", [("Full pipeline", [(7.775, 6.894, 8.770)]), ("Model step", [(1.052, 0.771, 1.434)])]),
    ("YOLO11n inference", [(lab, [det(p, "task_over_independent"), det(p, "task_over_same_block")])
                           for lab, p in (("CPU, 1 thread", "cpu1"), ("CPU, 4 threads", "cpu4"), ("TensorRT GPU", "gpu"))]),
]

fig = plt.figure(figsize=(7.16, 3.05))
a = fig.add_axes([0.205, 0.13, 0.43, 0.70])
b = fig.add_axes([0.68, 0.46, 0.30, 0.37])

y, ticks, labels, heads = 0.0, [], [], []
for title, rows in groups:
    heads.append((y, title)); y -= 1.0
    for name, ests in rows:
        for k, (m, lo, hi) in enumerate(ests):
            dy = 0.0 if len(ests) == 1 else (0.17 if k == 0 else -0.17)
            if k == 0:
                a.plot([lo, hi], [y + dy, y + dy], color=NAVY, lw=1.2, solid_capstyle="butt", zorder=3)
                a.plot(m, y + dy, "o", color=NAVY, ms=4.2, zorder=4)
            else:
                a.plot([lo, hi], [y + dy, y + dy], color=ORANGE, lw=1.2, solid_capstyle="butt", zorder=3)
                a.plot(m, y + dy, "D", mfc="white", mec=ORANGE, mew=1.0, ms=3.8, zorder=4)
        ticks.append(y); labels.append(name); y -= 0.85
    y -= 0.35
a.axvspan(0.5, 2, color="#eef1f2", zorder=0, lw=0)
a.axvline(1, color="#9aa3a7", lw=0.6, zorder=1)
a.set_xscale("log"); a.set_xlim(0.45, 18); a.minorticks_off()
a.set_xticks([0.5, 1, 2, 4, 8, 16]); a.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
a.set_yticks(ticks); a.set_yticklabels(labels, fontsize=7); a.tick_params(axis="y", length=0, pad=3)
a.set_ylim(y + 0.45, 0.45)
for yy, t in heads:
    a.text(-0.012, yy, t, transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=7, weight="bold", color=INK)
a.set_xlabel("Measured / forecast energy")
a.legend(handles=[Line2D([], [], color=NAVY, marker="o", ms=4, lw=1.2, label="Earlier calibration"),
                  Line2D([], [], color=ORANGE, marker="D", mfc="white", mec=ORANGE, ms=3.8, lw=1.2, label="Same block calibration")],
         loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.4,
         borderaxespad=0.2)

# (b) one stacked bar and one forecast marker
read, feat, model = 1.240, 7.528, 1.443
total = read + feat + model
left = 0
for v, c in ((read, "#9fbcd0"), (feat, NAVY), (model, "#5f8fb4")):
    b.barh(1, v, left=left, color=c, height=0.5, edgecolor="white", lw=0.8); left += v
b.text(read + feat / 2, 1.36, "Feature extraction, 74%", ha="center", va="bottom", fontsize=6.8, color=INK)
b.text(total + 0.25, 1, f"Measured\n{total:.2f} J", va="center", fontsize=7, color=INK, linespacing=1.1)
b.plot(1.3006, 0, marker="^", color=INK, ms=5.5, clip_on=False)
b.text(1.3006 + 0.45, 0, "Forecast 1.30 J", va="center", fontsize=7, color=INK)
b.set_yticks([])
b.set_xlim(0, 15); b.set_ylim(-0.5, 1.75); b.set_xticks([0, 2.5, 5, 7.5, 10, 12.5])
b.set_xlabel("Energy above idle per pass (J)")

top = 0.955
fig.text(0.012, top, "(a) Forecast accuracy by task, energy above idle", weight="bold", fontsize=8, va="top")
fig.text(0.665, top, "(b) Pi inference from cached logs", weight="bold", fontsize=8, va="top")
out = root / "figures" / "transfer_ratios.pdf"
fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200)
print("wrote", out)
