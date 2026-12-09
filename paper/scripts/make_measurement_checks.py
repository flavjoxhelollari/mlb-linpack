"""Fig. measurement_checks: (a) run energy divided by count against the fitted slope, (b) uncertainty of the slope estimate."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import numpy as np
import pandas as pd
from scipy.stats import t

root = Path(__file__).resolve().parents[1]
data = root / "data"
plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})
NAVY, ORANGE, INK, GREY, TEAL = "#1f4e79", "#c0571b", "#222222", "#8c969b", "#2a9d8f"
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.65), gridspec_kw={"wspace": 0.36})
fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.17)

# (a) One session of the YOLOv8n convolution, training, three blocks of four counts.
# Within a block, run energy above idle E = a + J N. The ratio E / N = J + a / N, so a fixed
# term a inside the timing window makes the ratio depend on N; J is the fitted slope.
runs = pd.read_csv(data / "yolov8n_session1_run_length_sweep.csv").query("mode=='train'")
rate = (runs.ops_actual / runs.elapsed_s).mean()  # updates per second, to place the curve on the duration axis
for block, g in runs.groupby("block"):
    g = g.sort_values("target_s")
    J, a0 = np.polyfit(g.ops_actual, g.enet_j, 1)
    n = np.linspace(g.ops_actual.min(), g.ops_actual.max() * 1.03, 200)
    a.plot(n / rate, (J + a0 / n) * 1000, color=GREY, lw=0.7, ls=(0, (1, 1.2)), zorder=2)
    a.plot(g.elapsed_s, g.jop_uJ / 1000, "o", ms=3.2, color=NAVY, zorder=4)
    a.axhline(J * 1000, color=ORANGE, lw=0.8, ls="--", zorder=2)
a.set_ylim(101, 106); a.set_yticks([101, 102, 103, 104, 105, 106]); a.set_xlim(2.5, 22); a.set_xticks([4, 8, 12, 20])
a.set_xlabel("Run duration (s)"); a.set_ylabel("Energy above idle (mJ per update)")
a.text(21.5, 105.4, "Fitted slope, one line per block", color=ORANGE, ha="right", va="bottom", fontsize=7)
a.text(21.5, 103.6, "Run energy divided by count", color=NAVY, ha="right", va="top", fontsize=7)
a.text(21.5, 103.15, "slope + intercept / count", color="#555555", ha="right", va="top", fontsize=7)
a.set_title("(a) Energy per update approaches the slope", loc="left", weight="bold", fontsize=8)

# (b) Each point: one kernel in one session on the Jetson. Half width of the 95% t interval of the
# mean block slope, as a percentage of that mean, against the mean power above idle.
r = pd.read_csv(data / "net_slope_reliability.csv").query("device=='jetson'").copy()
r["half"] = t.ppf(0.975, r.blocks - 1) * r.slope_cv_pct / np.sqrt(r.blocks)
r["group"] = np.where(r.measurement.str.startswith("YOLOv8n"), "conv", "ref")
mk = {2: "o", 3: "^", 8: "s"}
for (grp, nb), g in r.groupby(["group", "blocks"]):
    col = NAVY if grp == "ref" else TEAL
    b.scatter(g.net_power_W, g.half, s=22, marker=mk[nb], facecolor=col, edgecolor="white", lw=0.4, zorder=3)
b.axvline(0.155, color=GREY, lw=0.7, ls=":", zorder=1)
b.text(0.165, 0.032, "One reporting\nstep, 0.155 W", fontsize=7, color="#555555", va="bottom")
b.text(0.80, 2.6, "Reference layer,\nCPU and GPU", color=NAVY, fontsize=7, ha="center", va="top")
b.text(5.4, 0.3, "YOLOv8n\nconvolution,\nGPU", color=TEAL, fontsize=7, ha="right", va="center")
b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(0.12, 10); b.set_ylim(0.025, 300)
b.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10])); b.xaxis.set_major_formatter(FixedFormatter(["0.2", "0.5", "1", "2", "5", "10"]))
b.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100])); b.yaxis.set_major_formatter(FixedFormatter(["0.1", "1", "10", "100"]))
b.xaxis.set_minor_locator(NullLocator()); b.yaxis.set_minor_locator(NullLocator())
b.set_xlabel("Mean power above idle (W)"); b.set_ylabel("95% interval half width\n(% of mean slope)")
b.legend(handles=[Line2D([], [], ls="", marker=mk[k], color=GREY, ms=4.5, label=str(k)) for k in (2, 3, 8)],
         title="Blocks per estimate", frameon=False, fontsize=7, title_fontsize=7, loc="upper right", handletextpad=0.3)
b.set_title("(b) Precision falls near the reporting step", loc="left", weight="bold", fontsize=8)
out = root / "figures/measurement_checks.pdf"
fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200)
print("wrote", out)
