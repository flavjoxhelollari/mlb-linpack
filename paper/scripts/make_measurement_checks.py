"""Fig. measurement_checks: (a) single run ratio against fitted slope, (b) uncertainty of the slope estimate."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import numpy as np
import pandas as pd
from scipy.stats import t

root = Path(__file__).resolve().parents[1]
data = root / "data"
plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})
NAVY, ORANGE, INK, GREY = "#1f4e79", "#c0571b", "#222222", "#8c969b"
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw={"wspace": 0.38})
fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.17)

runs = pd.read_csv(data / "yolov8n_session1_run_length_sweep.csv").query("mode=='train'")
for block, g in runs.groupby("block"):
    g = g.sort_values("target_s")
    a.plot(g.target_s, g.jop_uJ / 1000, "-", lw=0.8, color=NAVY, zorder=3)
    a.plot(g.target_s, g.jop_uJ / 1000, "o", ms=3, color=NAVY, zorder=4)
    slope = np.polyfit(g.ops_actual, g.enet_j, 1)[0] * 1000
    a.axhline(slope, color=ORANGE, lw=0.8, ls="--", zorder=2)
a.set_ylim(101, 106); a.set_yticks([101, 102, 103, 104, 105, 106]); a.set_xlim(3, 21); a.set_xticks([4, 8, 12, 20])
a.set_xlabel("Run duration (s)"); a.set_ylabel("Energy above idle (mJ/update)")
a.text(20.6, 105.45, "Slope fitted across four counts", color=ORANGE, ha="right", va="bottom", fontsize=7)
a.text(20.6, 102.6, "Run energy divided\nby update count", color=NAVY, ha="right", va="top", fontsize=7)
a.set_title("(a) Energy per update depends on run length", loc="left", weight="bold", fontsize=8)

r = pd.read_csv(data / "net_slope_reliability.csv").query("device=='jetson'")
for n, g in r.groupby("blocks"):
    half = t.ppf(0.975, n - 1) * g.slope_cv_pct / np.sqrt(n)
    b.scatter(g.net_power_W, half, s=20, marker={2: "o", 3: "^", 8: "s"}[n], facecolor=NAVY, edgecolor="white",
              lw=0.4, label=str(n), zorder=3)
b.axvline(0.155, color=GREY, lw=0.7, ls=":", zorder=1)
b.text(0.165, 260, "Reporting step\n0.155 W", fontsize=6.6, color="#555555", va="top")
b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(0.12, 10); b.set_ylim(0.025, 300)
b.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10])); b.xaxis.set_major_formatter(FixedFormatter(["0.2", "0.5", "1", "2", "5", "10"]))
b.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100])); b.yaxis.set_major_formatter(FixedFormatter(["0.1", "1", "10", "100"]))
b.xaxis.set_minor_locator(NullLocator()); b.yaxis.set_minor_locator(NullLocator())
b.set_xlabel("Mean power above idle (W)"); b.set_ylabel("95% interval half width\n(% of mean slope)")
b.legend(title="Blocks per estimate", frameon=False, fontsize=6.8, title_fontsize=6.8, loc="upper right", handletextpad=0.3)
b.set_title("(b) Uncertainty of energy per operation", loc="left", weight="bold", fontsize=8)
out = root / "figures/measurement_checks.pdf"
fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200)
print("wrote", out)
