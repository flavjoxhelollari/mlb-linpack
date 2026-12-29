"""Vector Fig. 1 and training uncertainty panel for Fig. 7. Uses local analysis only."""

import sys, shutil, subprocess
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "edge_ai_v19"))
import budget as bg
import draw
from draw import group, end, rect, poly, line, dot, add, txt, ink
from budget import blue, copper, dim, center, rule

out = root / "output"
draw.out = out
d = root.parent / "edge_ai_v16/output"


def periodic():
    sav = (
        pd.read_csv(d / "thresholds.csv")
        .query('quantity=="saving_pct"')
        .set_index(["study", "fps"])
    )
    pred = pd.read_csv(d / "forecast_only.csv").query('board=="NX"').set_index("fps")
    cap = pd.read_csv(d / "bounds.csv").set_index(["study", "fps"])
    rect(0, 0, 518, 115, "white")
    add(
        '<defs><radialGradient id="glass"><stop offset="0" stop-color="#537a9d"/><stop offset=".69" stop-color="#235575"/><stop offset="1" stop-color="#0c2437"/></radialGradient></defs>'
    )
    for xx in (145, 301):
        line([(xx, 1), (xx, 113)], rule, 0.5)
    for xx, ss in [
        (1, "(a)  Drone survey"),
        (153, "(b)  Power between frames"),
        (309, "(c)  Savings per frame"),
    ]:
        txt(xx, 10, ss, 9.4, True, ink)
    group("context", "translate(0,10) scale(0.91,0.95)")
    bg.art()
    end()
    group("signal", "translate(-2,10) scale(.884,.95)")
    bg.frame_period()
    end()
    colors = [copper, blue, ink]

    def marker(x, y, j):
        if j == 0:
            poly(
                [(x - 2.45, y), (x, y - 2.45), (x + 2.45, y), (x, y + 2.45)], "white", copper, 1.05
            )
        elif j == 1:
            dot(x, y, 2.22, blue)
        else:
            rect(x - 1.8, y - 1.8, 3.6, 3.6, "white", 0, ink, 0.98)

    for j, (x, label) in enumerate([(313, "Forecast"), (371, "Measured"), (434, "Upper bound")]):
        marker(x, 21, j)
        txt(x + 5, 23.6, label, 8.1, False, ink)
    X = lambda val: 337 + 14.07 * val
    for val in [0, 2.5, 5, 7.5, 10]:
        target = val == 5
        line(
            [(X(val), 29), (X(val), 101)],
            copper if target else "#cedbe2",
            0.85 if target else 0.48,
            "2,1.8" if target else "",
        )
        if val in (0, 5, 10):
            center(
                X(val),
                112,
                "5% target" if target else f"{val}%",
                8.2,
                copper if target else dim,
                target,
            )
    for y in (52.5, 77.5):
        line([(308, y), (516, y)], "#c6d5dc", 0.48)
    for k, (test, f) in enumerate([("T5", 1), ("T6", 4), ("T6", 5)]):
        y = 40 + 25 * k
        txt(330, y + 2.7, f"{f} fps", 8.2, True, ink, "end")
        for j, r in enumerate([pred.loc[f], sav.loc[(test, f)], cap.loc[(test, f)]]):
            val = r["ceiling_pct" if j == 2 else "predicted_pct" if j == 0 else "mean"]
            yy = y + (j - 1) * 7.1
            line([(X(r.lo), yy), (X(r.hi), yy)], colors[j], 1.05)
            for v in [r.lo, r.hi]:
                line([(X(v), yy - 1.95), (X(v), yy + 1.95)], colors[j], 0.8)
            marker(X(val), yy, j)
            if j == 1:
                txt(515, y + 2.65, f"{val:.2f}%", 8.45, True, blue, "end")
    draw.svg("energy_budget", 518, 115)
    if shutil.which("inkscape"):
        subprocess.run(
            [
                "inkscape",
                str(out / "energy_budget.svg"),
                "--export-type=pdf",
                "--export-filename=" + str(out / "energy_budget.pdf"),
            ],
            check=True,
        )
    else:
        print("Figure 1 SVG ready. PDF export requires Inkscape.")


def training():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.family": "Liberation Sans",
            "font.size": 8.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": dim,
            "axes.linewidth": 0.55,
            "xtick.color": ink,
            "ytick.color": ink,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.major.size": 2.4,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
        }
    )
    save = pd.read_csv(d / "batch_savings.csv")
    u = pd.read_csv(out / "training_uncertainty.csv")
    names = ["Pi CPU", "NX CPU", "NX GPU", "Nano CPU", "Nano GPU"]
    assert save.path.tolist() == names and u.path.tolist() == [
        "pi_cpu",
        "jetson_cpu",
        "jetson_cuda",
        "nano_cpu",
        "nano_cuda",
    ]
    fig = plt.figure(figsize=(3.48, 3.16))

    def panel(bottom, lim, ticks):
        ax = fig.add_axes([0.185, bottom, 0.615, 0.281])
        ax.set(xlim=lim, ylim=(-0.6, 4.6), yticks=range(4, -1, -1), yticklabels=names, xticks=ticks)
        ax.grid(axis="x", color="#d7e0e5", lw=0.48)
        for y in (3.5, 1.5):
            ax.axhline(y, lw=0.47, zorder=0, c=rule, clip_on=False, xmin=-0.27, xmax=1.3)
        return ax

    a = panel(0.555, (30, 60), [30, 40, 50, 60])
    b = panel(0.066, (0.75, 1.15), [0.8, 0.9, 1, 1.1])
    fig.text(0.01, 0.95, "(a)  Energy saved with indexed batches (%)", size=9, weight="bold")
    fig.text(0.01, 0.436, "(b)  Measured saving / predicted saving", size=9, weight="bold")
    b.axvline(1, ls=(0, (3, 2)), c=dim, lw=0.85)
    for i, r in save.iterrows():
        y = 4 - i
        x, z = r.above_idle_pct, r.total_process_pct
        a.plot([x, z], [y, y], color="#899fb0", lw=1.3)
        a.plot(x, y, "o", color=blue, ms=4.1, label="Loop above idle" if not i else None)
        a.plot(
            z,
            y,
            "s",
            color=copper,
            mfc="white",
            mew=1.1,
            ms=3.8,
            label="Total process" if not i else None,
        )
        q = u.iloc[i]
        b.errorbar(
            q.fixed,
            y + 0.148,
            xerr=q.hw,
            fmt="o",
            color=blue,
            lw=0.95,
            capsize=1.65,
            ms=3.3,
            label="Fixed calibration" if not i else None,
        )
        b.errorbar(
            q.ratio,
            y - 0.148,
            xerr=q.hw_both,
            fmt="s",
            mfc="white",
            color=copper,
            lw=0.95,
            capsize=1.65,
            ms=3.15,
            label="With calibration uncertainty" if not i else None,
        )
        for ax, h, v, col in [
            (a, 1.147, f"{x:.1f}", blue),
            (a, 1.305, f"{z:.1f}", copper),
            (b, 1.26, f"{q.fixed:.3f}", ink),
        ]:
            ax.text(
                h,
                y,
                v,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                weight="bold",
                color=col,
            )
    for ax in (a, b):
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.279, 1.026),
            frameon=False,
            borderaxespad=0,
            ncol=2,
            columnspacing=0.95,
            handlelength=0.94,
            handletextpad=0.33,
            fontsize=7.85,
        )
    for z, label, c in [(1.15, "Loop", blue), (1.31, "Total", copper)]:
        a.text(z, 1.12, label, transform=a.transAxes, weight="bold", color=c, ha="right", size=7.75)
    fig.savefig(out / "Batch_savings_Nano.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    periodic()
    training()
