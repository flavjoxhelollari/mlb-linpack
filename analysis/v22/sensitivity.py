"""Retrospective checks for Sections 6 and 7. Run after the archived replay."""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import t

if not __debug__:
    raise RuntimeError("Run without Python optimization so all checks are active.")

here = Path(__file__).resolve().parent
base = here.parent / "edge_ai_v16"
out = here / "output"
out.mkdir(exist_ok=True)


def load(p):
    return pd.read_csv(p, float_precision="round_trip")


def ci(x):
    x = np.array(x)
    return x.mean(), t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def table(name, rows):
    data = pd.DataFrame(rows)

    print(data.round(5).to_string(index=False))
    p = here / "expected" / (name + ".csv")
    pd.testing.assert_frame_equal(load(p), data, rtol=1e-7, atol=1e-10, check_exact=False)
    data.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")


assert (
    hashlib.sha256((out / "calibration.csv").read_bytes()).hexdigest()
    == "6cb1203352e361a069c1f6136e57f1bf738a3232f0aa5655a0a57387db4d5295"
)
cal = load(out / "calibration.csv")
nano = load(base / "output/nano_blocks.csv")
batch = load(base / "data/batches.csv")
paths = ["pi_cpu", "jetson_cpu", "jetson_cuda", "nano_cpu", "nano_cuda"]
results = []
for path in paths:
    names = ["s0_synthetic", "s1_dataloader"]
    if path.startswith("nano"):
        pair = [path[5:] + "." + key + "/net_J_per_unit" for key in names]
        raw = nano[(nano.study == "l1") & (nano.metric.isin(pair))]
        ab = raw.pivot(index="block", columns="metric", values="value")[pair] * 1e6
        ab.columns = names
    else:
        raw = cal[cal.path == path].copy()
        raw["uJ"] = 1e6 * raw.loop_net_J / raw.units
        ab = raw.pivot(index="block", columns="rung", values="uJ")
    test = batch[batch.path == path].copy()
    test["uJ"] = 1e6 * test.loop_net_J / test.updates
    paired = test.pivot(index="block", columns="arm", values="uJ")
    assert (
        len(ab) == len(paired) == 8 and not ab.isna().any().any() and not paired.isna().any().any()
    )
    x = ab.s1_dataloader - ab.s0_synthetic
    y = paired.loader - paired.sliced
    fixed = test.predicted_uJ.unique()
    assert len(fixed) == 1 and abs(x.mean() - fixed[0]) < 0.51 and y.min() > 0
    # The original Pi and NX forecasts were rounded to the nearest microjoule.
    # For sensitivity, use both unrounded means and propagate their uncertainties.
    m, h = ci(y / fixed[0])
    r = y.mean() / x.mean()
    terms = np.array([(y.sem() / x.mean()) ** 2, (r * x.sem() / x.mean()) ** 2])
    df = terms.sum() ** 2 / np.sum(terms**2 / 7)
    hw = t.ppf(0.975, df) * np.sqrt(terms.sum())
    results.append(
        dict(
            path=path,
            cal_uJ=x.mean(),
            cal_hw=ci(x)[1],
            saved_uJ=y.mean(),
            fixed=m,
            hw=h,
            ratio=r,
            hw_both=hw,
            df=df,
        )
    )
table("training_uncertainty", results)
proc = load(here.parent / "edge_ai_v19/output/processors.csv")
rows = []
for metric in ["MAPE", "gap_MAE_J", "vs_GPU_J"]:
    d = proc["intercept_" + metric] - proc["primary_" + metric]
    assert len(d) == 4 and d.notna().all()
    m, h = ci(d)
    rows.append(dict(metric=metric, change=m, half_width=h))
table("paired_rules", rows)
p = load(base / "data/periods.csv")
assert p.n.sum() == 40960 and p.missed.sum() == 0
rows = []
for (study, fps), g in p.groupby(["study", "fps"]):
    e = g.groupby(["session", "precision"]).module_J_frame.mean().unstack()
    M = 1000 * (0.95 * e.fp32 - e.fp16)
    assert len(e) == 4
    m, h = ci(M)
    rows.append(
        dict(
            study=study,
            fps=fps,
            margin_mJ=m,
            hw=h,
            added_250mW=m - 0.05 * 250 / fps,
            threshold_W=m * fps / 0.05 / 1000,
        )
    )
table("common_load", rows)

# Table 8. Original block intervals use t(8) = 2.3060.
assert (
    hashlib.sha256((out / "detector.csv").read_bytes()).hexdigest()
    == "0fc7dfe3c382ead31e48b41b2107f0cefd6949172afd4237938d073eb82963c2"
)
det = load(out / "detector.csv")
ratios = []
for processor, group in det.groupby("candidate"):
    (earlier,) = group.earlier_J.unique()

    def slope(z):
        assert len(z) == 2 and z["count"].nunique() == 2
        a, b = z.sort_values("count").itertuples(index=False)
        return (b.net_J - a.net_J) / (b.count - a.count)

    energy = group.groupby(["session", "block", "rung"])[["count", "net_J"]].apply(slope).unstack()
    assert len(group) == 36 and len(energy) == 9 and (energy > 0).all().all()
    a, b = np.log(energy.task / earlier), np.log(energy.task / energy.synthetic)
    diff = a.abs() - b.abs()
    row = {"processor": processor}
    for name, z in [("earlier", a), ("same", b)]:
        m, h = z.mean(), 2.3060 * z.sem()
        row[name], row[name + "_lo"], row[name + "_hi"] = np.exp([m, m - h, m + h])
    row["change"], row["hw"] = diff.mean(), 2.3060 * diff.sem()
    by_session = diff.groupby(level=0).mean()
    assert len(by_session) == 3
    row["session_hw"] = ci(by_session)[1]
    ratios.append(row)
table("detector_errors", ratios)
