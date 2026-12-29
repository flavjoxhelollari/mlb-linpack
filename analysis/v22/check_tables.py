"""Check the printed ratios, confidence limits and error differences without LaTeX."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

here = Path(__file__).resolve().parent
out = here / "output"
rev = here.parent / "edge_ai_v19" / "output"
base = here.parent / "edge_ai_v16" / "output"
published = pd.read_csv(here / "table7.csv", dtype=str).set_index(
    ["board", "device", "mode"], verify_integrity=True
)
if len(published) != 10:
    raise ValueError("Expected ten ratios in Table 7")
measurements = pd.read_csv(rev / "classifier_loop.csv")
nano = pd.read_csv(base / "nano_transfer.csv")
blocks = pd.read_csv(base / "nano_blocks.csv")
above, inside, values = 0, 0, []
for label, board, dev in [
    ("Pi 5", "pi", "cpu"),
    ("Orin NX", "jetson", "cpu"),
    ("Orin NX", "jetson", "cuda"),
    ("Orin Nano", "nano", "cpu"),
    ("Orin Nano", "nano", "cuda"),
]:
    for mode in ("train", "infer"):
        if board == "nano":
            metric = dev + (".train/net_J_per_unit" if mode == "train" else ".infer/net_J_pass")
            part = blocks[(blocks.study == "t1") & (blocks.metric == metric)]
            (item,) = nano[(nano.processor == dev) & (nano.operation == mode)].itertuples()
            measured = part.value * (2800 if mode == "train" else 1)
            ratio = measured / item.forecast_J
        else:
            part = measurements[
                (measurements.board == board)
                & (measurements.device == dev)
                & (measurements["mode"] == mode)
            ]
            ratio = part.measured_J / part.forecast_J
        if sorted(part.block) != list(range(1, 9)):
            raise ValueError(f"Missing or duplicate blocks for {label} {dev} {mode}")
        z = np.log(ratio)
        triple = np.exp(z.mean() + np.array([0, -1, 1]) * t.ppf(0.975, 7) * z.sem())
        if board == "nano":
            np.testing.assert_allclose(triple, [item.geometric_ratio, item.lo, item.hi], rtol=1e-9)
        expected = published.loc[(label, dev, mode), ["ratio", "lo", "hi"]]
        for x, printed in zip(triple, expected):
            if format(x, "." + str(len(printed.split(".")[1])) + "f") != printed:
                raise ValueError(f"{label} {dev} {mode} computed {x} but found {printed}")
        above += int(triple[1] > 2)
        inside += int(triple[1] >= 0.5 and triple[2] <= 2)
        values.append([label, dev, mode, *triple])
if (above, inside) != (9, 1):
    raise ValueError("Interval classification changed")
pd.DataFrame(values, columns=["board", "device", "mode", "ratio", "lo", "hi"]).to_csv(
    out / "figure6_table7.csv", index=False
)
print("Figure 6 matches Table 7 at printed precision for all 10 ratios and 20 limits.")

detector = pd.read_csv(out / "detector_errors.csv").set_index("processor", verify_integrity=True)
reported = pd.read_csv(here / "table8.csv").set_index("processor", verify_integrity=True)
if set(detector.index) != set(reported.index) or len(detector) != 3:
    raise ValueError("Unexpected detector paths in Table 8")
for path, row in detector.iterrows():
    for metric in ("earlier", "same", "change"):
        m = row[metric]
        widths = (
            [row.hw] if metric == "change" else [row[metric + "_hi"] - m, m - row[metric + "_lo"]]
        )
        if reported.at[path, metric] != round(m, 3) or any(
            round(w, 3) != reported.at[path, metric + "_hw"] for w in widths
        ):
            raise ValueError(f"Table 8 mismatch for {path} {metric}")
print("Table 8 matches all three detector paths across 108 processes.")
