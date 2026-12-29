"""Rebuild the v22 calibration and detector extracts from tracked archives."""

import hashlib
import json
import tarfile
from pathlib import Path

import pandas as pd

here = Path(__file__).resolve().parent
repo = here.parents[1]
out = here / "output"
out.mkdir(exist_ok=True)
manifest = (here / "INPUTS.sha256").read_text().splitlines()
if len(manifest) != 6:
    raise ValueError("Expected five raw archives and one frozen forecast")
for line in manifest:
    digest, filename = line.split(maxsplit=1)
    if hashlib.sha256((repo / filename).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Input checksum mismatch for {filename}")


def trials(name, member):
    with tarfile.open(repo / "data/raw" / name, "r:gz") as src:
        target = src.getmember(member)
        if not target.isfile():
            raise ValueError(f"Expected a regular file for {member}")
        return pd.read_csv(src.extractfile(target), float_precision="round_trip")


rows = []
for board in ("pi", "jetson"):
    data = trials(f"l1_loop_ladder/MLB_L1_{board}_results.tar.gz", f"MLB_L1_{board}/trials.csv")
    data = data[data.rung.isin(["s0_synthetic", "s1_dataloader"])].copy()
    data["path"] = board + "_" + data.device
    rows.append(data[["path", "block", "rung", "loop_net_J", "units"]])
calibration = pd.concat(rows).sort_values(["path", "block", "rung"])
calibration.to_csv(out / "calibration.csv", index=False, lineterminator="\n")

forecast = json.loads((repo / "kit/t3_detector/FORECAST_T3.json").read_text())[
    "synthetic_per_inference"
]
rows = []
for n in (1, 2, 3):
    data = trials(f"t3_detector_restarts/MLB_T3_session_{n}.tar.gz", f"session_{n}/trials.csv")
    if not (data.session == n).all() or len(data) != 36:
        raise ValueError(f"Invalid session {n}")
    data["earlier_J"] = data.candidate.map({c: forecast[c]["net_J"] for c in forecast})
    rows.append(data[["session", "block", "candidate", "rung", "count", "net_J", "earlier_J"]])
detector = pd.concat(rows).sort_values(["session", "block", "candidate", "rung", "count"])
detector.to_csv(out / "detector.csv", index=False, lineterminator="\n")
print(
    f"Verified six inputs. Extracted {len(calibration)} calibration rows and {len(detector)} detector trials."
)
