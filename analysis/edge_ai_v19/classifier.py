"""Reconstruct the Orin NX and Pi points in Fig. 6 from the original trials."""
import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUT = BASE / "output"


def reconstruct(inference_column):
    for line in (BASE / "INPUTS.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((BASE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input checksum mismatch for {name}")
    spec = json.loads((ROOT / "kit/t1_complete_task/t1_frozen_predictions.json").read_text())
    for board, devices, low in (("jetson", ["cpu", "cuda"], 40), ("pi", ["cpu"], 100)):
        runs = {}
        with (ROOT / f"paper/data/t1/final_{board}/trials.csv").open(newline="") as src:
            for row in csv.DictReader(src):
                if row["mode"] == "infer" and int(row["passes"]) == 1:
                    continue  # The one shot process has no inner loop measurement.
                key = row["device"], row["mode"], int(row["block"]), int(row["passes"])
                if key in runs:
                    raise ValueError(f"Duplicate {board} trial {key}")
                runs[key] = float(row["loop_net_J" if row["mode"] == "train" else inference_column])
        for device in devices:
            for mode, count in (("train", "updates_per_training"), ("infer", "windows_per_pass")):
                predicted = spec["full_model_uJ"][board][mode + "_" + device] * spec["task"][count] * 1e-6
                for block in range(1, 9):
                    if mode == "train":
                        measured = runs[device, mode, block, 1]
                    else:
                        # Use the two larger counts for both measurement boundaries.
                        measured = (runs[device, mode, block, 2*low] - runs[device, mode, block, low]) / low
                    yield board, device, mode, block, measured, predicted


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    # Keep the published Fig. 6 and Table 7 definitions independently reproducible.
    for kind, column in (("classifier", "task_net_J"), ("classifier_loop", "loop_net_J")):
        rows = list(reconstruct(column))
        with (OUT / (kind + ".csv")).open("w", newline="") as dest:
            writer = csv.writer(dest, lineterminator="\n")
            writer.writerow(["board", "device", "mode", "block", "measured_J", "forecast_J"])
            writer.writerows(rows)
