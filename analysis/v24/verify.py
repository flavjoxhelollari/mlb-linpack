"""Check v24 outputs against the archived tables and independent session means."""
import csv
from math import isclose
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
T_975_DF3 = 3.182446305284263


def read(path, key):
    records = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            identity = row.pop(key)
            if identity in records:
                raise ValueError(f"{path}: duplicate {identity}")
            records[identity] = {col: float(number) for col, number in row.items()}
    return records


def compare(actual, expected, name, tolerance):
    if actual.keys() != expected.keys():
        raise ValueError(f"{name}: unexpected row keys")
    for row, values in expected.items():
        if actual[row].keys() != values.keys():
            raise ValueError(f"{name}: unexpected columns in {row}")
        for key, val in values.items():
            if not isclose(actual[row][key], val, rel_tol=0, abs_tol=tolerance):
                raise ValueError(f"{name}: {row} / {key} disagrees with the reference")


def main():
    sessions = read(HERE / "output/distance_sessions.csv", "session")
    summary = read(HERE / "output/distance_summary.csv", "metric")
    compare(sessions, read(HERE / "expected/distance_sessions.csv", "session"),
            "Session projections", 1e-9)
    compare(summary, read(HERE / "expected/distance_summary.csv", "metric"),
            "Distance estimates", 1e-8)

    # Cross-check using the original session table rather than the window input.
    source = HERE.parent / "edge_ai_v16/output/sessions.csv"
    reference = {str(i): {} for i in range(1, 5)}
    with source.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["study"] != "T6":
                continue
            values = reference[row["session"]]
            count = {"4": 400, "5": 500}[row["fps"]]
            for precision in ("fp16", "fp32"):
                key = f"{precision}_{row['fps']}fps"
                if key in values:
                    raise ValueError(f"Repeated session and rate for {key}")
                values[key] = count * float(row[precision + "_J"])
    for values in reference.values():
        values["fp16_5_minus_4"] = values["fp16_5fps"] - values["fp16_4fps"]
        values["fp32_minus_fp16_5"] = values["fp32_5fps"] - values["fp16_5fps"]
    # The base CSV prints ten significant digits for joules per frame.
    compare(sessions, reference, "Base replay", 1e-6)
    ref_summary = {}
    for key in reference["1"]:
        obs = [session[key] for session in reference.values()]
        ref_summary[key] = dict(sessions=4, mean_J_km=mean(obs),
                                half_width_95_J_km=T_975_DF3 * stdev(obs) / 2)
    compare(summary, ref_summary, "Paired intervals", 2e-6)
    print("v24 replay passed. Both distance tables matched over four paired sessions.")


if __name__ == "__main__":
    main()
