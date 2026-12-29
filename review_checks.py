"""Verify the processor comparison and periodic projections. Python 3.9+, standard library."""
from collections import Counter
from csv import DictReader, writer
from hashlib import sha256
import json
from pathlib import Path
from math import floor
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parent / "analysis" / "edge_ai_v16"
DATA = ROOT / "data"
SESSIONS = range(1, 5)
DEVICES = ("cpu", "gpu")
RULES = ("M1_frozen_eq11", "M2_loop_intercept", "M3_median_outside",
         "B1_affine_energy", "B2_choose_fastest")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(DictReader(f))


def interval(values, expected, description):
    """Two sided Student interval over four session means, df = 3."""
    require(len(values) == 4, "Expected four independent session values")
    center = mean(values)
    half = 3.182446305284263 * stdev(values) / 2
    result = tuple(round(v, 2) for v in (center, center - half, center + half))
    print(description, result)
    require(result == expected, description)


def processor_checks():
    rows = read_csv(DATA / "x1_trials.csv")
    predictions = json.loads((DATA / "x1_frozen_predictions.json").read_text())["predictions"]
    counts = sorted({p["count"] for p in predictions})
    require(len(counts) == len(predictions) == 7, "Expected seven request sizes")
    keys = [(s, b, n, d) for s in SESSIONS for b in range(1, 7)
            for n in counts for d in DEVICES]
    observed = [(int(r["session"]), int(r["block"]), int(r["count"]), r["processor"])
                for r in rows]
    require(Counter(observed) == Counter(keys), "Incomplete or duplicated processor pairs")
    task = dict(zip(observed, (float(r["task_J"]) for r in rows)))

    def score(sessions, rule):
        cost = oracle = gpu_only = 0.0
        matches = 0
        percentage, difference = [], []
        for p in predictions:
            n = p["count"]
            energy = {d: mean(task[s, b, n, d] for s in sessions for b in range(1, 7))
                      for d in DEVICES}
            choice = p[rule + "_choice"]
            best = min(energy.values())
            matches += energy[choice] == best
            cost += energy[choice]
            oracle += best
            gpu_only += energy["gpu"]
            if rule != RULES[-1]:
                pred = {d: p[rule + "_" + d + "_J"] for d in DEVICES}
                require(pred[choice] == min(pred.values()), "Incorrect energy choice")
                percentage.extend(100 * abs(pred[d] / energy[d] - 1) for d in DEVICES)
                difference.append(abs((pred["cpu"] - pred["gpu"]) -
                                      (energy["cpu"] - energy["gpu"])))
        return (matches, mean(percentage) if percentage else None,
                mean(difference) if difference else None, cost - gpu_only,
                cost, (cost - oracle) / len(counts))

    expected = [(6, 11.46, 0.382, 0.296), (4, 11.07, 1.136, 2.027),
                (6, 6.62, 0.138, 0.000), (4, 11.90, 1.187, 2.027),
                (5, None, None, 0.956)]
    print("Table 9: matches, MAPE (%), contrast MAE (J), excess (J)")
    model_path = ROOT.parents[1] / "kit/x1_crossover/x1_frozen_predictions.json"
    models = json.loads(model_path.read_text())
    require(models["predictions"] == predictions, "Processor prediction versions disagree")
    table = []
    for rule, ref, switch in zip(RULES, expected, (42253, 58866, 30809, 59989, 54448)):
        threshold = floor(models["predicted_crossover_count"][rule] + .5)
        require(threshold == switch, f"Switch count for {rule}")
        values = score(SESSIONS, rule)
        result = tuple(round(x, k) if x is not None else None
                       for x, k in zip(values, [0, 2, 3, 3]))
        print(rule, result)
        table.append((rule, threshold, *result, round(values[4], 2), round(values[5], 3)))
        require(result == ref, rule)
        if rule == RULES[0]:
            require(round(values[5], 3) == 0.060, "Primary regret")
    if sys.argv[1:]:
        out = ROOT.parent / "edge_ai_v19/output"
        out.mkdir(exist_ok=True)
        with (out / "processor_rules.csv").open("w", newline="") as f:
            csvout = writer(f, lineterminator="\n")
            csvout.writerow(("rule", "switch_count", "matches", "MAPE_pct", "contrast_MAE_J",
                             "excess_vs_GPU_J", "cost_J", "regret_per_request_J"))
            csvout.writerows(table)
    pairs = [(score([s], RULES[0]), score([s], RULES[1])) for s in SESSIONS]
    require(all(a[1] > b[1] and a[2] < b[2] for a, b in pairs), "Session comparison")
    for i, ref in enumerate(((0.368, 0.435), (1.091, 1.189))):
        mae = [pair[i][2] for pair in pairs]
        require((round(min(mae), 3), round(max(mae), 3)) == ref, "Session MAE")
    interval([b[4] - a[4] for a, b in pairs], (1.73, 1.45, 2.01), "Change in cost (J)")


def periodic_checks(folder):
    rows = [r for r in read_csv(ROOT / folder / "sessions.csv") if r["study"] == "T6"]
    keys = [(int(r["fps"]), int(r["session"])) for r in rows]
    require(Counter(keys) == Counter((f, s) for f in (4, 5) for s in SESSIONS),
            "Periodic session coverage")
    saving = {k: float(r["fp32_J"]) - float(r["fp16_J"]) for k, r in zip(keys, rows)}
    target = {k: .05 * float(r["fp32_J"]) for k, r in zip(keys, rows)}
    change = [1000 * (saving[5, s] - saving[4, s]) for s in SESSIONS]
    reduction = [1000 * (target[4, s] - target[5, s]) for s in SESSIONS]
    interval(change, (-0.76, -3.23, 1.71), "Change in saving (mJ/frame)")
    interval(reduction, (12.17, 12.04, 12.29), "Decrease in required saving (mJ/frame)")
    interval([a + b for a, b in zip(change, reduction)], (11.41, 9.05, 13.76),
             "Change in margin (mJ/frame)")
    interval([500 * saving[5, s] for s in SESSIONS], (29.24, 27.87, 30.61),
             "Projected module saving (J/km), assuming one frame every two meters")

    fp16 = {k: float(r["fp16_J"]) for k, r in zip(keys, rows)}
    per_km = [500 * fp16[5, s] - 400 * fp16[4, s] for s in SESSIONS]
    interval(per_km, (4.62, 4.21, 5.03), "Projected FP16 increase from 4 to 5 FPS (J/km)")


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--replayed"]), "Usage: python3 review_checks.py [--replayed]")
    for line in (ROOT / "INPUTS.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    processor_checks()
    periodic_checks("output" if sys.argv[1:] else "expected")
    print("Review checks passed.")
