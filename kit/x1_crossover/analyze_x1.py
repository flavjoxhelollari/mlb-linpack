#!/usr/bin/env python3
"""X1 analysis, frozen with PROTOCOL_X1.md before any X1 data.

Usage: python3 analyze_x1.py MLB_X1_SQ192_Crossover_session_1.tar.gz ... [--out x1_results]
Accepts session archives or extracted session folders.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, median, stdev
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "x1_frozen_predictions.json"
FROZEN_SHA = "242aacd13d1096275bdc9b3599543da54d48a256f7afda0b29bd3794ac007b0b"
BOOT_SEED = 20261117
BOOT_REPS = 10_000
# Two sided Student quantiles: 95% and 90%, by degrees of freedom.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
        19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052,
        28: 2.048, 29: 2.045, 30: 2.042}


def load(paths):
    trials, warm = [], []
    tmp = tempfile.TemporaryDirectory()
    for path in map(Path, paths):
        if path.is_file():
            with tarfile.open(path) as archive:
                archive.extractall(tmp.name, filter="data")
            path = Path(tmp.name) / next(m for m in tarfile.open(path).getnames() if "/" not in m)
        status = json.loads((path / "status.json").read_text())
        if not status.get("complete"):
            raise SystemExit(f"{path} is not a complete session.")
        with (path / "trials.csv").open() as f:
            trials += list(csv.DictReader(f))
        with (path / "warmup.csv").open() as f:
            warm += list(csv.DictReader(f))
    for r in trials + warm:
        for k in ("count", "session"):
            r[k] = int(r[k])
        for k in ("task_J", "loop_J", "boundary_J", "task_s", "loop_s", "startup_s"):
            r[k] = float(r[k])
    return trials, warm


def interval(values):
    n = len(values)
    m = mean(values)
    half = T975[n - 1] * stdev(values) / n ** .5
    return dict(n=n, mean=m, sd=stdev(values), ci95=[m - half, m + half])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sessions", nargs="+")
    parser.add_argument("--out", type=Path, default=Path("x1_results"))
    args = parser.parse_args()
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != FROZEN_SHA:
        raise SystemExit("Frozen predictions differ from the declared file.")
    frozen = json.loads(FROZEN.read_text())
    counts = frozen["counts"]
    rules = frozen["rules"]["models"] + frozen["rules"]["baselines"]
    choice = {p["count"]: {r: p[f"{r}_choice"] for r in rules} for p in frozen["predictions"]}
    trials, warm = load(args.sessions)
    args.out.mkdir(exist_ok=True)

    energy = {}
    for r in trials:
        energy[(r["session"], r["block"]), r["count"], r["processor"]] = r["task_J"]
    blocks = sorted({b for b, _, _ in energy})
    for b in blocks:
        for n in counts:
            for p in ("cpu", "gpu"):
                if (b, n, p) not in energy:
                    raise SystemExit(f"Missing {p} {n} in block {b}.")
    pooled = {(n, p): mean(energy[b, n, p] for b in blocks) for n in counts for p in ("cpu", "gpu")}
    best = {n: min(("cpu", "gpu"), key=lambda p: pooled[n, p]) for n in counts}

    # Regret of a rule in a block: joules above the measured better processor, summed over the grid.
    regret = {r: [sum(energy[b, n, choice[n][r]] - energy[b, n, best[n]] for n in counts) for b in blocks]
              for r in rules}
    contrast = {r: [x - g for x, g in zip(regret[r], regret["B3_always_gpu"])] for r in rules if r != "B3_always_gpu"}
    primary = interval(contrast["M1_frozen_eq11"])
    lo, hi = primary["ci95"]
    primary["outcome"] = ("M1 lower regret than always GPU" if hi < 0 else
                          "M1 higher regret than always GPU" if lo > 0 else "unresolved")

    sessions = sorted({s for s, _ in blocks})
    by_session = [mean(c for (s, _), c in zip(blocks, contrast["M1_frozen_eq11"]) if s == k) for k in sessions]
    session_level = interval(by_session) if len(sessions) > 1 else None

    # Measured crossover: root of the OLS line of E_cpu - E_gpu against count, block bootstrap interval.
    def root(sample):
        xs = [n for b in sample for n in counts]
        ys = [energy[b, n, "cpu"] - energy[b, n, "gpu"] for b in sample for n in counts]
        mx, my = mean(xs), mean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        return mx - my / slope if slope > 0 else float("nan")
    rng = random.Random(BOOT_SEED)
    boots = sorted(v for v in (root([rng.choice(blocks) for _ in blocks]) for _ in range(BOOT_REPS)) if v == v)
    crossover = dict(point=root(blocks), ci95=[boots[int(.025 * len(boots))], boots[int(.975 * len(boots)) - 1]],
                     valid_bootstrap=len(boots), predicted=frozen["predicted_crossover_count"])

    accuracy = {}
    for model in [*frozen["rules"]["models"], "B1_affine_energy"]:
        err = [(p[f"{model}_{q}_J"] - pooled[p["count"], q], pooled[p["count"], q])
               for p in frozen["predictions"] for q in ("cpu", "gpu")]
        accuracy[model] = dict(bias_J=mean(e for e, _ in err), mae_J=mean(abs(e) for e, _ in err),
                               mape_pct=100 * mean(abs(e) / m for e, m in err),
                               correct_choices=sum(choice[n][model] == best[n] for n in counts))

    first = {p: [r for r in warm if r["processor"] == p] for p in ("cpu", "gpu")}
    scored = {p: [r for r in trials if r["processor"] == p and r["count"] == 96_000] for p in ("cpu", "gpu")}
    boot_effect = {p: dict(first_process_boundary_J=median(r["boundary_J"] for r in first[p]),
                           scored_boundary_J=median(r["boundary_J"] for r in scored[p]),
                           first_process_startup_s=median(r["startup_s"] for r in first[p]),
                           scored_startup_s=median(r["startup_s"] for r in scored[p]),
                           first_processes=len(first[p])) for p in ("cpu", "gpu")}

    table = [dict(count=n, cpu_J=pooled[n, "cpu"], gpu_J=pooled[n, "gpu"], better=best[n],
                  diff_ci95=interval([energy[b, n, "cpu"] - energy[b, n, "gpu"] for b in blocks])["ci95"],
                  **{f"{r}_choice": choice[n][r] for r in rules}) for n in counts]
    result = dict(blocks=len(blocks), sessions=sessions, primary_M1_minus_always_gpu_J=primary,
                  session_level_sensitivity=session_level,
                  secondary_regret_minus_always_gpu_J={r: interval(v) for r, v in contrast.items()},
                  mean_regret_J={r: mean(v) for r, v in regret.items()}, measured_crossover=crossover,
                  prediction_accuracy=accuracy, first_process_of_boot=boot_effect, per_count=table)
    (args.out / "x1_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.out / "x1_block_regret.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "block", *rules])
        for i, (s, b) in enumerate(blocks):
            w.writerow([s, b, *(regret[r][i] for r in rules)])
    print(json.dumps(dict(primary=primary, crossover=crossover["point"], crossover_ci95=crossover["ci95"]), indent=2))


if __name__ == "__main__":
    main()
