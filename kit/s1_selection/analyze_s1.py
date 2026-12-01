#!/usr/bin/env python3
"""S1 design check, frozen before calibration (PROTOCOL_S1_CALIBRATION.md).

From calibration processes only (Q in {1, 8, 64}), fit per candidate the affine models
  gross process energy  E_c(Q) = a_c + b_c Q        process time  T_c(Q) = a'_c + b'_c Q
by least squares over all calibration processes of that candidate. At each validation regime
Q in {1, 2, 4, 8, 16, 64, 256} (equal weights) the rules choose:
  F        energy forecast: the candidate with the lowest predicted gross energy
  fastest  timing rule: the candidate with the lowest predicted process time
  fixed    always cpu1, always cpu4, always gpu
The check reports, from calibration data alone:
  1. whether F differs from every fixed rule (F must choose two candidates across the weighted regimes)
  2. whether F differs from choose fastest
  3. the predicted weighted decision cost of each rule (gross J above the predicted best, summed)
  4. regimes where F's predicted margin over the next candidate is below 5% (near ties)
Verdict: "validate" if 1 and 2 hold, "fixed_only" if 1 fails, "timing_only" if 1 holds and 2 fails.
Usage: python3 analyze_s1.py TRIALS_CSV [OUT_JSON]
"""
import csv
import json
from pathlib import Path
import sys

CANDIDATES = ("cpu1", "cpu4", "gpu")
Q_VAL = (1, 2, 4, 8, 16, 64, 256)
NEAR_TIE = 0.05


def fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    return dict(intercept=a, slope=b, n=n, rmse=(sum(r * r for r in res) / max(n - 2, 1)) ** 0.5)


def run(trials_csv, out_json=None):
    rows = list(csv.DictReader(open(trials_csv)))
    present = {r["candidate"] for r in rows}
    cands = tuple(c for c in CANDIDATES if c in present)
    if len(cands) < 2:
        raise ValueError(f"need two candidates, found {sorted(present)}")
    models = {}
    for c in cands:
        mine = [r for r in rows if r["candidate"] == c]
        q = [float(r["q"]) for r in mine]
        models[c] = dict(energy=fit(q, [float(r["task_gross_J"]) for r in mine]),
                         time=fit(q, [float(r["task_s"]) for r in mine]),
                         net=fit(q, [float(r["task_net_J"]) for r in mine]))
    pred = lambda c, kind, q: models[c][kind]["intercept"] + models[c][kind]["slope"] * q  # noqa: E731
    table, choice = [], {"F": {}, "fastest": {}, **{f"always_{c}": {} for c in cands}}
    for q in Q_VAL:
        e = {c: pred(c, "energy", q) for c in cands}
        t = {c: pred(c, "time", q) for c in cands}
        f = min(e, key=e.get)
        fast = min(t, key=t.get)
        second = sorted(e.values())[1]
        choice["F"][q], choice["fastest"][q] = f, fast
        for c in cands:
            choice[f"always_{c}"][q] = c
        table.append(dict(q=q, predicted_gross_J=e, predicted_s=t, F=f, fastest=fast,
                          F_margin=(second - e[f]) / second, near_tie=(second - e[f]) / second < NEAR_TIE))
    best = {row["q"]: min(row["predicted_gross_J"].values()) for row in table}
    cost = {rule: sum(next(r for r in table if r["q"] == q)["predicted_gross_J"][picks[q]] - best[q] for q in Q_VAL)
            for rule, picks in choice.items()}
    differs_fixed = {c: any(choice["F"][q] != c for q in Q_VAL) for c in cands}
    differs_fastest = any(choice["F"][q] != choice["fastest"][q] for q in Q_VAL)
    verdict = ("fixed_only" if not all(differs_fixed.values()) else "validate" if differs_fastest else "timing_only")
    result = dict(models=models, q_validation=Q_VAL, table=table, choices={k: {str(q): v for q, v in d.items()}
                                                                            for k, d in choice.items()},
                  predicted_decision_cost_J=cost, F_differs_from_fixed=differs_fixed,
                  F_differs_from_fastest=differs_fastest, verdict=verdict)
    if out_json:
        Path(out_json).write_text(json.dumps(result, indent=1))
    return result


def main():
    r = run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    for c, m in r["models"].items():
        print(f"{c:5s} energy {m['energy']['intercept']:.3f} + {m['energy']['slope']:.4f} Q J (rmse {m['energy']['rmse']:.3f}),"
              f" time {m['time']['intercept']:.3f} + {m['time']['slope']:.4f} Q s")
    print(" Q    F      fastest  margin")
    for row in r["table"]:
        print(f"{row['q']:4d}  {row['F']:5s}  {row['fastest']:7s}  {100 * row['F_margin']:5.1f}%{'  near tie' if row['near_tie'] else ''}")
    print("predicted decision cost (J):", {k: round(v, 2) for k, v in r["predicted_decision_cost_J"].items()})
    print("F differs from fixed rules:", r["F_differs_from_fixed"], " from fastest:", r["F_differs_from_fastest"])
    print("verdict:", r["verdict"])


if __name__ == "__main__":
    main()
