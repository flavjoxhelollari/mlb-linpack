#!/usr/bin/env python3
"""T3 frozen analysis (PROTOCOL_T3.md). Standard library only.
Usage: python3 analyze_t3.py OUTDIR MLB_T3_session_1.tar.gz MLB_T3_session_2.tar.gz MLB_T3_session_3.tar.gz

Per block and path, the cost per item of a rung is (E(high) - E(low)) / (high - low) over process windows, for
net energy, gross energy and process time. Two forecasts of the task cost per image:
  independent  the T2 synthetic mean, frozen in FORECAST_T3.json (earlier boot)
  same block   the synthetic call measured in the same block
D1 (primary, net, per path): task over the independent forecast, geometric mean of block ratios with a t
interval on the log scale over the nine blocks. Consistent if inside [0.5, 2], inconsistent if wholly outside,
unresolved otherwise or if any block ratio is not positive.
D2 (per path): paired difference in absolute log error, |ln(task/independent)| - |ln(task/same block)|, mean
and t interval over blocks. Positive means the same block forecast was closer.
Secondary: gross energy with the same rules, session level intervals over the three session means, and the
ratio of same block to frozen synthetic cost (how far the synthetic cost moved between boots).
"""
import csv
import json
import math
from pathlib import Path
import sys
import tarfile
from statistics import mean, stdev

CANDIDATES = ("cpu1", "cpu4", "gpu")
KEYS = {"net": ("net_J", "net_J"), "gross": ("gross_J", "gross_J"), "time": ("process_s", "time_s")}
BAND = (0.5, 2.0)
T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622,
        10: 2.2281, 11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448}
HERE = Path(__file__).resolve().parent


def interval(v):
    m = mean(v)
    if len(v) < 2:
        return dict(n=len(v), mean=m, low=None, high=None)
    h = T975[len(v) - 1] * stdev(v) / math.sqrt(len(v))
    return dict(n=len(v), mean=m, sd=stdev(v), low=m - h, high=m + h)


def ratio_interval(r):
    if any(x <= 0 for x in r):
        return dict(n=len(r), geometric_mean=None, low=None, high=None, nonpositive=sum(x <= 0 for x in r))
    i = interval([math.log(x) for x in r])
    return dict(n=len(r), geometric_mean=math.exp(i["mean"]), low=math.exp(i["low"]) if i["low"] is not None else None,
                high=math.exp(i["high"]) if i["high"] is not None else None, nonpositive=0)


def decide(ri):
    if ri["geometric_mean"] is None or ri["low"] is None:
        return "unresolved"
    if BAND[0] <= ri["low"] and ri["high"] <= BAND[1]:
        return "consistent"
    if ri["high"] < BAND[0] or ri["low"] > BAND[1]:
        return "inconsistent"
    return "unresolved"


def read(paths, work):
    rows, sessions = [], []
    for i, path in enumerate(paths):
        with tarfile.open(path) as tar:
            for m in tar.getmembers():
                if m.issym() or m.islnk() or m.name.startswith("/") or ".." in Path(m.name).parts:
                    raise SystemExit(f"Unsafe member in {path}: {m.name}")
            try:
                tar.extractall(work / str(i), filter="data")
            except TypeError:
                tar.extractall(work / str(i))
        top = next((work / str(i)).iterdir())
        status = json.loads((top / "status.json").read_text())
        if not status.get("complete") or status.get("phase") != "session":
            raise SystemExit(f"{path} is not a complete T3 session")
        sessions.append(dict(session=status["session"], boot_id=status["boot_id"], uptime_at_start_s=status["uptime_at_start_s"]))
        rows += list(csv.DictReader((top / "trials.csv").open(newline="")))
    return rows, sessions


def marginals(rows):
    groups, out = {}, {}
    for r in rows:
        groups.setdefault((int(r["session"]), int(r["block"]), r["candidate"], r["rung"]), []).append(r)
    for key, g in groups.items():
        counts = sorted({int(r["count"]) for r in g})
        if len(counts) != 2 or len(g) != 2:
            raise ValueError(f"{key}: needs one process at each of two counts")
        lo, hi = (next(r for r in g if int(r["count"]) == c) for c in counts)
        out[key] = {k: (float(hi[col]) - float(lo[col])) / (counts[1] - counts[0]) for k, (col, _) in KEYS.items()}
    return out


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    (out / "extracted").mkdir(exist_ok=True)
    rows, sessions = read(sys.argv[2:], out / "extracted")
    problems = []
    if len({s["boot_id"] for s in sessions}) != len(sessions):
        problems.append("two sessions share a boot")
    forecast = json.loads((HERE / "FORECAST_T3.json").read_text())["synthetic_per_inference"]
    m = marginals(rows)
    blocks = sorted({(s, b) for s, b, _, _ in m})
    res = dict(sessions=sessions, blocks=len(blocks), problems=problems, forecast=forecast, paths={})
    for c in CANDIDATES:
        res["paths"][c] = {}
        for k, (_, fk) in KEYS.items():
            task = [m[(s, b, c, "task")][k] for s, b in blocks]
            same = [m[(s, b, c, "synthetic")][k] for s, b in blocks]
            ind = forecast[c][fk]
            r_ind = ratio_interval([t / ind for t in task])
            r_same = ratio_interval([t / f for t, f in zip(task, same)])
            d = None
            if r_ind["nonpositive"] == 0 and r_same["nonpositive"] == 0:
                d = interval([abs(math.log(t / ind)) - abs(math.log(t / f)) for t, f in zip(task, same)])
            by_session = {}
            for (s, b), t in zip(blocks, task):
                by_session.setdefault(s, []).append(t / ind)
            sess = [math.exp(mean(math.log(x) for x in v)) for v in by_session.values() if all(x > 0 for x in v)]
            res["paths"][c][k] = dict(
                task=interval(task), same_block_synthetic=interval(same), independent_forecast=ind,
                task_over_independent=r_ind, decision_independent=decide(r_ind),
                task_over_same_block=r_same, decision_same_block=decide(r_same),
                abs_log_error_difference=d, session_level_task_over_independent=ratio_interval(sess) if sess else None,
                synthetic_drift_same_over_frozen=ratio_interval([f / ind for f in same]) if all(f > 0 for f in same) else None,
                mean_abs_percent_error_independent=100 * mean(abs(ind - t) / t for t in task) if all(t > 0 for t in task) else None,
                mean_abs_percent_error_same_block=100 * mean(abs(f - t) / t for t, f in zip(task, same)) if all(t > 0 for t in task) else None)
    res["decisions"] = {"D1_net": {c: res["paths"][c]["net"]["decision_independent"] for c in CANDIDATES},
                        "D1_gross": {c: res["paths"][c]["gross"]["decision_independent"] for c in CANDIDATES}}
    (out / "t3_result.json").write_text(json.dumps(res, indent=1))
    for c in CANDIDATES:
        for k in ("net", "gross"):
            v = res["paths"][c][k]; ri, rs, d = v["task_over_independent"], v["task_over_same_block"], v["abs_log_error_difference"]
            fmt = lambda x: "--" if x is None else f"{x:.3f}"  # noqa: E731
            print(f"{c:5s} {k:5s} independent {fmt(ri['geometric_mean'])} [{fmt(ri['low'])}, {fmt(ri['high'])}] {v['decision_independent']:12s}"
                  f" same block {fmt(rs['geometric_mean'])} [{fmt(rs['low'])}, {fmt(rs['high'])}]"
                  + (f"  error difference {d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]" if d else ""))
    print("problems:", problems)


if __name__ == "__main__":
    main()
