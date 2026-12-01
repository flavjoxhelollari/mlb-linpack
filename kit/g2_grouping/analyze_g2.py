#!/usr/bin/env python3
"""Frozen analysis for G2 (PROTOCOL_G2.md). Run on the Mac or any machine with Python 3.10+:
  python3 analyze_g2.py OUTDIR MLB_G2_session_1.tar.gz MLB_G2_session_2.tar.gz ...
Standard library only. Writes g2_blocks.csv, g2_sessions.csv, g2_summary.json and g2_table.tex.
"""
import csv
import json
import math
from pathlib import Path
import sys
import tarfile
from statistics import mean, stdev

LOW, HIGH = 2, 64
PLANNED_SESSIONS, MIN_SESSIONS, MIN_BLOCKS = 4, 3, 2
MAX_DRIFT_W = 0.10
TIME_TOLERANCE = 0.05                                               # D3: relative error of the time forecast
STEP_W = 0.155
FORECAST = dict(time_us=2.115, gross_uJ=12.95, net_uJ=2.44)      # frozen before the EXP006 contrast
ORIGINAL = dict(                                                   # EXP006 contrast, one boot, 8 blocks
    time_us=[2.0871, 2.1337, 2.1259, 2.12, 2.0668, 2.073, 2.1623, 2.0933],
    gross_uJ=[11.8989, 14.0082, 17.7897, 10.5124, 16.2512, 10.156, 9.6043, 11.2411],
    net_uJ=[1.5121, 3.3897, 7.2277, -0.0298, 6.0076, -0.1702, -1.147, 0.8313])
KEYS = ("time_us", "gross_uJ", "net_uJ")
# Two sided 97.5% t quantiles by degrees of freedom (no SciPy needed).
T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060}


def interval(values):
    n = len(values)
    m = mean(values)
    if n < 2:
        return dict(n=n, mean=m, sd=None, se=None, low=None, high=None)
    sd = stdev(values)
    se = sd / math.sqrt(n)
    return dict(n=n, mean=m, sd=sd, se=se, low=m - T975[n - 1] * se, high=m + T975[n - 1] * se)


def read_archive(path, work):
    with tarfile.open(path) as tar:
        names = tar.getnames()
        for member in tar.getmembers():
            if member.issym() or member.islnk() or member.name.startswith(("/", "..")) or ".." in Path(member.name).parts:
                raise SystemExit(f"Unsafe member in {path}: {member.name}")
        try:
            tar.extractall(work, filter="data")
        except TypeError:
            tar.extractall(work)
    top = Path(work) / Path(names[0]).parts[0]
    manifest = json.loads((top / "manifest.json").read_text())
    status = (top / "status.txt").read_text().strip()
    blocks = []
    for d in sorted(top.glob("block_*")):
        if not (d / "slopes.csv").exists():
            continue
        with (d / "slopes.csv").open(newline="") as f:
            rows = {int(r["q"]): r for r in csv.DictReader(f)}
        a, b = rows[LOW], rows[HIGH]
        blocks.append(dict(
            session=manifest["session"], block=int(a["block"]),
            **{k: float(a[k]) - float(b[k]) for k in KEYS},
            idle_drift_W=float(a["idle_drift_W"]), max_gap_s=max(float(a["max_gap_s"]), float(b["max_gap_s"])),
            mean_net_W_low=float(a["mean_net_W"]), mean_net_W_high=float(b["mean_net_W"]),
            included=abs(float(a["idle_drift_W"])) <= MAX_DRIFT_W))
    return manifest, status, blocks


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    work = out / "extracted"
    work.mkdir(exist_ok=True)
    sessions, all_blocks, problems = [], [], []
    for i, path in enumerate(sys.argv[2:]):
        manifest, status, blocks = read_archive(path, work / str(i))
        if manifest.get("experiment") != "G2" or manifest.get("phase") != "session":
            raise SystemExit(f"{path} is not a G2 session archive")
        if tuple(manifest["q"]) != (LOW, HIGH) or "NV Power Mode: 10W" not in "\n".join(manifest["mode"]):
            problems.append(f"session {manifest['session']}: q or power mode differs from the protocol")
        kept = [b for b in blocks if b["included"]]
        valid = status == "complete_session" and len(kept) >= MIN_BLOCKS
        all_blocks += blocks
        sessions.append(dict(session=manifest["session"], boot_id=manifest["boot_id"], status=status,
                             blocks=len(blocks), blocks_included=len(kept), valid=valid,
                             uptime_at_start_s=manifest["uptime_at_start_s"],
                             **{k: mean(b[k] for b in kept) if kept else None for k in KEYS}))
    boots = [s["boot_id"] for s in sessions]
    if len(set(boots)) != len(boots):
        problems.append("two archives share a boot")
    if len({s["session"] for s in sessions}) != len(sessions):
        problems.append("a session number appears twice")
    valid = [s for s in sessions if s["valid"]]
    primary = {k: interval([s[k] for s in valid]) for k in KEYS}
    g = primary["gross_uJ"]
    enough = len(valid) >= MIN_SESSIONS and not problems
    decisions = dict(
        analyzable=enough,
        complete_as_planned=len(valid) == PLANNED_SESSIONS and not problems,
        D1_gross_saving_replicates=bool(enough and g["low"] > 0 and all(s["gross_uJ"] > 0 for s in valid)),
        D2_gross_forecast_inside_interval=bool(enough and g["low"] <= FORECAST["gross_uJ"] <= g["high"]),
        D3_time_forecast_within_5_percent=bool(enough and abs(primary["time_us"]["mean"] / FORECAST["time_us"] - 1) <= TIME_TOLERANCE),
        net_saving_resolved=bool(enough and primary["net_uJ"]["low"] > 0))
    kept = [b for b in all_blocks if b["included"]]
    within = {}
    for k in KEYS:
        resid = [b[k] - next(s[k] for s in valid if s["session"] == b["session"]) for b in kept
                 if any(s["session"] == b["session"] for s in valid)]
        dof = len(resid) - len(valid)
        within[k] = math.sqrt(sum(r * r for r in resid) / dof) if dof > 0 else None
    blocks_per = mean(s["blocks_included"] for s in valid) if valid else None
    variance = {k: dict(within_session_block_sd=within[k],
                        between_session_sd_of_means=primary[k]["sd"],
                        between_session_component_sd=(math.sqrt(max(primary[k]["sd"] ** 2 - within[k] ** 2 / blocks_per, 0))
                                                      if primary[k]["sd"] is not None and within[k] else None))
                for k in KEYS}
    with_original = {k: interval([s[k] for s in valid] + [mean(ORIGINAL[k])]) for k in KEYS}
    time_step = [STEP_W * abs(s["time_us"]) for s in valid]
    errors = {k: (primary[k]["mean"] - FORECAST[k]) / FORECAST[k] if valid else None for k in KEYS}
    summary = dict(protocol="PROTOCOL_G2.md", forecast=FORECAST, problems=problems, sessions=sessions,
                   relative_error_of_forecast=errors,
                   primary_session_level=primary, decisions=decisions, variance=variance,
                   secondary_with_original_boot=with_original,
                   original_boot=dict({k: mean(v) for k, v in ORIGINAL.items()}, blocks=8),
                   shared_idle_step_sensitivity_uJ=mean(time_step) if time_step else None,
                   excluded_blocks=[dict(session=b["session"], block=b["block"], idle_drift_W=b["idle_drift_W"])
                                    for b in all_blocks if not b["included"]])
    (out / "g2_summary.json").write_text(json.dumps(summary, indent=1))
    for name, rows in (("g2_blocks.csv", all_blocks), ("g2_sessions.csv", sessions)):
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    fmt = lambda v, d: "--" if v is None else f"{v:.{d}f}".replace("-", "$-$")  # noqa: E731
    lines = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrl@{}}", r"\toprule",
             r"Saving per update & Forecast & EXP006 boot & G2 boots & 95\% interval \\", r"\midrule"]
    for k, label, d in (("time_us", r"Time ($\mu$s)", 3), ("gross_uJ", r"Gross energy ($\mu$J)", 2),
                        ("net_uJ", r"Energy above idle ($\mu$J)", 2)):
        p = primary[k]
        cell = fmt(p["mean"], d) if k != "gross_uJ" else r"\textbf{" + fmt(p["mean"], d) + "}"
        lines.append(f"{label} & {FORECAST[k]:.{d}f} & {mean(ORIGINAL[k]):.{d}f} & {cell} & "
                     f"[{fmt(p['low'], d)}, {fmt(p['high'], d)}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    (out / "g2_table.tex").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(problems=problems, sessions=[(s["session"], s["valid"], s["gross_uJ"]) for s in sessions],
                          gross=g, net=primary["net_uJ"], time=primary["time_us"], decisions=decisions), indent=1))


if __name__ == "__main__":
    main()
