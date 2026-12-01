#!/usr/bin/env python3
"""Assemble the eight scored T1 blocks of one board under amendments 2 and 3 (AMENDMENT_T1_2.md, _3.md).

For block b = 1..8 the scored attempt is the completed attempt in the amendment 2 folder if that
block was rerun there, otherwise the completed attempt in the first folder, which must also pass the
external load rule. Every attempt that is not scored is listed with its reason. Then the frozen
analysis (analyze_t1.py) runs on the merged trials.
Usage: python3 merge_t1.py FIRST_FOLDER RERUN_FOLDER OUT_FOLDER [SUPERSEDED_FOLDER ...]
  Pi: MLB_T1_pi MLB_T1_pi_a2.  Jetson: MLB_T1_jetson MLB_T1_jetson_a4 OUT MLB_T1_jetson_a2 MLB_T1_jetson_a3
"""
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as kit  # noqa: E402
import analyze_t1  # noqa: E402
import t1_guard  # noqa: E402

BLOCKS = 8


def last_line(path):
    lines = [x for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []
    return lines[-1] if lines else "no error.txt"


def main():
    first, a2, out = (Path(x) for x in sys.argv[1:4])
    superseded = [Path(x) for x in sys.argv[4:]]   # folders whose blocks are all superseded (Jetson a2, a3)
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((a2 / "inputs.json").read_text())
    device, tail = frozen["device"], frozen["limits"]["idle_tail_s"]
    rerun = set(frozen["blocks"])
    records, report = [], dict(device=device, scored={}, not_scored=[])
    for folder, label in ((first, "first"), (a2, "a2")):
        for b in sorted(folder.glob("block_*")):
            for att in sorted(b.glob("attempt_*")):
                complete = (b / "complete.json").exists() and att == sorted(b.glob("attempt_*"))[-1]
                if not complete:
                    report["not_scored"].append(dict(folder=label, block=b.name, attempt=att.name,
                                                     reason=last_line(att / "error.txt")))
    for n in range(1, BLOCKS + 1):
        name = f"block_{n:02d}"
        source = a2 if n in rerun else first
        att = sorted((source / name).glob("attempt_*"))[-1]
        if not (source / name / "complete.json").exists():
            raise SystemExit(f"{source.name}/{name} is not complete")
        trials = list(csv.DictReader(open(att / "trials.csv")))
        if source is first:
            iw = json.loads((att / "idle_windows.json").read_text())
            windows = [dict(run_id=r["run_id"], start_ns=int(r["launch_ns"]), end_ns=int(r["exit_ns"])) for r in trials]
            t1_guard.check(kit, att, frozen["device"] == "jetson", windows, (iw["pre_end_ns"], iw["post_end_ns"]), tail)
        elif not (att / "external_load.json").exists():
            raise SystemExit(f"{name} in the amendment 2 folder has no external load record")
        if source is first and n in rerun:
            raise SystemExit("unreachable")
        report["scored"][name] = dict(folder="a2" if source is a2 else "first", attempt=att.name,
                                      external_load=json.loads((att / "external_load.json").read_text()))
        records.extend(trials)
    for n in sorted(rerun):
        name = f"block_{n:02d}"
        for att in sorted((first / name).glob("attempt_*")) if (first / name).exists() else []:
            if (first / name / "complete.json").exists() and att == sorted((first / name).glob("attempt_*"))[-1]:
                try:
                    iw = json.loads((att / "idle_windows.json").read_text())
                    trials = list(csv.DictReader(open(att / "trials.csv")))
                    windows = [dict(run_id=r["run_id"], start_ns=int(r["launch_ns"]), end_ns=int(r["exit_ns"])) for r in trials]
                    t1_guard.check(kit, att, device == "jetson", windows, (iw["pre_end_ns"], iw["post_end_ns"]), tail)
                    reason = ("passed the external load rule, superseded by the full rerun after the software update"
                              f" (amendment {frozen.get('amendment')})" if frozen.get("amendment") in (3, 4) else "passed the external load rule but was rerun")
                except RuntimeError as error:
                    reason = f"external load rule: {error}"
                report["not_scored"].append(dict(folder="first", block=name, attempt=att.name, reason=reason))
    for folder in superseded:
        for b in sorted(folder.glob("block_*")):
            for att in sorted(b.glob("attempt_*")):
                done = (b / "complete.json").exists() and att == sorted(b.glob("attempt_*"))[-1]
                reason = (f"superseded by {a2.name}" if done else last_line(att / "error.txt"))
                report["not_scored"].append(dict(folder=folder.name, block=b.name, attempt=att.name, reason=reason))
    with (out / "trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        w.writeheader()
        w.writerows(records)
    (out / "merge_report.json").write_text(json.dumps(report, indent=1))
    summary = analyze_t1.run(out / "trials.csv", HERE / "t1_frozen_predictions.json", out / "t1_summary.json")
    print(json.dumps(dict(scored={k: v["folder"] for k, v in report["scored"].items()},
                          not_scored=report["not_scored"], board=summary["board"]), indent=1))


if __name__ == "__main__":
    main()
