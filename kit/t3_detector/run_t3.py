#!/usr/bin/env python3
"""T3: does a YOLO11n forecast calibrated on an earlier boot predict the task? (PROTOCOL_T3.md)

Jetson Orin NX at 10 W. Each session runs in a fresh boot: a warm up, then BLOCKS blocks. Every block runs,
for each path (cpu1, cpu4, gpu), the synthetic model call (../t2_detector/t2_worker.py) and the complete task
(../s1_selection/s1_worker.py, unchanged) at two counts, one fresh process each, in a seeded random order.
The independent forecast is frozen in FORECAST_T3.json (the T2 synthetic means). The synthetic call measured
in the same block gives the second forecast for the same task observations. Acquisition, idle anchors,
limits and the external load rule are those of S1 and T2.

Usage on the Jetson:
  python3 -u run_t3.py --phase smoke
  python3 -u run_t3.py --phase session --session K      (K = 1..3, one fresh boot each)
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t2_detector"))
sys.path.insert(0, str(HERE.parent / "s1_selection"))
import run_s1 as s1  # noqa: E402
from run_s1 import kit, archive_results, csv_write, json_read, json_write, run_lock  # noqa: E402
import run_t2 as t2  # noqa: E402

NS = 1_000_000_000
SEED = 261_124_300
SESSIONS, BLOCKS = 3, 3
CANDIDATES = ("cpu1", "cpu4", "gpu")
RUNGS = ("synthetic", "task")
COUNTS = {(r, c): t2.COUNTS[(r, c)] for r in RUNGS for c in CANDIDATES}
SMOKE_COUNTS = {k: t2.SMOKE_COUNTS[k] for k in COUNTS}
FIRST_IMAGE = {"cpu1": 436, "cpu4": 436, "gpu": 244}   # CPU tasks use images 436 to 499, not those of T2
SETTLE_UPTIME_S = 300
T2_OUT = Path.home() / "MLB_T2_detector"
OUT_ROOT = Path.home() / "MLB_T3"
FROZEN = ("run_t3.py", "analyze_t3.py", "PROTOCOL_T3.md", "FORECAST_T3.json")


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def uptime_s():
    return float(Path("/proc/uptime").read_text().split()[0])


def attempts():
    path = OUT_ROOT / "attempts.csv"
    return list(csv.DictReader(path.open(newline=""))) if path.exists() else []


def record_attempt(row):
    path = OUT_ROOT / "attempts.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def one(folder, rung, cand, count, label, reference):
    if rung == "task":
        r = s1.worker(folder, cand, count, FIRST_IMAGE[cand], label, reference)[0]
        return dict(run_id=r["run_id"], rung="task", candidate=cand, count=count, launch_ns=r["launch_ns"],
                    exit_ns=r["exit_ns"], ready_ns=r["ready_ns"], loop_start_ns=r["loop_start_ns"],
                    loop_end_ns=r["loop_end_ns"], quality=r["agreement"])
    return t2.rung_worker(folder, rung, cand, count, label)


def block(board, folder, session, b, reference, counts):
    schedule = [(r, c, n) for r in RUNGS for c in CANDIDATES for n in counts[(r, c)]]
    random.Random(SEED + 10 * session + b).shuffle(schedule)
    csv_write(folder / "schedule.csv", [dict(rung=r, candidate=c, count=n) for r, c, n in schedule])
    board.state(folder / "state_before.txt")
    raw = []
    with board.telemetry(folder):
        time.sleep(board.idle)
        pre_end = time.monotonic_ns()
        for i, (r, c, n) in enumerate(schedule, 1):
            time.sleep(board.recovery)
            raw.append(one(folder, r, c, n, f"s{session}b{b:02d}_{i}", reference))
            csv_write(folder / "processes.csv", raw)
        time.sleep(board.recovery + board.idle)
        post_end = time.monotonic_ns()
        json_write(folder / "idle_windows.json", {"pre_end_ns": pre_end, "post_end_ns": post_end})
        time.sleep(max(.5, board.gap + .1))
    board.state(folder / "state_after.txt")
    samples = board.samples(folder / "telemetry.csv")
    windows = [dict(run_id=r["run_id"], condition="gpu_task_t3", start_ns=r["launch_ns"], end_ns=r["exit_ns"],
                    duration_s=(r["exit_ns"] - r["launch_ns"]) / NS) for r in raw]
    anchors = kit.integrate(samples, windows, (pre_end, post_end), board)
    s1.load_guard(folder, raw, (pre_end, post_end), board.tail)
    by_id = {w["run_id"]: w for w in windows}
    records = [{**r, "session": session, "block": b, "order": i, "idle_W": by_id[r["run_id"]]["idle_W"],
                "process_s": by_id[r["run_id"]]["duration_s"], "gross_J": by_id[r["run_id"]]["gross_J"],
                "net_J": by_id[r["run_id"]]["net_J"], "max_temp_C": by_id[r["run_id"]]["max_active_temp_C"]}
               for i, r in enumerate(raw, 1)]
    json_write(folder / "quality.json", anchors)
    csv_write(folder / "trials.csv", records)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("smoke", "session"), required=True)
    p.add_argument("--session", type=int, choices=range(1, SESSIONS + 1))
    a = p.parse_args()
    if (a.phase == "session") != (a.session is not None):
        p.error("--session K is required with --phase session and only then")
    OUT_ROOT.mkdir(exist_ok=True)
    boot = boot_id()
    if a.phase == "session":
        done = [x for x in attempts() if x["status"] == "complete"]
        if any(int(x["session"]) == a.session for x in done):
            raise SystemExit(f"Session {a.session} is already complete. Run the next session.")
        if a.session > 1 and not any(int(x["session"]) == a.session - 1 for x in done):
            raise SystemExit(f"Session {a.session - 1} is not complete yet.")
        if any(x["boot_id"] == boot for x in attempts()):
            raise SystemExit("This boot already ran a T3 session attempt. Reboot the Jetson first.")
        if not (OUT_ROOT / "smoke_complete.json").exists():
            raise SystemExit("Run the smoke phase first: python3 -u run_t3.py --phase smoke")
        wait = SETTLE_UPTIME_S - uptime_s()
        if wait > 0:
            print(f"Uptime below {SETTLE_UPTIME_S} s. Waiting {wait:.0f} s before starting.", flush=True)
            time.sleep(wait)
    name = "smoke" if a.phase == "smoke" else f"session_{a.session}"
    out = OUT_ROOT / name
    target = Path.home() / f"MLB_T3_{name}.tar.gz"

    def interrupted(sig, _):
        raise KeyboardInterrupt(f"signal {sig}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    if out.exists():
        shutil.move(str(out), str(OUT_ROOT / f"{name}_failed_{time.strftime('%Y%m%dT%H%M%S')}"))
    out.mkdir()
    status = {"complete": False, "phase": a.phase, "session": a.session, "boot_id": boot, "uptime_at_start_s": uptime_s()}
    with run_lock(Path.home() / ".mlb_linpack_device"), run_lock(out):
        try:
            forecast = json_read(HERE / "FORECAST_T3.json")
            if {k: s1.sha(T2_OUT / "setup" / k) for k in forecast["t2_references_sha256"]} != forecast["t2_references_sha256"]:
                raise RuntimeError("The T2 quality references are missing or changed.")
            if {k: s1.sha(s1.HERE / k) for k in s1.FROZEN_HASH} != s1.FROZEN_HASH:
                raise RuntimeError("The S1 worker, postprocessing or converter differ from their frozen versions.")
            conversion = json_read(s1.ASSETS["torchscript_record"])
            if (conversion["torchscript_sha256"] != s1.sha(s1.ASSETS["torchscript"]) or
                    conversion["engine_sha256"] != s1.sha(s1.ASSETS["engine"]) or conversion["onnx_sha256"] != s1.sha(s1.ASSETS["onnx"])):
                raise RuntimeError("The TorchScript file does not match its conversion record.")
            reference = t2.S1_OUT / "reference_detections.json"
            if not reference.exists() or s1.sha(reference) != json_read(t2.S1_OUT / "reference_sha256.json")["sha256"]:
                raise RuntimeError(f"S1 reference detections missing or changed: {reference}")
            board = kit.Board(SimpleNamespace(device="jetson", experiment="t3", project=None, operands=None), out)
            import importlib
            inputs = out / "t3_inputs.json"
            paths = {k: str(v) for k, v in s1.ASSETS.items()}
            paths.update(synthetic_reference=str(T2_OUT / "setup" / "synthetic_reference.npy"),
                         layer_reference=str(T2_OUT / "setup" / "layer_reference.npy"))
            json_write(inputs, paths)
            t2.INPUTS = inputs
            s1.ASSETS_JSON = inputs
            kit.freeze(out / "inputs.json", json.loads(json.dumps(dict(
                experiment="t3_detector_independent_calibration", phase=a.phase, session=a.session, boot_id=boot,
                uptime_at_start_s=status["uptime_at_start_s"], seed=SEED, blocks=BLOCKS, candidates=CANDIDATES,
                rungs=RUNGS, counts={f"{r}_{c}": v for (r, c), v in COUNTS.items()}, first_image=FIRST_IMAGE,
                frozen={k: s1.sha(HERE / k) for k in FROZEN}, t2_worker_sha256=s1.sha(t2.HERE / "t2_worker.py"),
                s1_frozen=s1.FROZEN_HASH, s1_reference_sha256=s1.sha(reference),
                versions={m: importlib.import_module(m).__version__ for m in ("numpy", "tensorrt", "torch")},
                limits=dict(idle_s=board.idle, idle_tail_s=board.tail, recovery_s=board.recovery, gap_s=board.gap,
                            idle_drift_W=.10, max_Tj_C=60, external_load="T1 amendment 4; cpu4 processes exempt")))))
            source = out / "source"
            source.mkdir()
            for f in [*HERE.glob("*.py"), *HERE.glob("*.md"), *HERE.glob("*.json")]:
                shutil.copy2(f, source / f.name)
            warm = out / "warmup"
            warm.mkdir()
            for c in CANDIDATES:
                for r in RUNGS:
                    one(warm, r, c, SMOKE_COUNTS[(r, c)][0], "warmup", reference)
            records = []
            if a.phase == "smoke":
                board.idle, board.tail = s1.SMOKE_IDLE
                records = kit.attempt(out / "block_00", lambda f: block(board, f, 0, 0, reference, SMOKE_COUNTS))
                json_write(OUT_ROOT / "smoke_complete.json", {"utc": datetime.now(timezone.utc).isoformat(), "boot_id": boot})
            else:
                for b in range(1, BLOCKS + 1):
                    print(f"Session {a.session}, block {b} of {BLOCKS}", flush=True)
                    records.extend(kit.attempt(out / f"block_{b:02d}", lambda f: block(board, f, a.session, b, reference, COUNTS)))
            csv_write(out / "trials.csv", records)
            (out / "error.txt").unlink(missing_ok=True)
            status["complete"] = True
        except (Exception, KeyboardInterrupt) as error:
            (out / "error.txt").write_text(traceback.format_exc())
            status["error"] = str(error)
            print(f"{error}\nDetails: {out / 'error.txt'}", file=sys.stderr, flush=True)
        finally:
            if a.phase == "session":
                record_attempt(dict(session=a.session, folder=out.name, boot_id=boot,
                                    status="complete" if status["complete"] else "incomplete",
                                    finished_utc=datetime.now(timezone.utc).isoformat()))
                shutil.copy2(OUT_ROOT / "attempts.csv", out / "attempts.csv")
            archive_results(out, target, status)
    return 0 if status["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
