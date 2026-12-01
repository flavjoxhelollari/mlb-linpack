#!/usr/bin/env python3
"""T4: YOLO11n on TensorRT FP16 against FP32, with the synthetic forecast of each (PROTOCOL_T4.md).

Jetson Orin NX at 10 W. Phases:
  build     build the FP16 engine (make_fp16_engine.py), then the quality pilot on calibration images 0 to 99
            and one synthetic call. The pilot freezes the FP16 quality gates in t4_gates.json. Unscored.
  smoke     one unscored block at small counts with short idle windows.
  session   six scored blocks in one fresh boot. Every block runs, for each precision (fp32, fp16), the
            synthetic model call (../t2_detector/t2_worker.py) and the complete task
            (../s1_selection/s1_worker.py), both unchanged, at 16 and 256 items, one fresh process each,
            in a seeded random order. Acquisition, idle anchors, limits and the external load rule are
            those of S1, T2 and T3.

Usage on the Jetson:
  python3 -u run_t4.py --phase build
  python3 -u run_t4.py --phase smoke
  sudo reboot      then, after the reboot:      python3 -u run_t4.py --phase session
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t2_detector"))
sys.path.insert(0, str(HERE.parent / "s1_selection"))
import run_s1 as s1  # noqa: E402
from run_s1 import kit, archive_results, csv_write, json_read, json_write, run_lock  # noqa: E402

NS = 1_000_000_000
SEED = 261_201_400
BLOCKS = 6
PRECISIONS = ("fp32", "fp16")
RUNGS = ("synthetic", "task")
COUNTS = (16, 256)                 # as the T2 and T3 GPU rows
SMOKE_COUNTS = (2, 4)
FIRST_IMAGE = 244                  # images 244 to 499, with S1 reference detections
PILOT_FIRST, PILOT_N = 0, 100      # calibration images, never scored in T2, T3 or T4
SETTLE_UPTIME_S = 300
FP32_TASK_GATE = 0.98              # S1 gpu gate
FP32_SYNTHETIC_TOL = 1e-2          # T2 gpu synthetic tolerance
FP16_TASK_FLOOR = 0.90             # below this pilot agreement minus 0.02, FP16 is not the same task
FP16_SYNTHETIC_CEILING = 5e-2
OUT = Path.home() / "MLB_T4_fp16"
ASSET_DIR = Path.home() / "t4_assets"
FP16_ENGINE = ASSET_DIR / "yolo11n_fp16_b1.engine"
T2_OUT = Path.home() / "MLB_T2_detector"
S1_OUT = Path.home() / "MLB_S1_jetson_calibration"
FROZEN = ("run_t4.py", "analyze_t4.py", "PROTOCOL_T4.md", "make_fp16_engine.py")
T2_REFS = {"synthetic_reference.npy": "c1a792a86407b34dd98e23798475961b134ce04844ac7b26faab314890965275"}


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def uptime_s():
    return float(Path("/proc/uptime").read_text().split()[0])


def env():
    e = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    e.pop("NVIDIA_TF32_OVERRIDE", None)   # AMENDMENT_S1_2.md
    return e


def assets_json(precision):
    return OUT / f"assets_{precision}.json"


def write_assets():
    for p in PRECISIONS:
        paths = {k: str(v) for k, v in s1.ASSETS.items()}
        if p == "fp16":
            paths["engine"] = str(FP16_ENGINE)
        paths["synthetic_reference"] = str(T2_OUT / "setup" / "synthetic_reference.npy")
        json_write(assets_json(p), paths)


def launch(folder, argv, rid):
    folder = Path(folder).resolve()
    with (folder / f"{rid}.log").open("w") as log:
        start = time.monotonic_ns()
        done = subprocess.run(argv, env=env(), stdout=log, stderr=subprocess.STDOUT, timeout=3600, cwd=folder)
        end = time.monotonic_ns()
    if done.returncode:
        raise RuntimeError(f"{rid} exited {done.returncode}. See {folder / (rid + '.log')}")
    return start, end


def one(folder, rung, precision, count, label, reference, gates, first=FIRST_IMAGE):
    """One fresh process on core 0, with the T4 quality gate applied to its record."""
    folder = Path(folder).resolve()
    rid = f"gpu_t4_{rung}_{precision}_C{count}_{label}"
    out = folder / f"{rid}.json"
    if rung == "task":
        argv = ["taskset", "-c", "0", sys.executable, str(s1.HERE / "s1_worker.py"), "gpu", str(count), str(first),
                str(assets_json(precision)), str(out), str(reference)]
        cwd_worker = s1.HERE
    else:
        argv = ["taskset", "-c", "0", sys.executable, str(HERE.parent / "t2_detector" / "t2_worker.py"), "synthetic",
                "gpu", str(count), str(assets_json(precision)), str(out)]
        cwd_worker = HERE.parent / "t2_detector"
    # The workers import their sibling modules, so they run from their own folders.
    with (folder / f"{rid}.log").open("w") as log:
        start = time.monotonic_ns()
        done = subprocess.run(argv, env=env(), stdout=log, stderr=subprocess.STDOUT, timeout=3600, cwd=cwd_worker)
        end = time.monotonic_ns()
    if done.returncode:
        raise RuntimeError(f"{rid} exited {done.returncode}. See {folder / (rid + '.log')}")
    rec = json_read(out)
    if not start < rec["loop_start_ns"] <= rec["loop_end_ns"] < end:
        raise RuntimeError(f"{rid}: markers outside the process window")
    if rung == "task":
        quality = rec["agreement"]
        gate = gates[f"task_{precision}"] if gates else None
        if gate is not None and quality < gate:
            raise RuntimeError(f"{rid}: detection agreement {quality:.4f} below the gate {gate}")
    else:
        quality = rec["relative_error"]
        gate = gates[f"synthetic_{precision}"] if gates else None
        if gate is not None and quality > gate:
            raise RuntimeError(f"{rid}: synthetic output error {quality:.2e} above {gate:.0e}")
    print(f"  {rid}: process {(end - start) / NS:.2f} s, loop {(rec['loop_end_ns'] - rec['loop_start_ns']) / NS:.2f} s,"
          f" quality {quality:.4g}", flush=True)
    return dict(run_id=rid, rung=rung, precision=precision, count=count, launch_ns=start, exit_ns=end,
                ready_ns=rec["ready_ns"], loop_start_ns=rec["loop_start_ns"], loop_end_ns=rec["loop_end_ns"],
                quality=quality, detections=rec.get("detections"))


def build(reference):
    """Engine, then the pilot that freezes the FP16 gates. Nothing here is scored."""
    record = ASSET_DIR / "yolo11n_fp16_b1.json"
    if not FP16_ENGINE.exists():
        ASSET_DIR.mkdir(exist_ok=True)
        launch(OUT, [sys.executable, str(HERE / "make_fp16_engine.py"), str(s1.ASSETS["onnx"]), str(FP16_ENGINE),
                     str(record)], "engine_build")
    rec = json_read(record)
    if rec["engine_sha256"] != s1.sha(FP16_ENGINE) or rec["onnx_sha256"] != s1.sha(s1.ASSETS["onnx"]):
        raise RuntimeError("The FP16 engine does not match its build record.")
    pilot = OUT / "pilot"
    pilot.mkdir(exist_ok=True)
    got = {}
    for p in PRECISIONS:
        got[f"task_{p}"] = one(pilot, "task", p, PILOT_N, "pilot", reference, None, first=PILOT_FIRST)["quality"]
        got[f"synthetic_{p}"] = one(pilot, "synthetic", p, 4, "pilot", reference, None)["quality"]
    task16, syn16 = got["task_fp16"], got["synthetic_fp16"]
    task_gate = math.floor((task16 - 0.02) * 100) / 100
    if task_gate < FP16_TASK_FLOOR:
        raise RuntimeError(f"FP16 agreement {task16:.4f} on images 0 to 99 gives a gate below {FP16_TASK_FLOOR}. Stop: "
                           "FP16 detections differ too much from the FP32 reference to count as the same task.")
    if syn16 > FP16_SYNTHETIC_CEILING / 2:
        raise RuntimeError(f"FP16 synthetic error {syn16:.2e} is above {FP16_SYNTHETIC_CEILING / 2:.1e}. Stop.")
    digits = 10 ** math.floor(math.log10(2 * syn16)) if syn16 > 0 else 1e-3
    syn_tol = max(FP32_SYNTHETIC_TOL, math.ceil(2 * syn16 / digits) * digits)
    gates = dict(task_fp32=FP32_TASK_GATE, synthetic_fp32=FP32_SYNTHETIC_TOL, task_fp16=task_gate,
                 synthetic_fp16=syn_tol, pilot=got, engine_sha256=rec["engine_sha256"],
                 rule="task_fp16 = floor((pilot agreement - 0.02) x 100) / 100, at least 0.90; synthetic_fp16 = "
                      "max(1e-2, 2 x pilot error rounded up to one significant digit)",
                 utc=datetime.now(timezone.utc).isoformat())
    kit.freeze(OUT / "t4_gates.json", gates)
    print(f"Gates frozen: {json.dumps({k: v for k, v in gates.items() if k not in ('rule', 'pilot')})}", flush=True)
    return gates


def block(board, folder, b, reference, gates, counts):
    schedule = [(r, p, n) for r in RUNGS for p in PRECISIONS for n in counts]
    random.Random(SEED + b).shuffle(schedule)
    csv_write(folder / "schedule.csv", [dict(rung=r, precision=p, count=n) for r, p, n in schedule])
    board.state(folder / "state_before.txt")
    raw = []
    with board.telemetry(folder):
        time.sleep(board.idle)
        pre_end = time.monotonic_ns()
        for i, (r, p, n) in enumerate(schedule, 1):
            time.sleep(board.recovery)
            raw.append(one(folder, r, p, n, f"b{b:02d}_{i}", reference, gates))
            csv_write(folder / "processes.csv", raw)
        time.sleep(board.recovery + board.idle)
        post_end = time.monotonic_ns()
        json_write(folder / "idle_windows.json", {"pre_end_ns": pre_end, "post_end_ns": post_end})
        time.sleep(max(.5, board.gap + .1))
    board.state(folder / "state_after.txt")
    samples = board.samples(folder / "telemetry.csv")
    windows = [dict(run_id=r["run_id"], condition="gpu_task_t4", start_ns=r["launch_ns"], end_ns=r["exit_ns"],
                    duration_s=(r["exit_ns"] - r["launch_ns"]) / NS) for r in raw]
    anchors = kit.integrate(samples, windows, (pre_end, post_end), board)
    s1.load_guard(folder, [dict(r, candidate="gpu") for r in raw], (pre_end, post_end), board.tail)
    by_id = {w["run_id"]: w for w in windows}
    records = [{**r, "block": b, "order": i, "idle_W": by_id[r["run_id"]]["idle_W"],
                "process_s": by_id[r["run_id"]]["duration_s"], "gross_J": by_id[r["run_id"]]["gross_J"],
                "net_J": by_id[r["run_id"]]["net_J"], "max_temp_C": by_id[r["run_id"]]["max_active_temp_C"]}
               for i, r in enumerate(raw, 1)]
    json_write(folder / "quality.json", anchors)
    csv_write(folder / "trials.csv", records)
    return records


def attempts():
    path = OUT / "attempts.csv"
    return list(csv.DictReader(path.open(newline=""))) if path.exists() else []


def record_attempt(row):
    path = OUT / "attempts.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("build", "smoke", "session"), required=True)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    boot = boot_id()
    if a.phase == "session":
        if any(x["status"] == "complete" for x in attempts()):
            raise SystemExit("The T4 session is already complete.")
        if any(x["boot_id"] == boot for x in attempts()):
            raise SystemExit("This boot already ran a T4 session attempt. Reboot the Jetson first: sudo reboot")
        if not (OUT / "smoke" / "complete.json").exists():
            raise SystemExit("Run the smoke phase first: python3 -u run_t4.py --phase smoke")
        wait = SETTLE_UPTIME_S - uptime_s()
        if wait > 0:
            print(f"Uptime below {SETTLE_UPTIME_S} s. Waiting {wait:.0f} s before starting.", flush=True)
            time.sleep(wait)
    if a.phase in ("smoke", "session") and not (OUT / "t4_gates.json").exists():
        raise SystemExit("Run the build phase first: python3 -u run_t4.py --phase build")
    target = Path.home() / f"MLB_T4_{a.phase}.tar.gz"

    def interrupted(sig, _):
        raise KeyboardInterrupt(f"signal {sig}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    status = {"complete": False, "phase": a.phase, "boot_id": boot, "uptime_at_start_s": uptime_s()}
    with run_lock(Path.home() / ".mlb_linpack_device"), run_lock(OUT):
        try:
            if {k: s1.sha(s1.HERE / k) for k in s1.FROZEN_HASH} != s1.FROZEN_HASH:
                raise RuntimeError("The S1 worker, postprocessing or converter differ from their frozen versions.")
            if {k: s1.sha(T2_OUT / "setup" / k) for k in T2_REFS} != T2_REFS:
                raise RuntimeError("The T2 synthetic reference is missing or changed.")
            reference = S1_OUT / "reference_detections.json"
            if not reference.exists() or s1.sha(reference) != json_read(S1_OUT / "reference_sha256.json")["sha256"]:
                raise RuntimeError(f"S1 reference detections missing or changed: {reference}")
            board = kit.Board(SimpleNamespace(device="jetson", experiment="t4", project=None, operands=None), OUT)
            import importlib
            write_assets()
            kit.freeze(OUT / "inputs.json", json.loads(json.dumps(dict(
                experiment="t4_fp16_tensorrt", seed=SEED, blocks=BLOCKS, precisions=PRECISIONS, rungs=RUNGS,
                counts=COUNTS, first_image=FIRST_IMAGE, pilot_images=[PILOT_FIRST, PILOT_FIRST + PILOT_N - 1],
                frozen={k: s1.sha(HERE / k) for k in FROZEN}, s1_frozen=s1.FROZEN_HASH,
                t2_worker_sha256=s1.sha(HERE.parent / "t2_detector" / "t2_worker.py"), t2_references=T2_REFS,
                s1_reference_sha256=s1.sha(reference),
                assets={k: dict(path=str(v), sha256=s1.sha(v)) for k, v in s1.ASSETS.items()},
                versions={m: importlib.import_module(m).__version__ for m in ("numpy", "tensorrt", "torch")},
                limits=dict(idle_s=board.idle, idle_tail_s=board.tail, recovery_s=board.recovery, gap_s=board.gap,
                            idle_drift_W=.10, max_Tj_C=60, external_load="T1 amendment 4")))))
            source = OUT / "source"
            source.mkdir(exist_ok=True)
            for f in [*HERE.glob("*.py"), *HERE.glob("*.md")]:
                shutil.copy2(f, source / f.name)
            if a.phase == "build":
                build(reference)
            else:
                gates = json_read(OUT / "t4_gates.json")
                if gates["engine_sha256"] != s1.sha(FP16_ENGINE):
                    raise RuntimeError("The FP16 engine changed after its gates were frozen.")
                warm = OUT / f"warmup_{time.strftime('%Y%m%dT%H%M%S')}"
                warm.mkdir()
                for r in RUNGS:
                    for pr in PRECISIONS:
                        one(warm, r, pr, SMOKE_COUNTS[0], "warmup", reference, gates)
                if a.phase == "smoke":
                    board.idle, board.tail = s1.SMOKE_IDLE
                    kit.attempt(OUT / "smoke", lambda f: block(board, f, 0, reference, gates, SMOKE_COUNTS))
                else:
                    folder = OUT / "session"
                    if folder.exists():   # a failed attempt from an earlier boot: kept, never resumed
                        shutil.move(str(folder), str(OUT / f"session_failed_{time.strftime('%Y%m%dT%H%M%S')}"))
                    records = []
                    for b in range(1, BLOCKS + 1):
                        print(f"Block {b} of {BLOCKS}", flush=True)
                        records.extend(kit.attempt(folder / f"block_{b:02d}",
                                                   lambda f: block(board, f, b, reference, gates, COUNTS)))
                    csv_write(OUT / "trials.csv", records)
            (OUT / "error.txt").unlink(missing_ok=True)
            status["complete"] = True
        except (Exception, KeyboardInterrupt) as error:
            (OUT / "error.txt").write_text(traceback.format_exc())
            status["error"] = str(error)
            print(f"{error}\nDetails: {OUT / 'error.txt'}", file=sys.stderr, flush=True)
        finally:
            if a.phase == "session":
                record_attempt(dict(boot_id=boot, status="complete" if status["complete"] else "incomplete",
                                    finished_utc=datetime.now(timezone.utc).isoformat()))
            archive_results(OUT, target, status)
    return 0 if status["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
