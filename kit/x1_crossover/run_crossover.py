#!/usr/bin/env python3
"""X1: SQ192 process energy near the CPU/GPU crossover (PROTOCOL_X1.md).

One session per boot. Each session runs one discarded GPU and one discarded CPU warm up process,
then six blocks. A block launches every count in the grid once on each processor, as a new process,
in a seeded random order. Acquisition, telemetry and energy integration are those of the archived
SQ192 forecast (run_finite_forecast.py): the same binaries, logger, power mode, workload and window
definitions, checked by hash.

Usage (on the Jetson, in the 15 W mode, right after a reboot):
  python3 -u run_crossover.py --session 1      # then reboot, --session 2, ... up to 4
"""
import argparse
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
import hashlib
import json
from math import isclose
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp006_paired_training as telemetry  # noqa: E402  (archived copy, hash checked below)
from campaign_io import archive_results, csv_write, json_read, json_write, run_checkpoint, run_lock  # noqa: E402

PROCESSORS = ("cpu", "gpu")
COUNTS = (32_000, 40_000, 48_000, 56_000, 64_000, 80_000, 96_000)
WARMUP_COUNT = 96_000
SESSIONS = 4
BLOCKS_PER_SESSION = 6
SEED = 261_117_000
RECOVERY_S = 8
MIN_UPTIME_S = 180
MIN_SAMPLES = 3
MAX_GAP_NS = 250_000_000
MODE = "NV Power Mode: 15W\n2"
NUMERICAL_SEED = 42
ROOT_NAME = "MLB_X1_SQ192_Crossover"
# Archived inputs of the SQ192 forecast and the X1 freeze. Any difference stops the session.
BINARY_HASH = {"cpu": "0b97c0d32ed6c31a118741a2ea557155a1f145e0f6f2b3c94fa432575a7e2450",
               "gpu": "ef45d9c564d99a01e284484a0c4785ab7b58d070036be39add01cfce63b26f0a"}
LOGGER_HASH = "fc5192312a0ee7f57a8a89ad5e22a53af2d578dc2d2af2b9b73e7715b3aefcbc"
SOURCE_HASH = {"exp006_paired_training.py": "b81013936d1d67ccdb0d28043c38d955d18711140447b42dfd207192b2344cec",
               "campaign_io.py": "0fde895b620e30c19dfcae078c3d4bb1b362bd15a854c4b46186114f2a32363f",
               "reference_slopes.csv": "ca91bb3135dbc5a1b2d9d0e4073c15253d67ed8bca9a6d82a54c2454a6c990e4",
               "x1_frozen_predictions.json": "242aacd13d1096275bdc9b3599543da54d48a256f7afda0b29bd3794ac007b0b"}
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mode():
    command = shutil.which("nvpmodel") or "/usr/sbin/nvpmodel"
    actual = subprocess.check_output([command, "-q"], text=True, timeout=10).strip()
    if actual != MODE:
        raise RuntimeError(f"Expected Jetson 15 W mode 2; observed {actual!r}. Run: sudo nvpmodel -m 2, then reboot.")
    return actual


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def uptime_s():
    return float(Path("/proc/uptime").read_text().split()[0])


def plan(session, block):
    rng = random.Random(SEED + 100 * session + block)
    counts = list(COUNTS)
    rng.shuffle(counts)
    first = [rng.choice(PROCESSORS) for _ in counts]
    return [(n, p) for n, f in zip(counts, first) for p in ((f, "gpu" if f == "cpu" else "cpu"))]


def acquire_binary(out, binary, label, count, processor):
    # Identical to the archived acquire_binary: same arguments, environment and marker checks.
    prefix = out / f"{label}_{processor}_{count}"
    grouping = 8 if processor == "gpu" else 1
    argv = [str(binary), "--B", "256", "--D", "192", "--H", "192", "--M", "1",
            "--op", "infer", "--ops", str(count), "--q", str(grouping), "--warmup", "0",
            "--idle-seconds", "0", "--seed", str(NUMERICAL_SEED),
            "--train-repeat-mode", "independent", "--settle-seconds", "0"]
    env = dict(os.environ, NVIDIA_TF32_OVERRIDE="0", OMP_DYNAMIC="FALSE", **{key: "1" for key in THREADS})
    with prefix.with_suffix(".stdout").open("w") as stdout, prefix.with_suffix(".stderr").open("w") as stderr:
        launch = time.monotonic_ns()
        completed = subprocess.run(argv, env=env, stdout=stdout, stderr=stderr, timeout=120)
        exit_ns = time.monotonic_ns()
    json_write(prefix.with_suffix(".json"), dict(command=argv, launch_ns=launch, exit_ns=exit_ns,
                                                 returncode=completed.returncode))
    completed.check_returncode()
    output = json_read(prefix.with_suffix(".stdout"))
    start, end = output["start_ns"], output["end_ns"]
    expected = (processor, "infer", count, 256, 192, 192, 1, count // 8 if processor == "gpu" else 0)
    fields = ("processor", "operation", "ops", "B", "D", "H", "M", "launches")
    if (tuple(output[key] for key in fields) != expected or output["numerical_valid"] is not True
            or not launch <= start < end <= exit_ns):
        raise ValueError(f"Invalid numerical or timing marker in {prefix}.stdout")
    return dict(count=count, processor=processor, launch_ns=launch, loop_start_ns=start, loop_end_ns=end,
                exit_ns=exit_ns, checksum=float(output["checksum"]))


def energy(stamps, powers, start, end):
    # Identical to the archived energy(): trapezoids with interpolated window edges.
    if not stamps[0] <= start < end <= stamps[-1]:
        raise ValueError("Telemetry does not cover the complete window.")
    lo = bisect_right(stamps, start)
    hi = bisect_left(stamps, end)
    if hi - lo < MIN_SAMPLES:
        raise ValueError(f"Fewer than {MIN_SAMPLES} samples inside the window.")
    bracket = stamps[lo - 1:hi + 1]
    gap = max(b - a for a, b in zip(bracket, bracket[1:]))
    if gap > MAX_GAP_NS:
        raise ValueError("Telemetry gap exceeds 250 ms.")

    def interpolate(when, right):
        if when == stamps[right]:
            return powers[right]
        left = right - 1
        frac = (when - stamps[left]) / (stamps[right] - stamps[left])
        return powers[left] + frac * (powers[right] - powers[left])

    times = [start, *stamps[lo:hi], end]
    readings = [interpolate(start, lo), *powers[lo:hi], interpolate(end, hi)]
    joules = sum((b - a) * (p + q) / 2e9 for a, b, p, q in zip(times, times[1:], readings, readings[1:]))
    return joules, hi - lo, gap / 1e6


def run_block(out, binaries, session, label, design):
    boot = boot_id()
    json_write(out / "state_before.json", dict(mode=mode(), boot_id=boot, uptime_s=uptime_s()))
    csv_write(out / "schedule.csv", [dict(count=n, processor=p) for n, p in design])
    raw = []
    trace = out / "telemetry.csv"
    with telemetry.collect(trace):
        for count, processor in design:
            time.sleep(RECOVERY_S)
            raw.append(acquire_binary(out, binaries[processor], label, count, processor))
            csv_write(out / "windows.csv", raw)
        time.sleep(.5)
    json_write(out / "state_after.json", dict(mode=mode(), boot_id=boot, uptime_s=uptime_s()))
    for count in sorted({n for n, _ in design}):
        pair = [r["checksum"] for r in raw if r["count"] == count]
        if len(pair) == 2 and not isclose(*pair, rel_tol=1e-5, abs_tol=1e-4):
            raise ValueError(f"CPU and GPU checksums diverge for {count} operations.")
    stamps, powers = map(list, zip(*telemetry.trace(trace)))
    records = []
    for order, row in enumerate(raw, 1):
        task, n, gap = energy(stamps, powers, row["launch_ns"], row["exit_ns"])
        loop, n_loop, gap_loop = energy(stamps, powers, row["loop_start_ns"], row["loop_end_ns"])
        records.append({**row, "session": session, "block": label, "order": order, "boot_id": boot,
                        "task_J": task, "loop_J": loop, "boundary_J": task - loop,
                        "task_s": (row["exit_ns"] - row["launch_ns"]) / 1e9,
                        "loop_s": (row["loop_end_ns"] - row["loop_start_ns"]) / 1e9,
                        "startup_s": (row["loop_start_ns"] - row["launch_ns"]) / 1e9,
                        "task_samples": n, "loop_samples": n_loop, "max_gap_ms": max(gap, gap_loop)})
    csv_write(out / "trials.csv", records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", type=int, required=True, choices=range(1, SESSIONS + 1))
    parser.add_argument("--suite", type=Path, default=Path.home() / "MLB/MLB_Edge_Experiment_Suite_v1_2")
    parser.add_argument("--logger", type=Path, default=Path.home() / "MLB/task13_jetson_v1_final" /
                        "02_training/E1_custom_gpu/src/telemetry_logger.py")
    args = parser.parse_args()
    root = Path.home() / ROOT_NAME
    out = root / f"session_{args.session}"
    archive = Path.home() / f"{ROOT_NAME}_session_{args.session}.tar.gz"
    root.mkdir(exist_ok=True)
    if (out / "session.json").exists() and json_read(out / "session.json").get("complete"):
        print(f"Session {args.session} is already complete. Archive: {archive}")
        return 0
    with run_lock(Path.home() / ".mlb_linpack_device"), run_lock(out):
        complete = False
        try:
            actual_mode = mode()
            boot = boot_id()
            for k in range(1, SESSIONS + 1):
                prior = root / f"session_{k}" / "session.json"
                if k < args.session and (not prior.exists() or not json_read(prior).get("complete")):
                    raise RuntimeError(f"Session {k} has not completed. Sessions run in order, one per boot.")
                if k != args.session and prior.exists() and boot in json_read(prior)["boot_ids"]:
                    raise RuntimeError(f"This boot already ran session {k}. Reboot the Jetson before session {args.session}.")
            if uptime_s() < MIN_UPTIME_S:
                wait = MIN_UPTIME_S - uptime_s()
                print(f"Waiting {wait:.0f} s for the boot to settle.", flush=True)
                time.sleep(wait)
            binaries = {p: args.suite.resolve() / "bin" / f"mlb_{p}" for p in PROCESSORS}
            telemetry.LOGGER = args.logger.resolve()
            if {p: sha(b) for p, b in binaries.items()} != BINARY_HASH or sha(telemetry.LOGGER) != LOGGER_HASH:
                raise RuntimeError("Benchmark binaries or telemetry logger differ from the archived SQ192 inputs.")
            if {name: sha(HERE / name) for name in SOURCE_HASH} != SOURCE_HASH:
                raise RuntimeError("X1 sources or frozen predictions differ from the declared protocol.")
            manifest = dict(mode=actual_mode, counts=COUNTS, warmup_count=WARMUP_COUNT, sessions=SESSIONS,
                            blocks_per_session=BLOCKS_PER_SESSION, seed=SEED, recovery_s=RECOVERY_S, min_uptime_s=MIN_UPTIME_S,
                            workload="SQ192 FP32 sequential inference", boundary="Jetson VDD_IN",
                            task_window="Before process launch through process return",
                            primary_state="warm driver, fresh process", numerical_seed=NUMERICAL_SEED,
                            max_gap_ns=MAX_GAP_NS, min_window_samples=MIN_SAMPLES, binary_hashes=BINARY_HASH,
                            logger_sha256=LOGGER_HASH, source_sha256=SOURCE_HASH | {"run_crossover.py": sha(__file__)})
            manifest_path = root / "manifest.json"
            if manifest_path.exists() and json_read(manifest_path) != json.loads(json.dumps(manifest)):
                raise RuntimeError("Existing sessions were acquired under a different protocol.")
            json_write(manifest_path, manifest)
            out.mkdir(exist_ok=True)
            source = out / "source"
            source.mkdir(exist_ok=True)
            for name in (*SOURCE_HASH, "run_crossover.py", "archived_calibration.csv", "analyze_x1.py", "PROTOCOL_X1.md"):
                if (HERE / name).exists():
                    shutil.copy2(HERE / name, source / name)
            path = out / "session.json"
            session = json_read(path) if path.exists() else dict(
                session=args.session, boot_ids=[], uptime_at_start_s=[], started_utc=[], complete=False)
            if boot not in session["boot_ids"]:
                session["boot_ids"].append(boot)
                session["uptime_at_start_s"].append(uptime_s())
                session["started_utc"].append(datetime.now(timezone.utc).isoformat())
            json_write(path, session)
            # Discarded warm up, once per boot: the first GPU process of a boot pays a cold initialization
            # (0.80 s startup against 0.19 s, 5.95 J outside the loop in the archived calibration).
            # A session resumed after a reboot repeats it, so no scored process is the first of its boot.
            warm = run_checkpoint(out / f"warmup_{session['boot_ids'].index(boot) + 1}", lambda attempt: run_block(
                attempt, binaries, args.session, "warmup", [(WARMUP_COUNT, "gpu"), (WARMUP_COUNT, "cpu")]),
                (RuntimeError, ValueError, subprocess.SubprocessError))
            if warm["result"][0]["boot_id"] != boot:
                raise RuntimeError("Warm up checkpoint belongs to another boot.")
            records = []
            for b in range(1, BLOCKS_PER_SESSION + 1):
                print(f"Session {args.session}, block {b} of {BLOCKS_PER_SESSION}", flush=True)
                result = run_checkpoint(out / f"block_{b:02d}", lambda attempt: run_block(
                    attempt, binaries, args.session, b, plan(args.session, b)),
                    (RuntimeError, ValueError, subprocess.SubprocessError))
                records.extend(result["result"])
            csv_write(out / "warmup.csv", [r for w in sorted(out.glob("warmup_*/complete.json"))
                                           for r in json_read(w)["result"]])
            csv_write(out / "trials.csv", records)
            session.update(complete=True, finished_utc=datetime.now(timezone.utc).isoformat())
            json_write(path, session)
            (out / "error.txt").unlink(missing_ok=True)
            complete = True
            print(f"Session {args.session} complete: {len(records)} processes. "
                  + ("Reboot, then run the next session." if args.session < SESSIONS else "All sessions complete."), flush=True)
        except (Exception, KeyboardInterrupt):
            detail = traceback.format_exc()
            out.mkdir(parents=True, exist_ok=True)
            (out / "error.txt").write_text(detail)
            print(detail, file=sys.stderr)
        finally:
            archive_results(out, archive, dict(complete=complete, session=args.session))
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
