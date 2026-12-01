#!/usr/bin/env python3
"""G2: replicate the q=2 against q=64 grouping contrast across fresh Jetson boots (10 W, VDD_IN).

One session runs in one boot: a smoke check that the first and final weights match byte for byte
across q, then BLOCKS randomized blocks, each holding both q at the four counts. Every session must
start in a boot that no earlier attempt used. Protocol: PROTOCOL_G2.md. Usage on the Jetson:
  python3 run_g2.py --phase smoke
  python3 run_g2.py --phase session --session K      (K = 1..4, one fresh boot each)
"""
import argparse
import csv
import fcntl
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tarfile
import time
import traceback
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jetson"))
import exp006_paired_training as base  # noqa: E402
import exp006_grouping_pilot as pilot  # noqa: E402

GROUPS = (2, 64)
SESSIONS = 4
BLOCKS = 3
COUNTS = base.COUNTS            # 524288, 1048576, 1572864, 2097152 updates
WARMUP = 200_000
SEED_BASE = 20261123
SETTLE_UPTIME_S = 300
OUT_ROOT = Path.home() / "MLB_G2"
FROZEN_FILES = ("run_g2.py", "analyze_g2.py", "PROTOCOL_G2.md")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def uptime_s():
    return float(Path("/proc/uptime").read_text().split()[0])


def attempts():
    path = OUT_ROOT / "attempts.csv"
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def record_attempt(row):
    path = OUT_ROOT / "attempts.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def smoke(out, refs):
    out.mkdir()
    rows = [pilot.run(out, 0, q, 32_768, 8_000, refs) for q in GROUPS]
    for kind in ("w1", "final"):
        files = [out / f'{row["run_id"]}_{kind}.bin' for row in rows]
        if files[0].read_bytes() != files[1].read_bytes():
            raise RuntimeError(f"Smoke outputs differ by grouping at {kind}")
    base.write_csv(out / "trials.csv", rows)
    print("SMOKE PASS: counts, graph launches and weights match across q=2 and q=64", flush=True)


def collect_block(out, session, block, refs):
    out.mkdir()
    base.state(out / "state_before.txt")
    schedule = [(q, n) for q in GROUPS for n in COUNTS]
    random.Random(SEED_BASE + 10 * session + block).shuffle(schedule)
    base.write_csv(out / "schedule.csv", [dict(q=q, N=n) for q, n in schedule])
    rows = []
    trace_path = out / "telemetry.csv"
    with base.collect(trace_path):
        time.sleep(base.IDLE_SECONDS)
        pre_end = time.monotonic_ns()
        for q, n in schedule:
            time.sleep(base.RUN_RECOVERY_S)
            rows.append(pilot.run(out, block, q, n, WARMUP, refs))
            base.write_csv(out / "raw_trials.csv", rows)
        time.sleep(base.RUN_RECOVERY_S + base.IDLE_SECONDS)
        post_end = time.monotonic_ns()
        time.sleep(0.5)
    base.state(out / "state_after.txt")
    samples = base.trace(trace_path)
    before, after = base.idle(samples, pre_end), base.idle(samples, post_end)
    pilot.save(out / "reference_windows.json", dict(
        pre_end_ns=pre_end, post_end_ns=post_end, idle_tail_s=base.IDLE_TAIL_S,
        before={"median_ns": before[0], "mean_W": before[1]},
        after={"median_ns": after[0], "mean_W": after[1]}))
    drift = after[1] - before[1]
    for row in rows:
        start, end = row["start_ns"], row["end_ns"]
        active, gap = base.window(samples, start, end)
        ref = before[1] + drift * ((start + end) / 2 - before[0]) / (after[0] - before[0])
        power = mean(p for _, p in active)
        row.update(session=session, active_W=power, reference_W=ref, net_W=power - ref,
                   gross_J=power * row["duration_s"], net_J=(power - ref) * row["duration_s"],
                   active_samples=len(active), max_gap_s=gap)
    base.write_csv(out / "trials.csv", rows)
    slopes = []
    for q in GROUPS:
        group = [row for row in rows if row["q"] == q]
        slopes.append(dict(session=session, block=block, q=q, net_uJ=base.fit(group, "net_J"),
                           gross_uJ=base.fit(group, "gross_J"), time_us=base.fit(group, "duration_s"),
                           mean_net_W=mean(row["net_W"] for row in group), idle_drift_W=drift,
                           max_gap_s=max(row["max_gap_s"] for row in group)))
    base.write_csv(out / "slopes.csv", slopes)
    print(f"block {block}: gross saving {slopes[0]['gross_uJ'] - slopes[1]['gross_uJ']:.2f} uJ, "
          f"time saving {slopes[0]['time_us'] - slopes[1]['time_us']:.3f} us, drift {drift:+.3f} W", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "session"), required=True)
    parser.add_argument("--session", type=int, choices=range(1, SESSIONS + 1))
    args = parser.parse_args()
    if (args.phase == "session") != (args.session is not None):
        parser.error("--session K is required with --phase session and only then")
    if any(n % q for n in (*COUNTS, WARMUP, 32_768, 8_000) for q in GROUPS):
        raise RuntimeError("All counts must be divisible by each grouping value")
    OUT_ROOT.mkdir(exist_ok=True)
    (Path.home() / ".mlb_linpack_device").mkdir(exist_ok=True)
    lock = (Path.home() / ".mlb_linpack_device" / ".lock").open("a")   # campaign_io.run_lock convention
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)   # the same device lock as the other runners
    except BlockingIOError:
        raise SystemExit("Another experiment holds the device lock. Wait for it to finish.")
    mode = base.check_mode()
    boot = boot_id()
    if args.phase == "session":
        done = [a for a in attempts() if a["status"] == "complete_session"]
        if any(int(a["session"]) == args.session for a in done):
            raise SystemExit(f"Session {args.session} is already complete. Run the next session.")
        if args.session > 1 and not any(int(a["session"]) == args.session - 1 for a in done):
            raise SystemExit(f"Session {args.session - 1} is not complete yet.")
        if any(a["boot_id"] == boot for a in attempts()):
            raise SystemExit("This boot already ran a session attempt. Reboot the Jetson first.")
        wait = SETTLE_UPTIME_S - uptime_s()
        if wait > 0:
            print(f"Uptime below {SETTLE_UPTIME_S} s. Waiting {wait:.0f} s before starting.", flush=True)
            time.sleep(wait)
    verified = pilot.set_project(Path.home() / "MLB/task13_jetson_v1_final")
    refs = base.expected_weights()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = "smoke" if args.phase == "smoke" else f"session_{args.session}"
    out = OUT_ROOT / f"G2_{name}_{stamp}"
    out.mkdir()
    print(f"Output: {out}", flush=True)
    status = "incomplete"
    try:
        for f in FROZEN_FILES:
            shutil.copy2(HERE / f, out)
        for source in (pilot.__file__, base.__file__):
            shutil.copy2(source, out)
        pilot.save(out / "manifest.json", dict(
            experiment="G2", phase=args.phase, session=args.session, boot_id=boot,
            uptime_at_start_s=uptime_s(), mode=mode, boundary="Jetson native VDD_IN",
            checked_sha256=verified, frozen_sha256={f: sha(HERE / f) for f in FROZEN_FILES},
            q=GROUPS, counts=COUNTS, warmup_steps=WARMUP, blocks=BLOCKS, seed_base=SEED_BASE,
            cpu_affinity=sorted(os.sched_getaffinity(0)), TF32_override=0,
            idle_seconds=base.IDLE_SECONDS, idle_tail_s=base.IDLE_TAIL_S, recovery_s=base.RUN_RECOVERY_S,
            sampling_ms=base.INTERVAL_MS, max_gap_s=base.MAX_POWER_GAP_S,
            W1_relative_tolerance=base.W1_TOL, final_relative_tolerance=base.FINAL_TOL))
        smoke(out / "smoke", refs)
        if args.phase == "session":
            for b in range(1, BLOCKS + 1):
                collect_block(out / f"block_{b}", args.session, b, refs)
        status = f"complete_{args.phase}"
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        (out / "status.txt").write_text(status + "\n")
        if args.phase == "session":
            record_attempt(dict(session=args.session, folder=out.name, boot_id=boot, status=status,
                                finished_utc=datetime.now(timezone.utc).isoformat()))
            shutil.copy2(OUT_ROOT / "attempts.csv", out / "attempts.csv")
        archive = Path.home() / f"MLB_G2_{name}.tar.gz"
        tmp = archive.with_suffix(".tmp")
        with tarfile.open(tmp, "w:gz") as tar:
            tar.add(out, arcname=out.name)
        tmp.replace(archive)
        print(f"Archive: {archive}  status: {status}", flush=True)


if __name__ == "__main__":
    main()
