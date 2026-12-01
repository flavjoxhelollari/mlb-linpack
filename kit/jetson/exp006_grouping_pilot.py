#!/usr/bin/env python3
"""Run the EXP006 grouping feasibility pilot at 10 W on Jetson."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shlex
import shutil
from statistics import mean, stdev
import subprocess
import tarfile
import time
import traceback

import exp006_paired_training as base

GROUPS = (2, 8)
BLOCKS = 3
COUNTS = base.COUNTS
WARMUP = 200_000
SEED = 13062
REPORTING_STEP_W = 0.155
HISTORICAL_GAMMA_UJ = 11.93
MARGIN_UJ = 1.5
VALIDATION_BLOCKS = 5
VALIDATION_T95 = 2.7764451051977987


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def set_project(root):
    base.ROOT = root.resolve()
    base.GPU = base.ROOT / "04_characterization/E3_cublas/bin/e3_cublas_bench"
    base.LOGGER = base.ROOT / "02_training/E1_custom_gpu/src/telemetry_logger.py"
    base.OPERANDS = base.ROOT / "01_qualification/Q0_operands/canonical"
    base.HASHES = base.ROOT / "05_confirmation/E9_internal_final_corrected/hashes"
    recorded_root = Path("/home/macc/MLB/task13_jetson_v1_final")
    relevant = {base.GPU, base.LOGGER}
    checked = {}
    for name, digest in base.MANIFEST_SHA.items():
        path = base.HASHES / name
        if base.sha(path) != digest:
            raise RuntimeError(f"Historical manifest has changed: {path}")
        for line in path.read_text().splitlines():
            expected, filename = line.split(maxsplit=1)
            current = base.ROOT / Path(filename).relative_to(recorded_root)
            if current in relevant or current.parent == base.OPERANDS:
                if base.sha(current) != expected:
                    raise RuntimeError(f"Historical file hash mismatch: {current}")
                checked[current] = expected
    if not relevant.issubset(checked):
        raise RuntimeError("Frozen GPU binary or logger is missing from the manifest")
    return {str(path.relative_to(base.ROOT)): digest for path, digest in checked.items()}


def run(out, block, q, n, warmup, refs):
    base.check_mode()
    run_id = f"b{block}_q{q}_N{n}"
    marker = out / f"{run_id}_marker.csv"
    first = out / f"{run_id}_w1.bin"
    final = out / f"{run_id}_final.bin"
    cmd = [str(base.GPU), "--mode", "train", "--train-chunk", str(q),
           "--steps", str(n), "--warmup-steps", str(warmup), "--run-id", run_id,
           "--marker-out", str(marker), "--output-out", str(final), "--w1-out", str(first)]
    print(f"{out.name}: {run_id}", flush=True)
    with (out / f"{run_id}.log").open("w") as log:
        log.write(shlex.join(cmd) + "\n")
        log.flush()
        subprocess.run(cmd, cwd=base.ROOT, env=dict(os.environ, NVIDIA_TF32_OVERRIDE="0"),
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
    with marker.open(newline="") as f:
        row, = csv.DictReader(f)
    start, end = int(row["start_mono_ns"]), int(row["end_mono_ns"])
    launches = int(row["graph_launches"])
    if (row["run_id"], row["mode"], int(row["logical_ops"]), launches) != (
            run_id, "train", n, n//q) or end <= start:
        raise RuntimeError(f"Incorrect benchmark markers in {marker}")
    w1_error = base.rel_error(base.floats(first, "f", 576), refs[0])
    final_error = base.rel_error(base.floats(final, "f", 576), refs[1])
    if w1_error > base.W1_TOL or final_error > base.FINAL_TOL:
        raise RuntimeError(f"Numerical check failed for {run_id}: {w1_error}, {final_error}")
    return dict(run_id=run_id, block=block, q=q, N=n, graph_launches=launches,
                warmup_steps=warmup, start_ns=start, end_ns=end,
                duration_s=(end-start)/base.NS, W1_relative_error=w1_error,
                final_relative_error=final_error)


def collect_block(out, block, refs):
    out.mkdir()
    base.state(out / "state_before.txt")
    schedule = [(q, n) for q in GROUPS for n in COUNTS]
    random.Random(SEED + block).shuffle(schedule)
    base.write_csv(out / "schedule.csv", [dict(q=q, N=n) for q, n in schedule])
    rows = []
    trace_path = out / "telemetry.csv"
    with base.collect(trace_path):
        time.sleep(base.IDLE_SECONDS)
        pre_end = time.monotonic_ns()
        for q, n in schedule:
            time.sleep(base.RUN_RECOVERY_S)
            rows.append(run(out, block, q, n, WARMUP, refs))
            base.write_csv(out / "raw_trials.csv", rows)
        time.sleep(base.RUN_RECOVERY_S + base.IDLE_SECONDS)
        post_end = time.monotonic_ns()
        time.sleep(0.5)
    base.state(out / "state_after.txt")
    samples = base.trace(trace_path)
    before, after = base.idle(samples, pre_end), base.idle(samples, post_end)
    save(out / "reference_windows.json", dict(
        pre_end_ns=pre_end, post_end_ns=post_end, idle_tail_s=base.IDLE_TAIL_S,
        before={"median_ns": before[0], "mean_W": before[1]},
        after={"median_ns": after[0], "mean_W": after[1]}))
    drift = after[1]-before[1]
    for row in rows:
        start, end = row["start_ns"], row["end_ns"]
        active, gap = base.window(samples, start, end)
        midpoint = (start+end)/2
        ref = before[1]+drift*(midpoint-before[0])/(after[0]-before[0])
        powers = [p for _, p in active]
        half = len(powers)//2
        power = mean(powers)
        row.update(active_W=power, reference_W=ref, net_W=power-ref,
                   gross_J=power*row["duration_s"], net_J=(power-ref)*row["duration_s"],
                   active_samples=len(active), max_gap_s=gap,
                   half_difference_W=abs(mean(powers[:half])-mean(powers[half:])))
    base.write_csv(out / "trials.csv", rows)
    slopes = []
    for q in GROUPS:
        group = [row for row in rows if row["q"] == q]
        slopes.append(dict(block=block, q=q, net_uJ=base.fit(group, "net_J"),
                           gross_uJ=base.fit(group, "gross_J"), time_us=base.fit(group, "duration_s"),
                           mean_net_W=mean(row["net_W"] for row in group), idle_drift_W=drift))
    base.write_csv(out / "slopes.csv", slopes)
    return slopes


def summarize(out, blocks):
    pairs = []
    for a, b in blocks:
        pairs.append(dict(
            block=a["block"], delta_net_uJ=a["net_uJ"]-b["net_uJ"],
            delta_gross_uJ=a["gross_uJ"]-b["gross_uJ"], delta_time_us=a["time_us"]-b["time_us"],
            shared_idle_step_sensitivity_uJ=REPORTING_STEP_W*abs(a["time_us"]-b["time_us"]),
            q2_active_step_sensitivity_uJ=REPORTING_STEP_W*abs(a["time_us"]),
            q8_active_step_sensitivity_uJ=REPORTING_STEP_W*abs(b["time_us"])))
    base.write_csv(out / "paired_q2_minus_q8.csv", pairs)
    values = [pair["delta_net_uJ"] for pair in pairs]
    projected_se = stdev(values)/math.sqrt(VALIDATION_BLOCKS)
    half_width = VALIDATION_T95*projected_se
    expected = HISTORICAL_GAMMA_UJ*(1/2-1/8)
    signal_gate = expected >= 3*projected_se
    precision_gate = half_width <= MARGIN_UJ
    all_slopes = [slope for block in blocks for slope in block]
    summary = dict(
        status="complete_pilot", blocks=len(blocks), measured_trials=len(blocks)*len(GROUPS)*len(COUNTS),
        expected_contrast_from_historical_fit_uJ=expected, observed_mean_contrast_uJ=mean(values),
        observed_contrasts_uJ=values, paired_block_sd_uJ=stdev(values),
        projected_5_block_target_se_uJ=projected_se, projected_5_block_target_ci_half_width_uJ=half_width,
        proposed_margin_uJ=MARGIN_UJ, target_noise_signal_gate=signal_gate,
        target_noise_precision_gate=precision_gate,
        max_abs_idle_drift_W=max(abs(slope["idle_drift_W"]) for slope in all_slopes),
        all_mean_net_power_positive=all(slope["mean_net_W"]>0 for slope in all_slopes),
        reporting_step_to_mean_net_power_by_block=[
            {"block": slope["block"], "q": slope["q"],
             "ratio": REPORTING_STEP_W/slope["mean_net_W"] if slope["mean_net_W"]>0 else None}
            for slope in all_slopes],
        review_needed="Check source fit uncertainty and reporting-step sensitivity before validation. "
                      "Projection uses target repeatability only.")
    save(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "pilot"))
    args = parser.parse_args()
    if any(n % q for n in (*COUNTS, WARMUP, 32_768, 8_000) for q in GROUPS):
        raise RuntimeError("All counts must be divisible by each grouping value")
    mode = base.check_mode()
    verified = set_project(Path.home()/"MLB/task13_jetson_v1_final")
    refs = base.expected_weights()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = base.ROOT / "05_confirmation"
    out = root / f"EXP006_grouping_{args.phase}_{stamp}"
    out.mkdir()
    print(f"Output: {out}", flush=True)
    status = "incomplete"
    try:
        for source in (__file__, base.__file__):
            shutil.copy2(source, out)
        save(out / "manifest.json", dict(
            phase=args.phase, mode=mode, boundary="Jetson native VDD_IN",
            checked_sha256=verified, q=GROUPS, counts=COUNTS, warmup_steps=WARMUP,
            smoke_count=32_768, smoke_warmup_steps=8_000, pilot_blocks=BLOCKS, seed=SEED,
            cpu_affinity=sorted(os.sched_getaffinity(0)), TF32_override=0,
            energy_estimator="Active sample mean × duration minus interpolated block idle reference × duration",
            idle_seconds=base.IDLE_SECONDS, idle_tail_s=base.IDLE_TAIL_S,
            recovery_s=base.RUN_RECOVERY_S, sampling_ms=base.INTERVAL_MS,
            max_gap_s=base.MAX_POWER_GAP_S, W1_relative_tolerance=base.W1_TOL,
            final_relative_tolerance=base.FINAL_TOL, reporting_step_W=REPORTING_STEP_W))
        smoke = out / "smoke"
        smoke.mkdir()
        rows = [run(smoke, 0, q, 32_768, 8_000, refs) for q in GROUPS]
        for kind in ("w1", "final"):
            files = [smoke/f'{row["run_id"]}_{kind}.bin' for row in rows]
            if files[0].read_bytes() != files[1].read_bytes():
                raise RuntimeError(f"Smoke outputs differ by grouping at {kind}")
        base.write_csv(smoke / "trials.csv", rows)
        print("SMOKE PASS: counts, graph launches and weights match", flush=True)
        if args.phase == "pilot":
            summarize(out, [collect_block(out / f"pilot_{b}", b, refs)
                            for b in range(1, BLOCKS+1)])
        status = f"complete_{args.phase}"
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        (out / "status.txt").write_text(status + "\n")
        archive = out.with_suffix(".tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(out, arcname=out.name)
        latest = root / f"EXP006_grouping_{args.phase}_latest.tar.gz"
        temporary = out.with_suffix(".latest.tmp")
        shutil.copyfile(archive, temporary)
        temporary.replace(latest)
        print(f"Archive: {latest}", flush=True)


if __name__ == "__main__":
    main()
