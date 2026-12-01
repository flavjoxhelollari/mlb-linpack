#!/usr/bin/env python3
"""Collect one paired CPU/GPU EXP006 training pilot on Jetson at 10 W."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
from statistics import mean
import tarfile
import time

import exp006_paired_training as bench

BASE_SHA = "b81013936d1d67ccdb0d28043c38d955d18711140447b42dfd207192b2344cec"
GPU_SHA = "30f1d2eb135c9171ce83bc7674e8e44a1234c4b38b7e11663a06bddf3960a1b1"
SEED = 260113
WARMUP = 200000
STEP_W = 0.155
EDGE_FRACTION = 0.25


def schedule():
    rng = random.Random(SEED)
    counts = list(bench.COUNTS)
    rng.shuffle(counts)
    orders = [("cpu_1t", "gpu")] * 2 + [("gpu", "cpu_1t")] * 2
    rng.shuffle(orders)
    return [(config, count) for count, order in zip(counts, orders) for config in order]


def put_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def collect(out, cpu, refs):
    planned = schedule()
    bench.write_csv(out / "schedule.csv", [{"config": config, "N": count} for config, count in planned])
    bench.state(out / "state_before.txt")
    trace_path = out / "telemetry.csv"
    trial_path = out / "completed_trial_markers.csv"
    trials = []
    with bench.collect(trace_path):
        time.sleep(bench.IDLE_SECONDS)
        pre_end = time.monotonic_ns()
        put_json(out / "idle_windows.json", {
            "pre_start_ns": pre_end - bench.IDLE_TAIL_S * bench.NS, "pre_end_ns": pre_end
        })
        for config, count in planned:
            time.sleep(bench.RUN_RECOVERY_S)
            trial = bench.run_trial(out, cpu, config, 1, count, WARMUP, refs)
            with trial_path.open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(trial))
                if not trials:
                    writer.writeheader()
                writer.writerow(trial)
            trials.append(trial)
        time.sleep(bench.RUN_RECOVERY_S + bench.IDLE_SECONDS)
        post_end = time.monotonic_ns()
        put_json(out / "idle_windows.json", {
            "pre_start_ns": pre_end - bench.IDLE_TAIL_S * bench.NS, "pre_end_ns": pre_end,
            "post_start_ns": post_end - bench.IDLE_TAIL_S * bench.NS, "post_end_ns": post_end,
        })
        time.sleep(0.5)
    bench.state(out / "state_after.txt")
    return trials, bench.trace(trace_path), pre_end, post_end


def analyze(trials, samples, pre_end, post_end):
    before, after = (bench.idle(samples, end) for end in (pre_end, post_end))
    shared = mean((before[1], after[1]))
    drift = abs(after[1] - before[1])
    for trial in trials:
        start, end = trial["start_ns"], trial["end_ns"]
        active, gap = bench.window(samples, start, end)
        midpoint = (start + end) / 2
        fraction = (midpoint - before[0]) / (after[0] - before[0])
        ref = before[1] + (after[1] - before[1]) * fraction
        p = [power for _, power in active]
        quarter = (end - start) * EDGE_FRACTION
        early = mean(power for stamp, power in active if stamp - start <= quarter)
        late = mean(power for stamp, power in active if end - stamp <= quarter)
        halves = len(p) // 2
        half_shift = mean(p[halves:]) - mean(p[:halves])
        active_w = mean(p)
        net_w = active_w - ref
        duration = trial["duration_s"]
        trial.update(active_W=active_w, idle_W=ref, net_W=net_w,
                     gross_J=active_w * duration, net_J=net_w * duration,
                     fixed_idle_net_J=(active_w - shared) * duration,
                     active_samples=len(active), max_gap_s=gap,
                     late_minus_early_quarter_W=late - early,
                     second_minus_first_half_W=half_shift,
                     reporting_level_switches=sum(abs(a-b) >= STEP_W / 2 for a, b in zip(p, p[1:])),
                     passes_historical_half_rule=net_w > 0 and abs(half_shift) <= bench.MAX_HALVES_NET_FRACTION * net_w)
    return {"pre_anchor_ns": before[0], "pre_idle_W": before[1],
            "post_anchor_ns": after[0], "post_idle_W": after[1], "absolute_drift_W": drift,
            "fixed_shared_idle_W": shared, "within_historical_idle_drift_limit": drift <= bench.MAX_REF_DRIFT_W}


def summarize(trials, anchors):
    fields = {"net_uJ_per_update": "net_J", "gross_uJ_per_update": "gross_J",
              "time_us_per_update": "duration_s", "fixed_idle_net_uJ_per_update": "fixed_idle_net_J"}
    by_config = {}
    for config in ("cpu_1t", "gpu"):
        runs = [row for row in trials if row["config"] == config]
        estimates = {label: bench.fit(runs, key) for label, key in fields.items()}
        estimates["one_reporting_step_uJ_per_update"] = STEP_W * abs(estimates["time_us_per_update"])
        by_config[config] = estimates
    return {
        "status": "complete_pilot", "scope": "one exploratory block at native Jetson VDD_IN boundary",
        "trials": len(trials), "idle": anchors, "slopes": by_config,
        "cpu_minus_gpu": {key: by_config["cpu_1t"][key] - by_config["gpu"][key] for key in fields},
        "trials_failing_historical_half_rule": [r["run_id"] for r in trials if not r["passes_historical_half_rule"]],
    }


def package(out, status, output_root):
    (out / "status.txt").write_text(status + "\n")
    archive = output_root / (out.name + ".tar.gz")
    partial = archive.with_suffix(".tmp")
    with tarfile.open(partial, "w:gz") as stream:
        stream.add(out, arcname=out.name)
    partial.replace(archive)
    phase = out.name.split("_")[2]
    latest = output_root / f"EXP006_paired_{phase}_latest.tar.gz"
    latest_partial = output_root / (out.name + ".latest.tmp")
    shutil.copyfile(archive, latest_partial)
    latest_partial.replace(latest)
    print(f"Archive: {archive}\nLatest: {latest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "pilot"))
    parser.add_argument("--root", type=Path, default=Path.home() / "MLB/task13_jetson_v1_final",
                        help="installed Jetson MLB task directory")
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "EXP006_Paired_Pilot_results")
    args = parser.parse_args()
    bench.ROOT = args.root.expanduser().resolve()
    bench.CPU_SOURCE = bench.ROOT / "04_characterization/E4_cpu/src/e4_cpu_bench.cpp"
    bench.GPU = bench.ROOT / "04_characterization/E3_cublas/bin/e3_cublas_bench"
    bench.LOGGER = bench.ROOT / "02_training/E1_custom_gpu/src/telemetry_logger.py"
    bench.OPERANDS = bench.ROOT / "01_qualification/Q0_operands/canonical"
    bench.HASHES = bench.ROOT / "05_confirmation/E9_internal_final_corrected/hashes"
    if not bench.ROOT.is_dir():
        parser.error(f"installed Jetson task directory missing: {bench.ROOT}")
    output_root = args.output_dir.expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = output_root / f"EXP006_paired_{args.phase}_{stamp}"
    out.mkdir(parents=True)
    print(f"Output: {out}", flush=True)
    status = "incomplete_" + args.phase
    try:
        # The historical frozen hash manifests and benchmark operands use task-relative paths.
        os.chdir(bench.ROOT)
        mode = bench.check_mode()
        if bench.sha(Path(bench.__file__)) != BASE_SHA:
            raise RuntimeError("The supplied historical benchmark driver differs from the audited version.")
        bench.check_frozen_files()
        if bench.sha(bench.GPU) != GPU_SHA:
            raise RuntimeError("The GPU executable differs from the original paired campaign binary.")
        if not bench.LOGGER.is_file():
            raise RuntimeError(f"Telemetry logger missing: {bench.LOGGER}")
        cpu = bench.build_cpu(out)
        refs = bench.expected_weights()
        put_json(out / "manifest.json", {
            "phase": args.phase, "mode": mode, "warmup": WARMUP, "counts": bench.COUNTS,
            "seed": SEED, "cpu": "OpenBLAS single thread on CPU 0", "gpu_steps_per_submission": 8,
            "driver_sha256": BASE_SHA, "gpu_sha256": GPU_SHA, "cpu_sha256": bench.sha(cpu),
            "pilot_sha256": bench.sha(Path(__file__).resolve()), "logger_sha256": bench.sha(bench.LOGGER),
            "source_manifest_sha256": bench.MANIFEST_SHA, "reporting_step_W": STEP_W,
            "sampling_ms": bench.INTERVAL_MS, "max_gap_s": bench.MAX_POWER_GAP_S,
            "idle_wait_s": bench.IDLE_SECONDS, "idle_tail_s": bench.IDLE_TAIL_S,
            "diagnostic_edge_fraction": EDGE_FRACTION,
            "warmup_smoke": 8000, "count_smoke": 32768,
            "run_recovery_s": bench.RUN_RECOVERY_S,
            "max_historical_idle_drift_W": bench.MAX_REF_DRIFT_W,
            "historical_half_fraction_of_net": bench.MAX_HALVES_NET_FRACTION,
            "W1_relative_tolerance": bench.W1_TOL, "final_relative_tolerance": bench.FINAL_TOL,
        })
        smoke = out / "smoke"
        smoke.mkdir()
        bench.write_csv(smoke / "trials.csv", [bench.run_trial(smoke, cpu, config, 1, 32768, 8000, refs)
                                              for config in ("cpu_1t", "gpu")])
        print("SMOKE PASS: fixed counts, GPU launch count, and numerical outputs verified", flush=True)
        if args.phase == "pilot":
            trials, samples, pre_end, post_end = collect(out, cpu, refs)
            anchors = analyze(trials, samples, pre_end, post_end)
            bench.write_csv(out / "trials.csv", trials)
            summary = summarize(trials, anchors)
            put_json(out / "summary.json", summary)
            print(json.dumps(summary, indent=2), flush=True)
        status = "complete_" + args.phase
    except Exception as error:
        (out / "error.txt").write_text(f"{type(error).__name__}: {error}\n")
        raise
    finally:
        package(out, status, output_root)


if __name__ == "__main__":
    main()
