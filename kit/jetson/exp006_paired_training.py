#!/usr/bin/env python3
"""EXP006 paired CPU/GPU training on Jetson at 10 W (native VDD_IN diagnostic).

Install in ~/MLB/task13_jetson_v1_final, then run:
  python3 exp006_paired_training.py smoke
  python3 exp006_paired_training.py campaign

The campaign repeats the smoke test, searches CPU OpenBLAS 1T vs 4T, and
confirms the same-campaign winner against the frozen GPU binary. It uses a
declared equal-count warmup for both processors, not an exact E9 replay.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
from statistics import mean, median, stdev
import struct
import subprocess
import tarfile
import time
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parent
CPU_SOURCE = ROOT / "04_characterization/E4_cpu/src/e4_cpu_bench.cpp"
GPU = ROOT / "04_characterization/E3_cublas/bin/e3_cublas_bench"
LOGGER = ROOT / "02_training/E1_custom_gpu/src/telemetry_logger.py"
OPERANDS = ROOT / "01_qualification/Q0_operands/canonical"
HASHES = ROOT / "05_confirmation/E9_internal_final_corrected/hashes"
CPU_SOURCE_SHA = "8ffc65b13647b8ad2e08ceafd66ceaf1dab286edadb1ae9f614a1295012d944c"
MANIFEST_SHA = {
    "binaries.sha256": "94cf80db0d51c46a153113a576d6e291f2c1aaa50579aa52989b3842f476f0bc",
    "canonical_operands.sha256": "264845492f9a2c24ac1c2ae48b7e672819d084f40a57a60e2c249de1309a5b63",
}
POWER = re.compile(r"\bVDD_IN\s+(\d+)mW")
CPU_CONFIGS = ("cpu_1t", "cpu_4t")
COUNTS = (524288, 1048576, 1572864, 2097152)
SEARCH_COUNTS = (131072, 262144)
NS = 10**9
INTERVAL_MS = 100
IDLE_SECONDS = 90
IDLE_TAIL_S = 60
RUN_RECOVERY_S = 8
MAX_REF_DRIFT_W = 0.10
MAX_POWER_GAP_S = 0.30
MAX_HALVES_NET_FRACTION = 0.05
W1_TOL = 1e-5
FINAL_TOL = 1e-4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_mode():
    command = shutil.which("nvpmodel") or "/usr/sbin/nvpmodel"
    lines = subprocess.check_output([command, "-q"], text=True, timeout=10).splitlines()
    if not any(line.strip() == "NV Power Mode: 10W" for line in lines) or lines[-1].strip() != "1":
        raise RuntimeError(f"Expected Jetson 10W, mode 1; observed {lines}")
    return lines


def check_frozen_files():
    for name, digest in MANIFEST_SHA.items():
        path = HASHES / name
        if sha(path) != digest:
            raise RuntimeError(f"E9 manifest differs from the uploaded copy: {path}")
        for line in path.read_text().splitlines():
            expected, filename = line.split(maxsplit=1)
            if sha(Path(filename)) != expected:
                raise RuntimeError(f"E9 file hash mismatch: {filename}")
    if sha(CPU_SOURCE) != CPU_SOURCE_SHA:
        raise RuntimeError("E4 source differs from the uploaded copy.")


def build_cpu(out):
    # Keep the historical source and binary intact; only the new executable uses fixed counts.
    source = CPU_SOURCE.read_text()
    edits = [
        ("        int threads = 1;",
         "        int threads = 1;\n        long long fixed_steps = 0;\n        long long fixed_warmup = -1;"),
        ('            else if (a == "--target-seconds")',
         '            else if (a == "--steps") {\n'
         '                fixed_steps = std::stoll(value());\n'
         '                if (fixed_steps <= 0) throw std::runtime_error("--steps must be positive");\n'
         '            } else if (a == "--warmup-steps") {\n'
         '                fixed_warmup = std::stoll(value());\n'
         '                if (fixed_warmup < 0) throw std::runtime_error("--warmup-steps must be nonnegative");\n'
         '            }\n\n            else if (a == "--target-seconds")'),
        ("            /*\n             * Warmup\n             */",
         "            if (fixed_steps > 0) logical_ops = fixed_steps;\n"
         "            if (fixed_warmup >= 0) warmup_steps = fixed_warmup;\n\n"
         "            /*\n             * Warmup\n             */"),
    ]
    for old, new in edits:
        if source.count(old) != 1:
            raise RuntimeError("Could not apply the fixed-count E4 changes unambiguously.")
        source = source.replace(old, new)
    patched = out / "e4_cpu_fixed.cpp"
    patched.write_text(source)
    binary = out / "e4_cpu_fixed"
    flags = []
    if shutil.which("pkg-config"):
        pkg = subprocess.run(["pkg-config", "--cflags", "--libs", "openblas"],
                             capture_output=True, text=True)
        if pkg.returncode == 0:
            flags = shlex.split(pkg.stdout)
    command = ["g++", "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off",
               str(patched), "-o", str(binary), *(flags or ["-lopenblas"])]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    (out / "cpu_build.log").write_text(shlex.join(command) + "\n" + result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"E4 build failed. Check g++ and OpenBLAS headers/libs. See {out / 'cpu_build.log'}")
    return binary


def floats(path, fmt, count):
    values = struct.unpack(f"<{count}{fmt}", path.read_bytes())
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError(f"Nonfinite operand or output: {path}")
    return values


def expected_weights():
    b, d, h = 256, 18, 32
    x = floats(OPERANDS / "X.f32le.bin", "f", b*d)
    y = floats(OPERANDS / "Y.f32le.bin", "f", b*h)
    w = floats(OPERANDS / "W0.f32le.bin", "f", d*h)
    eta, = floats(OPERANDS / "eta_eff.f32le.bin", "f", 1)
    residual = [
        math.fsum(x[i*d+k] * w[k*h+j] for k in range(d)) - y[i*h+j]
        for i in range(b) for j in range(h)
    ]
    w1 = [
        w[k*h+j] - eta * math.fsum(x[i*d+k] * residual[i*h+j] for i in range(b))
        for k in range(d) for j in range(h)
    ]
    return w1, floats(OPERANDS / "W_star_ref.f64le.bin", "d", d*h)


def rel_error(got, ref):
    return math.sqrt(math.fsum((a-b)**2 for a, b in zip(got, ref)) /
                     math.fsum(b*b for b in ref))


def run_trial(out, cpu, cfg, block, count, warmup, refs):
    check_mode()
    rid = f"b{block}_{cfg}_N{count}"
    marker = out / f"{rid}_marker.csv"
    final = out / f"{rid}_final.bin"
    w1 = out / f"{rid}_w1.bin"
    if cfg == "gpu":
        cmd = [str(GPU), "--train-chunk", "8"]
    else:
        threads = 1 if cfg == "cpu_1t" else 4
        cmd = ["taskset", "-c", "0" if threads == 1 else "0-3", str(cpu),
               "--impl", "openblas", "--threads", str(threads)]
    cmd += ["--mode", "train", "--steps", str(count), "--warmup-steps", str(warmup),
            "--run-id", rid, "--marker-out", str(marker), "--output-out", str(final), "--w1-out", str(w1)]
    env = dict(os.environ, NVIDIA_TF32_OVERRIDE="0", OMP_DYNAMIC="FALSE")
    print(f"{out.name}: {rid}", flush=True)
    with (out / f"{rid}.log").open("w") as log:
        log.write(shlex.join(cmd) + "\n")
        log.flush()
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
    with marker.open(newline="") as handle:
        row, = csv.DictReader(handle)
    start, end = (int(row[f"{edge}_mono_ns"]) for edge in ("start", "end"))
    if (row["run_id"], row["mode"], int(row["logical_ops"])) != (rid, "train", count) or end <= start:
        raise RuntimeError(f"Incorrect benchmark markers: {marker}")
    if cfg == "gpu" and int(row["graph_launches"]) * 8 != count:
        raise RuntimeError(f"GPU launch count does not match eight steps per graph: {marker}")
    if cfg != "gpu" and (row["impl"], int(row["threads"])) != ("openblas", threads):
        raise RuntimeError(f"CPU implementation or thread count differs from plan: {marker}")
    errors = {
        "W1_relative_error": rel_error(floats(w1, "f", 576), refs[0]),
        "final_relative_error": rel_error(floats(final, "f", 576), refs[1]),
    }
    if errors["W1_relative_error"] > W1_TOL or errors["final_relative_error"] > FINAL_TOL:
        raise RuntimeError(f"Numerical validation failed for {rid}: {errors}")
    return {"run_id": rid, "config": cfg, "block": block, "N": count,
            "start_ns": start, "end_ns": end, "duration_s": (end - start) / NS, **errors}


@contextmanager
def collect(path):
    with path.with_suffix(".stderr").open("w") as stderr:
        process = subprocess.Popen(["python3", str(LOGGER), "--interval-ms", str(INTERVAL_MS),
                                    "--out", str(path)], stderr=stderr)
        try:
            yield
            if process.poll() is not None:
                raise RuntimeError(f"Telemetry exited early. See {path.with_suffix('.stderr')}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def trace(path):
    samples = []
    with path.open() as handle:
        if handle.readline().strip() != "wall_ns,mono_ns,tegrastats":
            raise RuntimeError(f"Unexpected trace header: {path}")
        for line in handle:
            fields = line.split(",", 2)
            if len(fields) == 3 and (power := POWER.search(fields[2])):
                samples.append((int(fields[1]), int(power[1]) / 1000))
    if len(samples) < 2 or any(b[0] <= a[0] for a, b in zip(samples, samples[1:])):
        raise RuntimeError(f"Insufficient or nonmonotonic telemetry: {path}")
    return samples


def window(samples, start, end):
    selected = [(t, p) for t, p in samples if start <= t <= end]
    if len(selected) < 8 or samples[0][0] > start or samples[-1][0] < end:
        raise RuntimeError(f"Telemetry does not adequately bracket [{start}, {end}].")
    stamps = [start, *(t for t, _ in selected), end]
    gap = max((b-a) / NS for a, b in zip(stamps, stamps[1:]))
    if gap > MAX_POWER_GAP_S:
        raise RuntimeError(f"Power gap {gap:.3f} s exceeds {MAX_POWER_GAP_S} s.")
    return selected, gap


def idle(samples, end):
    selected, _ = window(samples, end - IDLE_TAIL_S*NS, end)
    return median(t for t, _ in selected), mean(p for _, p in selected)


def state(path):
    # Record clocks and fan without changing them or prompting for sudo.
    check_mode()
    lines = [f"boot_id={Path('/proc/sys/kernel/random/boot_id').read_text().strip()}"]
    paths = [
        *Path("/sys/class/hwmon").glob("hwmon*/pwm1"),
        *Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq"),
        *Path("/sys/class/thermal").glob("thermal_zone*/temp"),
    ]
    for item in paths:
        try:
            lines.append(f"{item}={item.read_text().strip()}")
        except OSError:
            continue
    command = shutil.which("jetson_clocks") or "/usr/bin/jetson_clocks"
    try:
        show = subprocess.run(["sudo", "-n", command, "--show"], capture_output=True, text=True, timeout=10)
        lines.extend((show.stdout, show.stderr))
    except (OSError, subprocess.TimeoutExpired) as error:
        lines.append(str(error))
    path.write_text("\n".join(lines) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(rows, value):
    n_mean = mean(r["N"] for r in rows)
    y_mean = mean(r[value] for r in rows)
    return sum((r["N"]-n_mean)*(r[value]-y_mean) for r in rows) / sum(
        (r["N"]-n_mean)**2 for r in rows) * 1e6


def block_run(out, cpu, configs, counts, block, warmup, refs, seed):
    out.mkdir()
    state(out / "state_before.txt")
    schedule = [(cfg, n) for cfg in configs for n in counts]
    random.Random(seed + block).shuffle(schedule)
    write_csv(out / "schedule.csv", [{"config": cfg, "N": n} for cfg, n in schedule])
    telemetry = out / "telemetry.csv"
    with collect(telemetry):
        time.sleep(IDLE_SECONDS)
        pre_end = time.monotonic_ns()
        rows = []
        for cfg, count in schedule:
            time.sleep(RUN_RECOVERY_S)
            rows.append(run_trial(out, cpu, cfg, block, count, warmup, refs))
        time.sleep(RUN_RECOVERY_S + IDLE_SECONDS)
        post_end = time.monotonic_ns()
        time.sleep(0.5)
    state(out / "state_after.txt")
    samples = trace(telemetry)
    before, after = idle(samples, pre_end), idle(samples, post_end)
    drift = abs(after[1] - before[1])
    for row in rows:
        start, end = row["start_ns"], row["end_ns"]
        active, gap = window(samples, start, end)
        midpoint = (start + end) / 2
        ref = before[1] + (after[1] - before[1]) * (midpoint - before[0]) / (after[0] - before[0])
        powers = [p for _, p in active]
        half = len(powers)//2
        net = mean(powers) - ref
        halves = abs(mean(powers[:half]) - mean(powers[half:]))
        ok = drift <= MAX_REF_DRIFT_W and net > 0 and halves <= MAX_HALVES_NET_FRACTION * net
        row.update(active_W=mean(powers), idle_W=ref, reference_drift_W=drift, net_W=net,
                   gross_J=mean(powers)*row["duration_s"], net_J=net*row["duration_s"],
                   active_samples=len(active), max_gap_s=gap, half_difference_W=halves, qa_pass=ok)
    write_csv(out / "trials.csv", rows)
    if not all(r["qa_pass"] for r in rows):
        raise RuntimeError(f"At least one trial failed the declared pilot gates. See {out / 'trials.csv'}.")
    result = []
    for cfg in configs:
        subset = [row for row in rows if row["config"] == cfg]
        result.append({"block": block, "config": cfg, "net_uJ_per_step": fit(subset, "net_J"),
                       "gross_uJ_per_step": fit(subset, "gross_J"),
                       "us_per_step": fit(subset, "duration_s")})
    write_csv(out / "block_slopes.csv", result)
    if any(r["net_uJ_per_step"] <= 0 or r["gross_uJ_per_step"] <= 0 for r in result):
        raise RuntimeError(f"Nonpositive slope. See {out / 'block_slopes.csv'}.")
    return result


def summarize(rows, winner, out):
    blocks = []
    for b in range(1, 6):
        group = {r["config"]: r for r in rows if r["block"] == b}
        cpu, gpu = group[winner], group["gpu"]
        blocks.append({"block": b, **{key: cpu[key] - gpu[key] for key in
                                       ("net_uJ_per_step", "gross_uJ_per_step", "us_per_step")}})
    write_csv(out / "paired_cpu_minus_gpu.csv", blocks)
    summary = {"cpu_winner": winner, "blocks": 5, "boundary": "native internal VDD_IN diagnostic"}
    for key in ("net_uJ_per_step", "gross_uJ_per_step", "us_per_step"):
        vals = [r[key] for r in blocks]
        center = mean(vals)
        half = 2.7764451051977987 * stdev(vals) / math.sqrt(5)
        summary[f"paired_{key}"] = {"mean": center, "nominal_95pct_t_interval": [center-half, center+half]}
    (out / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "campaign"))
    parser.add_argument("--warmup-steps", type=int, default=200000,
                        help="equal, unmeasured warmup count for campaign trials")
    args = parser.parse_args()
    if args.warmup_steps < 8 or args.warmup_steps % 8:
        parser.error("--warmup-steps must be positive and divisible by 8")
    check_mode()
    check_frozen_files()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT / "05_confirmation" / f"EXP006_paired_{args.phase}_{stamp}"
    out.mkdir()
    print(f"Output: {out}", flush=True)
    status = "incomplete"
    try:
        cpu = build_cpu(out)
        refs = expected_weights()
        manifest = {
            "phase": args.phase, "mode": "10W", "GPU_binary_sha256": sha(GPU), "CPU_binary_sha256": sha(cpu),
            "runner_sha256": sha(Path(__file__)), "fixed_CPU_source_sha256": sha(out / "e4_cpu_fixed.cpp"),
            "E9_input_manifests_sha256": MANIFEST_SHA, "warmup_steps": args.warmup_steps,
            "smoke_warmup_steps": 8000, "smoke_measured_steps": 32768, "search_counts": SEARCH_COUNTS,
            "confirm_counts": COUNTS, "CPU_configs": CPU_CONFIGS, "GPU_steps_per_graph": 8,
            "ref_wait_s": IDLE_SECONDS, "ref_tail_s": IDLE_TAIL_S, "run_recovery_s": RUN_RECOVERY_S,
            "sampling_ms": INTERVAL_MS, "max_reference_drift_W": MAX_REF_DRIFT_W,
            "max_power_gap_s": MAX_POWER_GAP_S, "max_net_halves_fraction": MAX_HALVES_NET_FRACTION,
            "W1_rel_tol": W1_TOL, "final_rel_tol": FINAL_TOL,
            "search_blocks": 2, "confirm_blocks": 5, "search_seed": 13021, "confirm_seed": 13081,
            "boundary": "Internal VDD_IN; prospective pilot checks, not E9 acceptance criteria",
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        smoke = out / "smoke"
        smoke.mkdir()
        write_csv(smoke / "trials.csv", [run_trial(smoke, cpu, cfg, 1, 32768, 8000, refs)
                                        for cfg in (*CPU_CONFIGS, "gpu")])
        print("SMOKE PASS: fixed counts, launch count and numerical outputs verified", flush=True)
        if args.phase == "campaign":
            search = [r for b in range(1, 3) for r in block_run(
                out / f"search_{b}", cpu, CPU_CONFIGS, SEARCH_COUNTS, b, args.warmup_steps, refs, 13021)]
            write_csv(out / "cpu_search_slopes.csv", search)
            winner = min(CPU_CONFIGS, key=lambda cfg: mean(
                r["net_uJ_per_step"] for r in search if r["config"] == cfg))
            (out / "cpu_winner.txt").write_text(winner + "\n")
            rows = [r for b in range(1, 6) for r in block_run(
                out / f"confirm_{b}", cpu, (winner, "gpu"), COUNTS, b, args.warmup_steps, refs, 13081)]
            write_csv(out / "confirmation_slopes.csv", rows)
            summarize(rows, winner, out)
        status = "complete"
    finally:
        (out / "status.txt").write_text(status + "\n")
        archive = out.with_suffix(".tar.gz")
        with tarfile.open(archive, "w:gz") as package:
            package.add(out, arcname=out.name)
        print(f"Archive: {archive}", flush=True)


if __name__ == "__main__":
    main()
