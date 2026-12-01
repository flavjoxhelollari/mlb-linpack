#!/usr/bin/env python3
"""Run one EXP006 experiment on a Jetson Orin NX or Raspberry Pi 5."""
import argparse
import json
from bisect import bisect_left, bisect_right
from contextlib import contextmanager, nullcontext
import csv
import hashlib
from importlib import metadata
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import signal
from statistics import mean, median
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / name) for name in ("common", "pi", "jetson")]
from campaign_io import archive_results, csv_write, json_read, json_write, rows, run_lock
import exp006_grouping_pilot as grouping
import exp006_paired_training as jet
import framework
import pmic_logger
import run_jetson as original_jet
import run_pi as original_pi
import run_pi_matched as pi
import validate_outputs as validation

NS = 1_000_000_000
SEED = 261117
RECOVERABLE = (RuntimeError, ValueError, OSError, subprocess.SubprocessError)
OPERAND_NAMES = tuple(pi.OPERAND_HASHES)
PACKAGE_SOURCES = tuple(p for p in HERE.glob("*.py")) + tuple(
    p for folder in ("common", "pi", "jetson") for p in (HERE/folder).iterdir()
    if p.suffix in (".py", ".cpp", ".cu", ".hpp", ".json", ".csv"))


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(1024*1024), b""):
            digest.update(data)
    return digest.hexdigest()


def freeze(path, value):
    if path.exists() and json_read(path) != value:
        raise RuntimeError(f"Existing frozen inputs differ at {path}. Use a new output directory for a new protocol.")
    json_write(path, value)


def attempt(stage, action):
    stage.mkdir(parents=True, exist_ok=True)
    complete = stage / "complete.json"
    if complete.exists():
        return json_read(complete)["result"]
    for i in (1, 2):
        folder = stage / f"attempt_{i:02d}"
        if folder.exists():
            continue
        folder.mkdir()
        print(f"Starting {stage.name}/{folder.name}", flush=True)
        try:
            result = action(folder)
        except RECOVERABLE as exc:
            (folder/"error.txt").write_text(traceback.format_exc())
            print(f"{stage.name}: {exc}", flush=True)
        except BaseException:
            (folder/"error.txt").write_text(traceback.format_exc())
            raise
        else:
            json_write(complete, {"attempt": folder.name, "result": result})
            return json_read(complete)["result"]
    raise RuntimeError(f"Two attempts used for {stage}. See attempt_*/error.txt.")


def command(argv, log, **kwargs):
    with log.open("w") as file:
        print(shlex.join(map(str, argv)), file=file, flush=True)
        result = subprocess.run(argv, stdout=file, stderr=subprocess.STDOUT, **kwargs)
    if result.returncode:
        raise RuntimeError(f"Exit {result.returncode}: {log}")


def linked(binary):
    result = subprocess.check_output(["ldd", binary], text=True, timeout=15)
    if "not found" in result:
        raise RuntimeError(f"Missing runtime library for {binary}:\n{result}")
    libraries = {}
    for line in result.splitlines():
        fields = line.strip().split()
        candidate = fields[2] if len(fields) > 2 and fields[1] == "=>" else fields[0] if fields else ""
        path = Path(candidate)
        if path.is_absolute() and path.is_file():
            libraries[fields[0]] = {"path": str(path.resolve()), "sha256": sha(path)}
    return libraries


def compile_once(out, name, args, sources):
    binary = out/name
    log = out/(name+".build.log")
    recipe = {"command": list(map(str, args)), "sources": {str(p): sha(p) for p in sources}}
    recipe_file = out/(name+".recipe.json")
    if not (binary.is_file() and recipe_file.is_file() and json_read(recipe_file) == recipe):
        target = out/(name+".building")
        command([*args, "-o", target], log, timeout=180)
        target.replace(binary)
        json_write(recipe_file, recipe)
    return binary


class Board:
    def __init__(self, a, out):
        self.device = a.device
        self.experiment = a.experiment
        self.is_jet = a.device == "jetson"
        self.root = a.project or (Path.home() / ("MLB/task13_jetson_v1_final" if self.is_jet else "MLB_EXP006_CPU"))
        self.root = self.root.resolve()
        self.out = out
        self.operands = (a.operands or self.root / ("01_qualification/Q0_operands/canonical" if self.is_jet
                                                    else "operands/canonical")).resolve()
        self.idle, self.tail, self.recovery, self.gap, self.clock, self.target = (
            (90, 60, 8, .30, 1190, 12) if self.is_jet else (60, 45, 3, 1, 1500, 6))
        self.archives = {}
        self.binaries = {}
        self.rail_names = []
        if self.is_jet:
            jet.check_mode()
            self.archives = grouping.set_project(self.root)
            if sha(jet.LOGGER) != original_jet.LOGGER_SHA or sha(jet.GPU) != original_jet.pilot.GPU_SHA:
                raise RuntimeError("Jetson archived GPU or logger hash mismatch")
            jet.CPU_SOURCE = self.root / "04_characterization/E4_cpu/src/e4_cpu_bench.cpp"
            if a.operands and self.operands != jet.OPERANDS:
                raise RuntimeError("Jetson archived binaries must use their canonical operand directory")
        else:
            model = Path("/proc/device-tree/model").read_text().strip("\0")
            if "Raspberry Pi 5" not in model:
                raise RuntimeError(f"Expected Raspberry Pi 5, found {model}")
            pmic = pi.command(["vcgencmd", "pmic_read_adc"])
            self.rail_names = sorted(pmic_logger.parse(pmic)[0])
            names = json_read(HERE/"pi/historical_manifest.json")["rail_names"]
            if self.rail_names != names or len(names) != 12:
                raise RuntimeError(f"PMIC rail set differs from the archive: {self.rail_names}")
            cached = HERE/"pi/e4_cpu_bench_pi5"
            if not cached.is_file() or sha(cached) != original_pi.ARCHIVED_SHA:
                raise RuntimeError("The package's archived Pi executable is missing or has the wrong hash.")
            cached.chmod(0o755)
            self.archives[cached.name] = sha(cached)
        for name, digest in pi.OPERAND_HASHES.items():
            path = self.operands/name
            if not path.is_file() or sha(path) != digest:
                raise RuntimeError(f"Missing or changed canonical operand {path}")
        if (self.operands/"dims.txt").exists():
            raise RuntimeError("Expected canonical EXP006 without a ladder dims.txt")
        self.ops = validation.load(self.operands)
        self.build = out/"build"
        self.build.mkdir(exist_ok=True)

    def state(self, path):
        if self.is_jet:
            jet.state(path)
        else:
            throttle = pi.check_throttle()
            policy = Path("/sys/devices/system/cpu/cpufreq/policy0")
            json_write(path, {"throttle": throttle, **{
                k: (policy/k).read_text().strip() for k in
                ("scaling_governor", "scaling_min_freq", "scaling_max_freq", "scaling_cur_freq")}})

    @contextmanager
    def telemetry(self, folder):
        path = folder/"telemetry.csv"
        if self.is_jet:
            with jet.collect(path):
                time.sleep(1)
                yield
            return
        with (folder/"telemetry.stderr").open("w") as log:
            job = subprocess.Popen([sys.executable, str(HERE/"common/pmic_raw.py"),
                                    "--out", str(path), "--raw-out", str(folder/"pmic_raw.ndjson")],
                                   stderr=log)
            try:
                time.sleep(1)
                if job.poll() is not None:
                    raise RuntimeError("PMIC logger exited. See telemetry.stderr")
                yield
                if job.poll() is not None:
                    raise RuntimeError("PMIC logger exited during acquisition")
            finally:
                if job.poll() is None:
                    job.terminate()
                    try:
                        job.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        job.kill()
                        job.wait()

    def samples(self, path):
        if self.is_jet:
            states = {t: (temp, clock) for t,temp,clock,_ in original_jet.state_trace(path)}
            return [(t, power, *states[t], True) for t, power in jet.trace(path)]
        raw_path = path.with_name("pmic_raw.ndjson")
        valid = set()
        with raw_path.open() as raw:
            for line in raw:
                row = json.loads(line)
                if sorted(pmic_logger.parse(row["vcgencmd"])[0]) == self.rail_names:
                    valid.add(row["mono_ns"])
        return [(int(r["mono_ns"]), float(r["power_W"]), float(r["temp_C"]),
                 float(r["cpu0_freq_MHz"]), int(r["mono_ns"]) in valid) for r in rows(path)]

    def build_binaries(self, experiment, operation):
        cxx = shutil.which("g++") or "g++"
        common = HERE/"common"
        cpp_flags = [cxx, "-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off"]
        if experiment in ("n1", "n3", "e2", "b1") and (not self.is_jet or operation == "infer"):
            src = common/"layer.cpp"
            pkg = subprocess.run(["pkg-config", "--cflags", "--libs", "openblas"], text=True,
                                 capture_output=True, check=False) if shutil.which("pkg-config") else None
            blas = shlex.split(pkg.stdout) if pkg and pkg.returncode == 0 else ["-lopenblas"]
            self.binaries["layer"] = compile_once(self.build, "layer", [*cpp_flags, src, *blas],
                                                  [src, common/"bench.hpp"])
        if self.is_jet and operation == "train":
            cpu = self.build/"e4_cpu_fixed"
            if not cpu.exists() or sha(cpu) != original_jet.CPU_SHA:
                candidates = (Path.home()/"MLB_EXP006_One_Shot_jetson_results/e4_cpu_fixed",
                              Path.home()/"MLB_EXP006_Grouping_Contrast_jetson_results/e4_cpu_fixed")
                for candidate in candidates:
                    if candidate.is_file() and sha(candidate) == original_jet.CPU_SHA:
                        shutil.copy2(candidate, cpu)
                        break
                else:
                    if sha(jet.CPU_SOURCE) != jet.CPU_SOURCE_SHA:
                        raise RuntimeError(f"Jetson archived E4 source hash mismatch: {jet.CPU_SOURCE}")
                    cpu = jet.build_cpu(self.build)
            if sha(cpu) != original_jet.CPU_SHA:
                raise RuntimeError(f"Jetson CPU hash mismatch: {cpu}. Restore the original OpenBLAS/compiler environment.")
            self.binaries.update(ref_cpu=cpu, ref_gpu=jet.GPU)
        if experiment == "n3":
            src = common/"cpu_micro.cpp"
            binary = compile_once(self.build, "cpu_micro", [*cpp_flags, src],
                                  [src, common/"bench.hpp"])
            assembly = subprocess.check_output(["objdump", "-d", binary], text=True, timeout=20)
            (self.build/"cpu_micro.objdump.txt").write_text(assembly)
            if not re.search(r"\bfmla\s+v\d+\.4s", assembly):
                raise RuntimeError("CPU microbenchmark has no disassembled AArch64 vector FMLA.")
            self.binaries["cpu_micro"] = binary
            if self.is_jet:
                nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
                src = common/"gpu_micro.cu"
                self.binaries["gpu_micro"] = compile_once(self.build, "gpu_micro",
                    [nvcc, "-O3", "-std=c++17", "-arch=sm_87", "--fmad=false", src],
                    [src, common/"bench.hpp"])


def plan(a):
    if a.experiment == "b1":
        # Pi build comparison (PROTOCOL_B1.md): the archived timed executable of the frequency
        # confirmation against the fixed count build of N1, in shared randomized blocks
        return ["ref_cpu", "ref_archived"]
    if a.experiment == "c1":
        # Jetson processor confirmation with the GPU implementation found by N1 (PROTOCOL_C1.md)
        return ["ref_cpu", "ref_gpu", "torch_graph"]
    if a.experiment == "e2":
        return ["ref_cpu"]
    if a.experiment == "e5":
        return [f"e5_{backend}_{width}" for width in a.widths for backend in ("cpu","graph")]
    if a.experiment == "n3":
        cpu = ["ref_cpu", "fma_var", "fma_const", "spin", "l1", "l2", "dram"]
        gpu = ["ref_gpu", "gpu_fma_large", "gpu_fma_graph", "gpu_empty_graph", "gpu_empty_single",
               "gpu_copy_1m", "gpu_copy_256m"]
        return cpu + (gpu if a.device == "jetson" else [])
    cpu = ["ref_cpu", "torch_cpu", "numpy", "full_torch_cpu"]
    if a.device == "jetson":
        cpu += ["torch_cuda", "torch_graph", "full_torch_cuda"]
        if a.operation == "train":
            cpu += ["ref_gpu"]
    return cpu


def is_micro(name):
    return name in ("fma_var", "fma_const", "spin", "l1", "l2", "dram") or name.startswith("gpu_")


def is_gpu_row(name):
    return name in ("ref_gpu", "torch_cuda", "torch_graph", "full_torch_cuda") or name.startswith(("gpu_", "e5_graph_"))


# Protocol amendment (declared after the first N1 Jetson pilots, before any campaign block): the CPU0
# clock rule applies to rows whose work runs on the CPU. A GPU row leaves the launching core mostly idle
# (8% load for CUDA Graph replay), and the default governor then lowers its clock. That saving belongs to
# the implementation, so GPU rows record the CPU0 clock fraction and report it instead of being rejected.
CLOCK_RULE = "CPU0 within 2% of nominal for >= 95% of active samples, CPU rows only; GPU rows record it"


# B1: the archived Pi executable keeps its confirmation protocol, timed runs with a 20 s warm up.
# Its "count" in a schedule is the target duration in seconds; the achieved count comes from its marker.
ARCHIVED_TARGETS_S = (4, 8, 12, 20)
ARCHIVED_WARMUP_S = 20


def is_timed(name):
    return name == "ref_archived"


# B1 amendment 2: reject blocks with CPU load from outside the test, seen on the PMIC core rail.
B1_IDLE_CORE_MAX_W = 0.60
B1_TRIAL_CORE_SPREAD_W = 0.15


def core_guard(folder, trials, anchors, tail_s):
    """Raise if an idle window or a trial shows core rail power from outside the test (PROTOCOL_B1.md, amendment 2)."""
    data = rows(folder/"telemetry.csv")
    stamps = [int(r["mono_ns"]) for r in data]
    core = [float(r["vdd_core_W"]) for r in data]
    def window(start, end):
        values = [c for t, c in zip(stamps, core) if start <= t <= end]
        if len(values) < 8:
            raise RuntimeError(f"Insufficient core rail samples in [{start}, {end}]")
        return mean(values)
    idle = [window(end - tail_s*NS, end) for end in anchors]
    per_trial = [window(r["start_ns"], r["end_ns"]) for r in trials]
    for r, value in zip(trials, per_trial):
        r["core_W"] = value
    centre = median(per_trial)
    report = {"idle_core_W": idle, "trial_core_median_W": centre,
              "trial_core_max_deviation_W": max(abs(v - centre) for v in per_trial),
              "limits": {"idle_core_max_W": B1_IDLE_CORE_MAX_W, "trial_core_spread_W": B1_TRIAL_CORE_SPREAD_W}}
    json_write(folder/"core_guard.json", report)
    if max(idle) > B1_IDLE_CORE_MAX_W:
        raise RuntimeError(f"Idle core rail {max(idle):.3f} W exceeds {B1_IDLE_CORE_MAX_W} W: load from outside the test")
    if report["trial_core_max_deviation_W"] > B1_TRIAL_CORE_SPREAD_W:
        raise RuntimeError(f"Trial core rail deviates {report['trial_core_max_deviation_W']:.3f} W from the block "
                           "median: load from outside the test")


def quantum(name, op):
    # Legacy cuBLAS accepts chunks of eight; inference cycles the complete bank.
    # The archived Jetson training counts were aligned to 8,192.
    if name == "ref_gpu":
        return 8192
    if op == "train" and (name == "torch_graph" or name.startswith("e5_graph_")):
        return 8
    return 16 if op == "infer" and not is_micro(name) else 1


def trial(board, folder, name, op, count, suffix, phase):
    rid = f"{name}_{op}_N{count}_{suffix}"
    marker = folder/(rid+"_marker.csv")
    final = folder/(rid+"_final.bin")
    first = folder/(rid+"_first.bin")
    check_path = folder/(rid+"_checks.json")
    log = folder/(rid+".log")
    threads = 4 if board.is_jet and name == "ref_cpu" and op == "infer" else 1
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE", NVIDIA_TF32_OVERRIDE="0",
               NUMEXPR_NUM_THREADS="1")
    pinned = ["taskset", "-c", "0-3" if threads == 4 else "0"]
    is_gpu = is_gpu_row(name)
    if name == "ref_gpu":
        pinned = []
    elif is_gpu:
        pinned = ["taskset", "-c", "0"]
    warm = 128 if phase == "smoke" else 2048
    ops = board.ops
    operands = board.operands
    backend = name
    if name.startswith("e5_"):
        _, impl, width = name.split("_")
        backend = f"torch_{impl}"
        operands, ops = board.width_operands[int(width)]
    if is_timed(name):
        target, warm_s = (1, 1) if phase == "smoke" else (count, ARCHIVED_WARMUP_S)
        args = [HERE/"pi/e4_cpu_bench_pi5", "--mode", op, "--impl", "openblas", "--threads", "1",
                "--target-seconds", str(target), "--warmup-seconds", str(warm_s), "--operands", operands,
                "--run-id", rid, "--marker-out", marker, "--output-out", final]
        if op == "train":
            args += ["--w1-out", first]
    elif name == "ref_gpu" or (name == "ref_cpu" and "ref_cpu" in board.binaries):
        warm = 200_000 if phase == "campaign" else warm
        exe = board.binaries[name]
        args = [exe, "--mode", op, "--steps", str(count), "--warmup-steps", str(warm),
                "--run-id", rid, "--marker-out", marker, "--output-out", final, "--w1-out", first]
        args += ["--train-chunk", "8"] if name == "ref_gpu" else ["--impl","openblas","--threads","1"]
    elif name == "ref_cpu":
        args = [board.binaries["layer"], op, str(count), str(warm), board.operands, rid, marker, final, first]
    elif is_micro(name):
        exe = board.binaries["gpu_micro" if is_gpu else "cpu_micro"]
        args = [exe, name, str(count), rid, marker]
    else:
        args = [sys.executable, HERE/"common/framework.py", backend, op, str(count), str(warm),
                operands, rid, marker, final, first]
    proc_start = time.monotonic_ns()
    command([*pinned, *args], log, cwd=board.root if board.is_jet else folder, env=env, timeout=1800)
    proc_end = time.monotonic_ns()
    record, = rows(marker)
    start, end = (int(record[k]) for k in ("start_mono_ns", "end_mono_ns"))
    achieved = int(record["logical_ops"])
    expected_ops = achieved if is_timed(name) else count
    if (record.get("run_id", rid) != rid or achieved != expected_ops or achieved <= 0
            or not proc_start <= start < end <= proc_end):
        raise RuntimeError(f"Invalid marker {marker}")
    if name == "ref_gpu" and int(record["graph_launches"])*8 != count:
        raise RuntimeError(f"Graph launch count mismatch at {marker}")
    if name == "ref_cpu" and "ref_cpu" in board.binaries and (record["impl"], record["threads"]) != ("openblas", "1"):
        raise RuntimeError(f"Archived CPU implementation mismatch at {marker}")
    if is_micro(name):
        check = {"valid": True, "check": "native microbenchmark self-check; spin/empty kernels have no numerical output"}
    elif name.startswith("full_"):
        check = framework.check_full(ops, op, first, final)
    elif op == "train":
        check = validation.check_train(ops, first, final)
    else:
        check = validation.check_infer(ops, final)
        check.pop("final_rel_to_Wstar")
    # Preserve failed and nonfinite checks in valid JSON.
    check = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k,v in check.items()}
    json_write(check_path, check)
    if not check["valid"]:
        raise RuntimeError(f"FP64 correctness failure: {check_path}")
    print(f"  {rid}: {(end-start)/NS:.3f} s", flush=True)
    result = {"run_id": rid, "condition": name, "N": achieved, "start_ns": start, "end_ns": end,
              "duration_s": (end-start)/NS}
    if is_timed(name):
        result["target_s"] = count
    return result


def slope(records, key):
    x_mean, y_mean = mean(r["N"] for r in records), mean(r[key] for r in records)
    return sum((r["N"]-x_mean)*(r[key]-y_mean) for r in records) / sum((r["N"]-x_mean)**2 for r in records)


def integrate(samples, trials, idle_ends, board):
    ts = [s[0] for s in samples]
    if len(ts) < 3 or any(b <= a for a,b in zip(ts, ts[1:])):
        raise RuntimeError("Nonmonotonic or insufficient telemetry")
    def window(start, end):
        i, j = bisect_right(ts, start)-1, bisect_left(ts, end)
        if i < 0 or j >= len(ts) or j <= i:
            raise RuntimeError(f"Telemetry does not bracket [{start}, {end}]")
        selected = samples[i:j+1]
        gaps = [(b[0]-a[0])/NS for a,b in zip(selected, selected[1:])]
        gap = max(gaps)
        if gap > board.gap or any(not s[4] or not math.isfinite(s[1]) for s in selected):
            raise RuntimeError(f"Telemetry gap {gap:.3f} s or invalid rail set in [{start}, {end}]")
        return selected, gap
    anchors = []
    for end in idle_ends:
        start = end - board.tail*NS
        points, _ = window(start, end)
        powers = [s[1] for s in points if start <= s[0] <= end]
        if len(powers) < 8:
            raise RuntimeError("Insufficient idle samples")
        anchors.append(((start+end)/2, mean(powers)))
    (t0,p0), (t1,p1) = anchors
    if abs(p0-p1) > .10:
        raise RuntimeError(f"Idle drift {abs(p0-p1):.4f} W exceeds 0.10 W")
    for run in trials:
        start, end = run["start_ns"], run["end_ns"]
        points, gap = window(start, end)
        active = [s for s in points if start <= s[0] <= end]
        if len(active) < 8 or any(s[2] is None or s[3] is None or
                                  not math.isfinite(s[2]) or not math.isfinite(s[3]) for s in active):
            raise RuntimeError(f"{run['run_id']}: incomplete temperature/CPU clock data")
        temp = max(s[2] for s in active)
        within = mean(abs(s[3]-board.clock) <= .02*board.clock for s in active)
        clock_rule = not is_gpu_row(run["condition"])
        if temp > 60 or (clock_rule and within < .95):
            raise RuntimeError(f"{run['run_id']}: Tj={temp:.1f} C, CPU0 in tolerance={within:.1%}")
        run["cpu0_clock_rule_applied"] = clock_rule
        idle = p0 + (p1-p0)*((start+end)/2-t0)/(t1-t0)
        gross = 0.0
        for a,b in zip(points, points[1:]):
            left, right = max(start,a[0]), min(end,b[0])
            if right > left:
                pa = a[1]+(b[1]-a[1])*(left-a[0])/(b[0]-a[0])
                pb = a[1]+(b[1]-a[1])*(right-a[0])/(b[0]-a[0])
                gross += (pa+pb)*.5*(right-left)/NS
        run.update(gross_J=gross, net_J=gross-idle*run["duration_s"], idle_W=idle,
                   gap_s=gap, max_active_temp_C=temp, cpu0_in_tolerance=within)
    return {"pre_idle_W": p0, "post_idle_W": p1, "drift_W": p1-p0, "anchors_ns": [t0,t1]}


def collect(board, folder, plan_counts, op, b, pilot=False):
    board.state(folder/"state_before.txt")
    schedule = [(name, n) for name, counts in plan_counts.items() for n in counts]
    random.Random(SEED+b+1000*pilot).shuffle(schedule)
    csv_write(folder/"schedule.csv", [{"condition": c, "N": n} for c,n in schedule])
    data = []
    with board.telemetry(folder):
        time.sleep(board.idle)
        pre_end = time.monotonic_ns()
        json_write(folder/"idle_windows.json", {"pre_end_ns": pre_end})
        for i,(name,count) in enumerate(schedule):
            time.sleep(board.recovery)
            data.append(trial(board, folder, name, op, count, str(i+1), "pilot" if pilot else "campaign"))
            csv_write(folder/"trial_markers.csv", data)
        time.sleep(board.recovery + board.idle)
        post_end = time.monotonic_ns()
        json_write(folder/"idle_windows.json", {"pre_end_ns": pre_end, "post_end_ns": post_end})
        time.sleep(max(.5, board.gap+0.1))
    board.state(folder/"state_after.txt")
    anchors = integrate(board.samples(folder/"telemetry.csv"), data, (pre_end,post_end), board)
    if board.experiment == "b1":
        core_guard(folder, data, (pre_end, post_end), board.tail)
    json_write(folder/"quality.json", anchors)
    csv_write(folder/"trials.csv", data)
    if pilot:
        return data
    items = []
    for name in plan_counts:
        r = [t for t in data if t["condition"] == name]
        items.append({"block": b, "condition": name, "idle_W": mean(x["idle_W"] for x in r),
                      **{key: 1e6*slope(r, v) for key,v in
                         (("net_uJ","net_J"),("gross_uJ","gross_J"),("time_us","duration_s"))}})
    csv_write(folder/"slopes.csv", items)
    return items


def smoke_count(name, op):
    q = quantum(name, op)
    return 1 if is_micro(name) else max(q, 512 if op == "train" else 16)


def rounded(value, q):
    return max(q, int(math.ceil(value/q))*q)


def smoke(board, folder, conditions, a):
    for name in conditions:
        trial(board, folder, name, a.operation, smoke_count(name, a.operation), "smoke", "smoke")
    return {"conditions": conditions}


def pilot(board, folder, conditions, a):
    screen = folder/"screen"
    screen.mkdir()
    counts = {}
    for name in conditions:
        if is_timed(name):
            counts[name] = ARCHIVED_TARGETS_S[0]      # validated below at its shortest target
            continue
        q = quantum(name, a.operation)
        count = smoke_count(name, a.operation)
        duration = 0.0
        for i in range(15):
            result = trial(board, screen, name, a.operation, count, str(i+1), "pilot")
            duration = result["duration_s"]
            if duration >= .25:
                break
            count = rounded(count*min(32, max(2, .35/max(duration, 1e-9))),q)
        if duration < .25:
            raise RuntimeError(f"Pilot cannot time {name} reliably")
        counts[name] = rounded(count*board.target/duration,q)
    # A genuine measured pilot validates power and state at the chosen shortest count.
    validated = collect(board, folder, {k:[v] for k,v in counts.items()}, a.operation, 0, pilot=True)
    for row in validated:
        duration = row["duration_s"]
        if not .5*board.target <= duration <= 2*board.target:
            raise RuntimeError(f"{row['condition']} pilot duration {duration:.2f}s was far from target")
    return {k: (list(ARCHIVED_TARGETS_S) if is_timed(k) else [v*i for i in (1,2,3,4)]) for k,v in counts.items()}


def optional_onnx(board, folder, mode):
    if mode == "off":
        return {"included": False, "reason": "disabled in declared plan"}
    probe = folder/"onnx_probe"
    probe.mkdir(exist_ok=True)
    try:
        trial(board, probe, "onnx", "infer", 16, "probe", "smoke")
    except RECOVERABLE as error:
        if mode == "require":
            raise
        return {"included": False, "reason": str(error)}
    return {"included": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=("n1","n3","n5","e2","e5","c1","b1"))
    p.add_argument("device", choices=("jetson","pi"))
    p.add_argument("operation", nargs="?", choices=("train","infer"))
    p.add_argument("--phase", choices=("smoke", "pilot", "campaign"), default="campaign")
    p.add_argument("--project", type=Path)
    p.add_argument("--operands", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--onnx", choices=("auto","off","require"), default="auto")
    p.add_argument("--widths", nargs="+", type=int)
    a_width_default = (32,64,96,128,192)
    p.add_argument("--operator", choices=("A","B"))
    p.add_argument("--session", type=int)
    p.add_argument("--operator-log", type=Path)
    a = p.parse_args()
    if a.experiment in ("n3", "e2", "n5", "e5", "c1"):
        required = {"n3":"train", "e2":"infer", "e5":"train", "c1":"train", "n5":"train" if a.device == "jetson" else None}[a.experiment]
        if a.operation is not None and a.operation != required:
            p.error(f"Operation for {a.experiment} is selected automatically")
        a.operation = required
    if a.experiment in ("n1", "b1") and not a.operation:
        p.error(f"Give {a.experiment.upper()} operation train or infer")
    if a.experiment == "b1" and a.device != "pi":
        p.error("B1 uses the Raspberry Pi")
    if a.experiment in ("e2","e5","c1") and a.device != "jetson":
        p.error("E2, E5 and C1 use Jetson")
    if a.widths is not None and a.experiment != "e5":
        p.error("--widths is for E5")
    if a.experiment == "e5":
        a.widths = sorted(set(a.widths or a_width_default))
        if len(a.widths) < 2 or a.widths[0] < 8 or a.widths[-1] > 192:
            p.error("E5 needs at least two distinct widths in [8,192]")
    if a.experiment == "n5":
        if not a.operator or not a.session or not a.operator_log:
            p.error("N5 needs --operator A|B, --session NUMBER and --operator-log PATH")
        if a.phase != "campaign" or a.operands:
            p.error("N5 uses the original phase and operands")
    elif a.operator or a.session or a.operator_log:
        p.error("Operator and session arguments are for N5")
    out = (a.output or Path.home()/f"MLB_{a.experiment.upper()}_{a.device}_{a.operation or 'both'}").resolve()
    if a.experiment == "n5":
        import reproduction
        with run_lock(Path.home()/".mlb_linpack_device"):
            return reproduction.run(a,out)
    target = out.parent/(out.name+"_results.tar.gz")
    def interrupted(sig,_):
        raise KeyboardInterrupt(f"signal {sig}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    with run_lock(Path.home()/".mlb_linpack_device"), run_lock(out):
        status = {"complete": False, "phase": a.phase}
        try:
            board = Board(a,out)
            geometry_hashes = {}
            if a.experiment == "e5":
                import geometry
                board.width_operands, geometry_hashes = geometry.prepare(out,a.widths)
            else:
                board.build_binaries(a.experiment,a.operation)
            bmax = {"n1":5,"n3":4,"e2":8,"e5":5,"c1":16,"b1":8}[a.experiment]
            source_hashes = {str(x.relative_to(HERE)): sha(x) for x in PACKAGE_SOURCES}
            binary_hashes = {k: {"sha256":sha(v),"libraries":linked(v)} for k,v in board.binaries.items()}
            distributions = {d.metadata["Name"].lower(): d.version for d in metadata.distributions()
                             if d.metadata["Name"] and d.metadata["Name"].lower() in
                             ("torch","numpy","onnx","onnxruntime","onnxruntime-gpu","scipy")}
            freeze(out/"inputs.json", {"experiment":a.experiment,"device":a.device,"operation":a.operation,
                "onnx":a.onnx if a.experiment=="n1" and a.operation=="infer" else None, "seed":SEED,
                "blocks":bmax, "binaries":binary_hashes, "geometry_operand_hashes":geometry_hashes,"archived_inputs":board.archives,"operands":pi.OPERAND_HASHES,
                "rail_names":board.rail_names,"sources":source_hashes,
                "python":sys.version,"numpy":framework.np.__version__,"framework_versions":distributions,
                "boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "limits":{"idle_s":board.idle,"idle_tail_s":board.tail,"recovery_s":board.recovery,
                          "gap_s":board.gap,"idle_drift_W":.10,"max_Tj_C":60,"CPU0_clock_MHz":board.clock,
                          "CPU0_clock_rule":CLOCK_RULE}})
            for filename in OPERAND_NAMES:
                (out/"operands").mkdir(exist_ok=True)
                shutil.copy2(board.operands/filename,out/"operands"/filename)
            for source in PACKAGE_SOURCES:
                copy = out/"source"/source.relative_to(HERE)
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source,copy)
            with (out/"python_packages.txt").open("w") as log:
                subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"], timeout=30,
                               stdout=log, stderr=subprocess.STDOUT, check=False)
            condition_names = plan(a)
            with (nullcontext(None) if board.is_jet else pi.clocks(out)) as clock:
                if clock is not None:
                    pi.set_clock(clock, 1_500_000)
                decision = out/"onnx.json"
                if a.operation == "infer" and a.experiment == "n1":
                    if not decision.exists():
                        json_write(decision, optional_onnx(board,out,a.onnx))
                    if json_read(decision)["included"]:
                        condition_names.append("onnx")
                attempt(out/"smoke", lambda d: smoke(board,d,condition_names,a))
                if a.phase != "smoke":
                    counts = attempt(out/"pilot", lambda d: pilot(board,d,condition_names,a))
                    freeze(out/"frozen_counts.json", counts)
                if a.phase == "campaign":
                    records = []
                    for b in range(1,bmax+1):
                        records.extend(attempt(out/f"block_{b:02d}",
                                               lambda d: collect(board,d,counts,a.operation,b)))
                    csv_write(out/"block_slopes.csv", records)
                    import summarize
                    summarize.run(a,records,out)
            (out/"error.txt").unlink(missing_ok=True)
            status["complete"] = True
        except (Exception, KeyboardInterrupt) as error:
            (out/"error.txt").write_text(traceback.format_exc())
            status["error"] = str(error)
            print(f"{error}\nDetails: {out/'error.txt'}",file=sys.stderr,flush=True)
        finally:
            archive_results(out,target,status)
    return 0 if status["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
