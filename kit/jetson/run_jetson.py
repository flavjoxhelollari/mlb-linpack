#!/usr/bin/env python3
"""Run the canonical CUDA grouping study and eight paired processor blocks."""
import argparse
import bisect
import json
import os
from pathlib import Path
import random
import re
import shutil
from statistics import mean
import subprocess
import sys
import time
import traceback

import exp006_grouping_pilot as grouping
import run_exp006_paired_pilot as pilot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from campaign_io import archive_results, csv_write, json_read, json_write, run_checkpoint, run_lock, stats

bench = pilot.bench
CAL_Q = (2, 8, 32)
TEST_Q = (4, 16, 64)
SEED = 261113
MAX_TJ_C = 60.0
CPU_MHZ = 1190
MIN_CPU_CLOCK_FRACTION = 0.95
MAX_IDLE_DRIFT_W = 0.10
CPU_SHA = "78f73253e58842918581767df0ada09e2cb18e04686d60bcbb392d57354f598f"
LOGGER_SHA = "fc5192312a0ee7f57a8a89ad5e22a53af2d578dc2d2af2b9b73e7715b3aefcbc"
T_J = re.compile(r"\btj@([\d.]+)C")
CPU0 = re.compile(r"\bCPU \[\s*\d+%@(\d+)")
GPU = re.compile(r"\bGR3D_FREQ\s+(\S+)")
RECOVERABLE = (RuntimeError, subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError)


def schedule(kind, block, configs):
    rng = random.Random(SEED + block + {"cal": 100, "test": 200, "paired": 300}[kind])
    if kind != "paired":
        trials = [(q, n) for q in configs for n in bench.COUNTS]
        rng.shuffle(trials)
        return trials
    counts = list(bench.COUNTS)
    rng.shuffle(counts)
    orders = [configs, configs, configs[::-1], configs[::-1]]
    rng.shuffle(orders)
    return [(cfg, count) for count, order in zip(counts, orders) for cfg in order]


def state_trace(path):
    result = []
    with path.open() as stream:
        next(stream)
        for line in stream:
            _, stamp, raw = line.split(",", 2)
            temp, cpu, gpu = T_J.search(raw), CPU0.search(raw), GPU.search(raw)
            if bench.POWER.search(raw):
                result.append((int(stamp), float(temp[1]) if temp else None,
                               int(cpu[1]) if cpu else None, gpu[1] if gpu else None))
    return result


def state_checks(trials, states):
    stamps = [s[0] for s in states]
    faults = []
    for row in trials:
        first = bisect.bisect_left(stamps, row["start_ns"])
        last = bisect.bisect_right(stamps, row["end_ns"])
        selected = states[first:last]
        temps = [s[1] for s in selected if s[1] is not None]
        clocks = [s[2] for s in selected if s[2] is not None]
        gpu = sorted({s[3] for s in selected if s[3] is not None})
        fraction = mean(abs(v-CPU_MHZ) <= 0.02*CPU_MHZ for v in clocks) if clocks else None
        row.update(max_tj_C=max(temps) if temps else None, cpu0_clock_fraction=fraction,
                   state_samples=len(selected), gpu_reported_states="|".join(gpu))
        if len(selected) < 8 or len(temps) != len(selected) or len(clocks) != len(selected):
            faults.append(f"{row['run_id']}: missing state samples")
        elif max(temps) > MAX_TJ_C or fraction < MIN_CPU_CLOCK_FRACTION:
            faults.append(f"{row['run_id']}: temperature or CPU0 clock outside protocol")
    return faults


def checked_gpu_outputs(out, group, counts):
    for n in counts:
        selected = [r for r in group if r["N"] == n]
        for suffix in ("w1", "final"):
            values = {(out / f"{r['run_id']}_{suffix}.bin").read_bytes() for r in selected}
            if len(values) != 1:
                raise RuntimeError(f"GPU trajectory differs across grouping settings at N={n} ({suffix})")


def smoke_group(out, refs):
    results = [grouping.run(out, 0, q, 32768, 8000, refs) for q in CAL_Q + TEST_Q]
    checked_gpu_outputs(out, results, (32768,))
    csv_write(out / "trials.csv", results)
    return {"settings": list(CAL_Q + TEST_Q)}


def smoke_pair(out, cpu, refs):
    results = [bench.run_trial(out, cpu, cfg, 0, 32768, 8000, refs) for cfg in ("cpu_1t", "gpu")]
    csv_write(out / "trials.csv", results)
    return {"settings": ["cpu_1t", "gpu"]}


def acquire(out, kind, block, configs, cpu, refs):
    bench.state(out / "state_before.txt")
    planned = schedule(kind, block, configs)
    csv_write(out / "schedule.csv", [{"condition": cfg, "N": n} for cfg, n in planned])
    path = out / "telemetry.csv"
    trials = []
    with bench.collect(path):
        time.sleep(bench.IDLE_SECONDS)
        pre_end = time.monotonic_ns()
        json_write(out / "idle_windows.json", {"pre_end_ns": pre_end})
        for cfg, n in planned:
            time.sleep(bench.RUN_RECOVERY_S)
            row = (bench.run_trial(out, cpu, cfg, block, n, pilot.WARMUP, refs) if kind == "paired"
                   else grouping.run(out, block, cfg, n, pilot.WARMUP, refs))
            row["condition"] = cfg
            trials.append(row)
            csv_write(out / "completed_trial_markers.csv", trials)
        time.sleep(bench.RUN_RECOVERY_S + bench.IDLE_SECONDS)
        post_end = time.monotonic_ns()
        json_write(out / "idle_windows.json", {"pre_end_ns": pre_end, "post_end_ns": post_end})
        time.sleep(.5)
    bench.state(out / "state_after.txt")
    if kind != "paired":
        checked_gpu_outputs(out, trials, bench.COUNTS)
    anchors = pilot.analyze(trials, bench.trace(path), pre_end, post_end)
    faults = state_checks(trials, state_trace(path))
    if anchors["absolute_drift_W"] > MAX_IDLE_DRIFT_W:
        faults.append("Shared bracketing idle drift exceeded 0.10 W")
    json_write(out / "quality.json", {"idle": anchors, "exclusion_reasons": faults})
    csv_write(out / "trials.csv", trials)
    if faults:
        raise RuntimeError("; ".join(faults))
    slopes = []
    for cfg in configs:
        subset = [row for row in trials if row["condition"] == cfg]
        net = bench.fit(subset, "net_J")
        duration = bench.fit(subset, "duration_s")
        slopes.append({"block": block, "condition": cfg, "net_uJ": net,
                       "gross_uJ": bench.fit(subset, "gross_J"), "time_us": duration,
                       "fixed_idle_net_uJ": bench.fit(subset, "fixed_idle_net_J"),
                       "effective_net_W": net/duration if duration > 0 else None,
                       "average_active_W": mean(r["active_W"] for r in subset),
                       "average_idle_W": mean(r["idle_W"] for r in subset)})
    csv_write(out / "slopes.csv", slopes)
    return slopes


def timing_model(records):
    x = [1/r["condition"] for r in records]
    y = [r["time_us"] for r in records]
    mx, my = mean(x), mean(y)
    coefficient = sum((a-mx)*(b-my) for a,b in zip(x,y))/sum((a-mx)**2 for a in x)
    return {"alpha_us_per_update": my-coefficient*mx, "kappa_us_per_submission": coefficient,
            "baseline_time_us_per_update": my,
            "frozen_effective_net_W": mean(r["effective_net_W"] for r in records),
            "calibration_q": CAL_Q, "heldout_q": TEST_Q}


def score_grouping(out, model, cal, test):
    validation = []
    for row in test:
        q = row["condition"]
        pred = model["alpha_us_per_update"] + model["kappa_us_per_submission"]/q
        validation.append({"block": row["block"], "q": q, "measured_time_us": row["time_us"],
                           "predicted_time_us": pred,
                           "baseline_time_us": model["baseline_time_us_per_update"],
                           "measured_net_uJ": row["net_uJ"],
                           "predicted_net_uJ": pred*model["frozen_effective_net_W"],
                           "measured_gross_uJ": row["gross_uJ"],
                           "effective_net_W": row["effective_net_W"]})
    csv_write(out / "grouping_validation.csv", validation)
    all_slopes = [{"phase": phase, **row} for phase, records in (("cal", cal), ("test", test)) for row in records]
    csv_write(out / "grouping_slopes.csv", all_slopes)
    def mae(pred, obs, observations):
        return mean(abs(r[pred]-r[obs]) for r in observations)
    summary = {
        "timing_MAE_us": mae("predicted_time_us","measured_time_us",validation),
        "constant_baseline_MAE_us": mae("baseline_time_us","measured_time_us",validation),
        "exploratory_energy_MAE_uJ": mae("predicted_net_uJ","measured_net_uJ",validation),
        "by_q": {str(q): {
            "measured_time_us": stats(r["measured_time_us"] for r in validation if r["q"]==q),
            "timing_MAE_us": mae("predicted_time_us","measured_time_us",[r for r in validation if r["q"]==q]),
            "baseline_MAE_us": mae("baseline_time_us","measured_time_us",[r for r in validation if r["q"]==q]),
        } for q in TEST_Q},
    }
    components = []
    for phase, records, settings in (("cal", cal, CAL_Q), ("test", test, TEST_Q)):
        for b in range(1,4):
            entries = {r["condition"]:r for r in records if r["block"]==b}
            anchor = entries[settings[0]]
            for q in settings[1:]:
                r = entries[q]
                dt, dp = anchor["time_us"]-r["time_us"], anchor["effective_net_W"]-r["effective_net_W"]
                components.append({"phase":phase,"block":b,"q_anchor":settings[0],"q":q,
                                   "net_difference_uJ":anchor["net_uJ"]-r["net_uJ"],
                                   "duration_component_uJ":mean((anchor["effective_net_W"],r["effective_net_W"]))*dt,
                                   "power_component_uJ":mean((anchor["time_us"],r["time_us"]))*dp})
    csv_write(out / "grouping_time_power.csv", components)
    json_write(out / "grouping_summary.json", summary)
    print("Grouping summary:", json.dumps(summary), flush=True)


def paired_study(out, cpu, refs):
    configs = ("cpu_1t", "gpu")
    run_checkpoint(out / "pair_smoke", lambda attempt: smoke_pair(attempt, cpu, refs), RECOVERABLE)
    results = []
    for b in range(1, 9):
        result = run_checkpoint(out / f"paired_{b:02d}",
                                lambda attempt: acquire(attempt, "paired", b, configs, cpu, refs), RECOVERABLE)
        results.extend(result["result"])
    csv_write(out / "paired_slopes.csv", results)
    contrasts = []
    keys = ("net_uJ", "gross_uJ", "time_us", "fixed_idle_net_uJ")
    for b in range(1, 9):
        cpu_row, gpu_row = [r for r in results if r["block"] == b]
        contrasts.append({"block": b, **{k: cpu_row[k]-gpu_row[k] for k in keys}})
    csv_write(out / "paired_cpu_minus_gpu.csv", contrasts)
    summary = {"cpu_minus_gpu": {k: stats(r[k] for r in contrasts) for k in keys},
               "by_processor": {cfg: {k: stats(r[k] for r in results if r["condition"]==cfg)
                                       for k in keys} for cfg in configs}}
    json_write(out / "paired_summary.json", summary)
    print("Paired summary:", json.dumps(summary), flush=True)


def grouping_study(out, cpu, refs):
    run_checkpoint(out / "grouping_smoke", lambda attempt: smoke_group(attempt, refs), RECOVERABLE)
    def blocks(kind, configs):
        output = []
        for b in range(1,4):
            result = run_checkpoint(out/f"group_{kind}_{b:02d}",
                                    lambda attempt: acquire(attempt,kind,b,configs,cpu,refs), RECOVERABLE)
            output.extend(result["result"])
        return output
    cal = blocks("cal", CAL_Q)
    frozen = out / "grouping_frozen_model.json"
    model = timing_model(cal)
    if frozen.exists():
        if json_read(frozen) != json.loads(json.dumps(model)):
            raise RuntimeError("Calibration checkpoints disagree with the frozen grouping model")
    else:
        json_write(frozen, model)
    score_grouping(out, model, cal, blocks("test", TEST_Q))


def prepare(out, root):
    os.chdir(root)
    bench.CPU_SOURCE = root / "04_characterization/E4_cpu/src/e4_cpu_bench.cpp"
    bench.check_mode()
    if bench.sha(Path(bench.__file__)) != pilot.BASE_SHA:
        raise RuntimeError("Benchmark driver differs from the verified pilot")
    frozen_files = grouping.set_project(root)
    bench.check_frozen_files()
    if bench.sha(bench.GPU) != pilot.GPU_SHA or bench.sha(bench.LOGGER) != LOGGER_SHA:
        raise RuntimeError("GPU binary or logger differs from the verified pilot")
    cpu = out / "e4_cpu_fixed"
    if not cpu.exists() or bench.sha(cpu) != CPU_SHA:
        cpu = bench.build_cpu(out)
    if bench.sha(cpu) != CPU_SHA:
        raise RuntimeError("CPU executable hash differs from the verified pilot")
    pilot_summary = Path(__file__).resolve().with_name("pilot_audit.json")
    manifest = {"counts": bench.COUNTS, "warmup": pilot.WARMUP, "seed": SEED,
                "cal_q": CAL_Q, "test_q": TEST_Q, "cpu_sha256": bench.sha(cpu),
                "source_hashes": frozen_files, "paired_blocks": 8, "blocks_per_grouping_phase": 3,
                "max_tj_C": MAX_TJ_C, "cpu0_nominal_MHz": CPU_MHZ,
                "min_active_cpu_clock_fraction": MIN_CPU_CLOCK_FRACTION, "cpu_clock_tolerance": .02,
                "max_gap_s": bench.MAX_POWER_GAP_S, "max_idle_drift_W": MAX_IDLE_DRIFT_W,
                "hardware_boundary": "Jetson 10W mode 1, VDD_IN",
                "pilot_archive_sha256": json_read(pilot_summary)["archive_sha256"],
                "software_sha256": {p.name: bench.sha(p) for p in
                                    (*Path(__file__).resolve().parent.glob("*.py"),
                                     Path(__file__).resolve().parents[1] / "common/campaign_io.py")}}
    path = out / "manifest.json"
    if path.exists() and json_read(path) != json.loads(json.dumps(manifest)):
        raise RuntimeError("Existing checkpoints belong to a different protocol")
    json_write(path, manifest)
    source = out / "source"
    source.mkdir(exist_ok=True)
    for p in Path(__file__).resolve().parent.iterdir():
        if p.suffix in (".py",".json"):
            shutil.copy2(p, source/p.name)
    shutil.copy2(Path(__file__).resolve().parents[1] / "common/campaign_io.py", source / "campaign_io.py")
    return cpu, bench.expected_weights()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"MLB/task13_jetson_v1_final")
    parser.add_argument("--output",type=Path,default=Path.home()/"MLB_EXP006_One_Shot_jetson_results")
    args = parser.parse_args()
    out = args.output.resolve()
    archive = out.parent / "MLB_EXP006_jetson_latest.tar.gz"
    with run_lock(out):
        status = {}
        try:
            cpu, refs = prepare(out,args.root.resolve())
            for name, study in (("grouping", grouping_study), ("paired", paired_study)):
                try:
                    study(out, cpu, refs)
                except Exception as error:
                    (out / f"{name}_error.txt").write_text(traceback.format_exc())
                    status[name] = str(error)
                else:
                    (out / f"{name}_error.txt").unlink(missing_ok=True)
                    status[name] = "complete"
        except Exception as error:
            (out / "preflight_error.txt").write_text(traceback.format_exc())
            status["preflight"] = str(error)
        else:
            (out / "preflight_error.txt").unlink(missing_ok=True)
        finally:
            status["complete"] = status.get("grouping") == status.get("paired") == "complete"
            archive_results(out,archive,status)
        return 0 if status["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
