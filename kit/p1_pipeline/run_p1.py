#!/usr/bin/env python3
"""P1: energy of the EXP006 classifier pipeline from raw logs on the Raspberry Pi 5 (PROTOCOL_P1.md).

T1 measured the classifier from prepared features. P1 adds what T1 left out: reading the 54 raw compute
logs, windowing and feature extraction, then the same batch 1 inference. Each block runs three rungs at
1 and 3 passes over all 54 logs, one newly launched process each, pinned to core 0, in a seeded random
order. Acquisition is the T1 Pi machinery of ../run.py unchanged: PMIC rail sum at 10 Hz, 60 s idle and
45 s tail, 3 s recovery, clock helper at 1.5 GHz, drift and temperature limits, the core rail external
load rule.

Usage on the Pi:  python3 -u run_p1.py --phase smoke    then    python3 -u run_p1.py --phase campaign
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1_complete_task"))
import run_t1  # noqa: E402  (sets up ../run.py and campaign_io on sys.path)
from run_t1 import kit, t1_guard, archive_results, csv_write, json_read, json_write, run_lock  # noqa: E402
import analyze_p1  # noqa: E402

NS = 1_000_000_000
SEED = 261_123_300
BLOCKS = 8
RUNGS = ("parse", "features", "pipeline")
PASSES = (1, 3)
SMOKE_IDLE = (20, 15)
FROZEN_ROWS = 972054            # data rows in the 54 logs, counted with pandas.read_csv(comment="#")
INPUT_HASH = {
    "inputs/EXP-2026-006_classifier_inputs.tar.gz": "dc7a2c063ab42e6d19cf3e6b8b51e965d491a12dd5853b6e1e03dbe7027b156b",
    "inputs/tiny_mlp.pt": "a6a6223534b6f783906a7e8a7e7632f45491a715985c3100f1ca1f3e842b7301",
    "inputs/build_exp006_classifier.py": "b20f3d2a6910f4a2a5084bc99247724aa741f8025fe322a9360e9d2a7469e640",
    "inputs/expected_predictions.npy": "cac6115606f9b4190177af3fc7032b3287ca55fab265efc576b23ff173d806f2",
}
FROZEN = ("p1_worker.py", "analyze_p1.py", "PROTOCOL_P1.md", "AMENDMENT_P1_1.md", "inputs/all_windows.npz",
          "inputs/all_predictions.npy")
PANDAS = "3.0.5"                # amendment 1: the parser that reproduces the original features
LOG_ROOT = Path.home() / "MLB_P1_logs"
INPUTS = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process(folder, rung, passes, label):
    rid = f"gpu_p1_{rung}_P{passes}_{label}"   # "gpu_" prefix: record the CPU0 clock rule, as T1 process windows
    out = folder / f"{rid}.json"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_DYNAMIC="FALSE", NUMEXPR_NUM_THREADS="1")
    argv = ["taskset", "-c", "0", sys.executable, str(HERE / "p1_worker.py"), rung, str(passes), str(INPUTS), str(out)]
    with (folder / f"{rid}.log").open("w") as log:
        launch = time.monotonic_ns()
        done = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800, cwd=folder)
        exit_ns = time.monotonic_ns()
    if done.returncode:
        raise RuntimeError(f"{rid} exited {done.returncode}. See {folder / (rid + '.log')}")
    rec = json_read(out)
    if not launch < rec["loop_start_ns"] < rec["loop_end_ns"] < exit_ns:
        raise RuntimeError(f"{rid}: markers outside the process window")
    if not rec["quality_ok"]:
        raise RuntimeError(f"{rid}: quality gate failed: {rec}")
    print(f"  {rid}: process {(exit_ns - launch) / NS:.2f} s, loop {(rec['loop_end_ns'] - rec['loop_start_ns']) / NS:.2f} s",
          flush=True)
    return dict(run_id=rid, rung=rung, passes=passes, launch_ns=launch, exit_ns=exit_ns, ready_ns=rec["ready_ns"],
                loop_start_ns=rec["loop_start_ns"], loop_end_ns=rec["loop_end_ns"],
                windows=rec.get("windows"), max_feature_relative_difference=rec.get("max_feature_relative_difference"),
                prediction_agreement=rec.get("prediction_agreement"), pandas=rec["pandas"], torch=rec["torch"])


def block(board, folder, b):
    schedule = [(r, p) for r in RUNGS for p in PASSES]
    random.Random(SEED + b).shuffle(schedule)
    csv_write(folder / "schedule.csv", [dict(rung=r, passes=p) for r, p in schedule])
    board.state(folder / "state_before.txt")
    raw = []
    with board.telemetry(folder):
        time.sleep(board.idle)
        pre_end = time.monotonic_ns()
        for i, (r, p) in enumerate(schedule, 1):
            time.sleep(board.recovery)
            raw.append(process(folder, r, p, f"b{b:02d}_{i}"))
            csv_write(folder / "processes.csv", raw)
        time.sleep(board.recovery + board.idle)
        post_end = time.monotonic_ns()
        json_write(folder / "idle_windows.json", {"pre_end_ns": pre_end, "post_end_ns": post_end})
        time.sleep(max(.5, board.gap + .1))
    board.state(folder / "state_after.txt")
    samples = board.samples(folder / "telemetry.csv")
    task = [dict(run_id=r["run_id"], condition=r["run_id"], start_ns=r["launch_ns"], end_ns=r["exit_ns"],
                 duration_s=(r["exit_ns"] - r["launch_ns"]) / NS) for r in raw]
    anchors = kit.integrate(samples, task, (pre_end, post_end), board)
    t1_guard.check(kit, folder, board.is_jet, task, (pre_end, post_end), board.tail)
    by_id = {t["run_id"]: t for t in task}
    records = [{**r, "block": b, "order": i, "idle_W": by_id[r["run_id"]]["idle_W"], "process_s": by_id[r["run_id"]]["duration_s"],
                "gross_J": by_id[r["run_id"]]["gross_J"], "net_J": by_id[r["run_id"]]["net_J"],
                "max_temp_C": by_id[r["run_id"]]["max_active_temp_C"],
                "cpu0_in_tolerance": by_id[r["run_id"]]["cpu0_in_tolerance"]} for i, r in enumerate(raw, 1)]
    json_write(folder / "quality.json", anchors)
    csv_write(folder / "trials.csv", records)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("smoke", "campaign"), required=True)
    a = p.parse_args()
    out = (Path.home() / "MLB_P1_pi").resolve()
    target = out.parent / (out.name + "_results.tar.gz")

    def interrupted(sig, _):
        raise KeyboardInterrupt(f"signal {sig}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    out.mkdir(exist_ok=True)
    with run_lock(Path.home() / ".mlb_linpack_device"), run_lock(out):
        status = {"complete": False, "phase": a.phase}
        try:
            observed = {k: sha(HERE / k) for k in INPUT_HASH}
            if observed != INPUT_HASH:
                raise RuntimeError(f"P1 inputs differ from the frozen inputs: {observed}")
            try:
                import pandas
            except ImportError:
                raise RuntimeError(f"pandas is missing. Install pandas {PANDAS} (AMENDMENT_P1_1.md).")
            if pandas.__version__ != PANDAS:
                raise RuntimeError(f"pandas {pandas.__version__} found, P1 needs {PANDAS} (AMENDMENT_P1_1.md): "
                                   f"python3 -m pip install --user --break-system-packages pandas=={PANDAS} numpy==<the system version>")
            board = kit.Board(SimpleNamespace(device="pi", experiment="p1", project=None, operands=None), out)
            import torch
            import numpy
            root = LOG_ROOT / "EXP-2026-006"
            if not root.exists():
                LOG_ROOT.mkdir(exist_ok=True)
                with tarfile.open(HERE / "inputs/EXP-2026-006_classifier_inputs.tar.gz") as tar:
                    for m in tar.getmembers():
                        if not m.isfile() and not m.isdir() or m.name.startswith("/") or ".." in Path(m.name).parts:
                            raise RuntimeError(f"Unsafe member {m.name}")
                    tar.extractall(LOG_ROOT)
            logs = sorted(root.glob("cond-*/*dut_pi_compute_log.csv"))
            if len(logs) != 54:
                raise RuntimeError(f"Expected 54 logs in {root}, found {len(logs)}")
            kit.freeze(out / "inputs.json", json.loads(json.dumps(dict(
                experiment="p1_pipeline", seed=SEED, blocks=BLOCKS, rungs=RUNGS, passes=PASSES, inputs=INPUT_HASH,
                frozen={k: sha(HERE / k) for k in FROZEN}, run_p1_sha256=sha(__file__),
                logs_sha256={str(x.relative_to(root)): sha(x) for x in logs}, frozen_rows=FROZEN_ROWS,
                versions=dict(pandas=pandas.__version__, torch=torch.__version__, numpy=numpy.__version__, python=sys.version),
                software=run_t1.software(), rail_names=board.rail_names,
                limits=dict(idle_s=board.idle, idle_tail_s=board.tail, recovery_s=board.recovery, gap_s=board.gap,
                            idle_drift_W=.10, max_Tj_C=60, CPU0_clock_MHz=board.clock,
                            CPU0_clock_rule="recorded for process windows, as T1",
                            external_load="PROTOCOL_B1.md amendment 2 core rail rule")))))
            launches = json_read(out / "launches.json") if (out / "launches.json").exists() else []
            launches.append(dict(phase=a.phase, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
            json_write(out / "launches.json", launches)
            source = out / "source"
            source.mkdir(exist_ok=True)
            for f in [*HERE.glob("*.py"), *HERE.glob("*.md")]:
                shutil.copy2(f, source / f.name)
            global INPUTS
            INPUTS = out / "p1_inputs.json"
            json_write(INPUTS, dict(build_script=str(HERE / "inputs/build_exp006_classifier.py"), log_root=str(root),
                                    checkpoint=str(HERE / "inputs/tiny_mlp.pt"), windows=str(HERE / "inputs/all_windows.npz"),
                                    all_predictions=str(HERE / "inputs/all_predictions.npy"), frozen_rows=FROZEN_ROWS))
            with kit.pi.clocks(out) as clock:
                kit.pi.set_clock(clock, 1_500_000)
                warm = out / f"warmup_{time.strftime('%Y%m%dT%H%M%S')}"
                warm.mkdir()
                for r in RUNGS:
                    process(warm, r, 1, "warmup")
                if a.phase == "smoke":
                    board.idle, board.tail = SMOKE_IDLE
                    kit.attempt(out / "smoke", lambda f: block(board, f, 0))
                else:
                    if not (out / "smoke" / "complete.json").exists():
                        raise RuntimeError("Run the smoke phase first: python3 -u run_p1.py --phase smoke")
                    records = []
                    for b in range(1, BLOCKS + 1):
                        print(f"Block {b} of {BLOCKS}", flush=True)
                        records.extend(kit.attempt(out / f"block_{b:02d}", lambda f: block(board, f, b)))
                    csv_write(out / "trials.csv", records)
                    analyze_p1.run(out / "trials.csv", out / "p1_result.json")
            (out / "error.txt").unlink(missing_ok=True)
            status["complete"] = True
        except (Exception, KeyboardInterrupt) as error:
            (out / "error.txt").write_text(traceback.format_exc())
            status["error"] = str(error)
            print(f"{error}\nDetails: {out / 'error.txt'}", file=sys.stderr, flush=True)
        finally:
            archive_results(out, target, status)
    return 0 if status["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
