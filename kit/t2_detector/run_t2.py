#!/usr/bin/env python3
"""T2: does a reference below the YOLO11n task predict the task's energy per image? (PROTOCOL_T2.md)

Jetson Orin NX at 10 W. Every block runs, for each candidate (cpu1, cpu4, gpu), three rungs at two counts,
one newly launched process each, in a seeded random order:
  layer      the largest YOLO11n convolution alone (t2_worker.py)
  synthetic  the task's model call on a seeded input, nothing else (t2_worker.py)
  task       the S1 deployment process unchanged (../s1_selection/s1_worker.py) on images 244 to 499
Marginal energy per item comes from the difference between the two counts of a block. The forecasts are
fixed functions of the lower rungs (analyze_t2.py). Acquisition, idle anchors, limits and the external
load rule are those of S1, through ../s1_selection/run_s1.py.

Usage on the Jetson:  python3 -u run_t2.py --phase smoke    then    python3 -u run_t2.py --phase campaign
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
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "s1_selection"))
import run_s1 as s1  # noqa: E402   (sets up ../run.py, campaign_io and t1_guard on sys.path)
from run_s1 import kit, archive_results, csv_write, json_read, json_write, run_lock  # noqa: E402
import t2_worker  # noqa: E402
import analyze_t2  # noqa: E402

NS = 1_000_000_000
SEED = 261_123_200
BLOCKS = 6
CANDIDATES = ("cpu1", "cpu4", "gpu")
RUNGS = ("layer", "synthetic", "task")
COUNTS = {  # (low, high) per rung and candidate
    ("layer", "cpu1"): (64, 512), ("layer", "cpu4"): (64, 512), ("layer", "gpu"): (1024, 8192),
    ("synthetic", "cpu1"): (8, 64), ("synthetic", "cpu4"): (8, 64), ("synthetic", "gpu"): (16, 256),
    ("task", "cpu1"): (8, 64), ("task", "cpu4"): (8, 64), ("task", "gpu"): (16, 256)}
SMOKE_COUNTS = {k: (max(1, lo // 8), max(2, lo // 4)) for k, (lo, _) in COUNTS.items()}
FIRST_IMAGE = 244          # images 244 to 499, unused by S1 since its design check ended at fixed_only
S1_OUT = Path.home() / "MLB_S1_jetson_calibration"
FROZEN = ("t2_worker.py", "analyze_t2.py", "PROTOCOL_T2.md")
INPUTS = None


def sha(path):
    return s1.sha(path)


def rung_worker(folder, rung, cand, count, label):
    rid = f"t2_{rung}_{cand}_C{count}_{label}"
    out = folder / f"{rid}.json"
    env = dict(os.environ, OMP_NUM_THREADS="1" if cand == "cpu1" else "4", OPENBLAS_NUM_THREADS="1")
    env.pop("NVIDIA_TF32_OVERRIDE", None)
    argv = ["taskset", "-c", s1.CORES[cand if rung != "synref" else "cpu4"], sys.executable, str(HERE / "t2_worker.py"),
            rung, cand, str(count), str(INPUTS), str(out)]
    with (folder / f"{rid}.log").open("w") as log:
        launch = time.monotonic_ns()
        done = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3600, cwd=HERE)
        exit_ns = time.monotonic_ns()
    if done.returncode:
        raise RuntimeError(f"{rid} exited {done.returncode}. See {folder / (rid + '.log')}")
    rec = json_read(out)
    if not launch < rec["loop_start_ns"] <= rec["loop_end_ns"] < exit_ns:
        raise RuntimeError(f"{rid}: markers outside the process window")
    if rung != "synref" and rec["relative_error"] > rec["tolerance"]:
        raise RuntimeError(f"{rid}: output error {rec['relative_error']:.2e} above {rec['tolerance']:.0e}")
    print(f"  {rid}: process {(exit_ns - launch) / NS:.2f} s, loop {(rec['loop_end_ns'] - rec['loop_start_ns']) / NS:.2f} s"
          + (f", error {rec['relative_error']:.1e}" if "relative_error" in rec else ""), flush=True)
    return dict(run_id=rid, rung=rung, candidate=cand, count=count, launch_ns=launch, exit_ns=exit_ns,
                ready_ns=rec["ready_ns"], loop_start_ns=rec["loop_start_ns"], loop_end_ns=rec["loop_end_ns"],
                quality=rec.get("relative_error"))


def one(folder, rung, cand, count, label, reference):
    if rung == "task":
        r = s1.worker(folder, cand, count, FIRST_IMAGE, label, reference)[0]
        return dict(run_id=r["run_id"], rung="task", candidate=cand, count=count, launch_ns=r["launch_ns"],
                    exit_ns=r["exit_ns"], ready_ns=r["ready_ns"], loop_start_ns=r["loop_start_ns"],
                    loop_end_ns=r["loop_end_ns"], quality=r["agreement"])
    return rung_worker(folder, rung, cand, count, label)


def block(board, folder, b, reference, counts):
    schedule = [(r, c, n) for r in RUNGS for c in CANDIDATES for n in counts[(r, c)]]
    random.Random(SEED + b).shuffle(schedule)
    csv_write(folder / "schedule.csv", [dict(rung=r, candidate=c, count=n) for r, c, n in schedule])
    board.state(folder / "state_before.txt")
    raw = []
    with board.telemetry(folder):
        time.sleep(board.idle)
        pre_end = time.monotonic_ns()
        for i, (r, c, n) in enumerate(schedule, 1):
            time.sleep(board.recovery)
            raw.append(one(folder, r, c, n, f"b{b:02d}_{i}", reference))
            csv_write(folder / "processes.csv", raw)
        time.sleep(board.recovery + board.idle)
        post_end = time.monotonic_ns()
        json_write(folder / "idle_windows.json", {"pre_end_ns": pre_end, "post_end_ns": post_end})
        time.sleep(max(.5, board.gap + .1))
    board.state(folder / "state_after.txt")
    samples = board.samples(folder / "telemetry.csv")
    windows = [dict(run_id=r["run_id"], condition="gpu_task_t2", start_ns=r["launch_ns"], end_ns=r["exit_ns"],
                    duration_s=(r["exit_ns"] - r["launch_ns"]) / NS) for r in raw]
    anchors = kit.integrate(samples, windows, (pre_end, post_end), board)
    s1.load_guard(folder, raw, (pre_end, post_end), board.tail)
    by_id = {w["run_id"]: w for w in windows}
    records = [{**r, "block": b, "order": i, "idle_W": by_id[r["run_id"]]["idle_W"], "process_s": by_id[r["run_id"]]["duration_s"],
                "gross_J": by_id[r["run_id"]]["gross_J"], "net_J": by_id[r["run_id"]]["net_J"],
                "max_temp_C": by_id[r["run_id"]]["max_active_temp_C"]} for i, r in enumerate(raw, 1)]
    json_write(folder / "quality.json", anchors)
    csv_write(folder / "trials.csv", records)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("smoke", "campaign"), required=True)
    a = p.parse_args()
    out = (Path.home() / "MLB_T2_detector").resolve()
    target = out.parent / (out.name + "_results.tar.gz")

    def interrupted(sig, _):
        raise KeyboardInterrupt(f"signal {sig}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    out.mkdir(exist_ok=True)
    with run_lock(Path.home() / ".mlb_linpack_device"), run_lock(out):
        status = {"complete": False, "phase": a.phase}
        try:
            if {k: sha(s1.HERE / k) for k in s1.FROZEN_HASH} != s1.FROZEN_HASH:
                raise RuntimeError("The S1 worker, postprocessing or converter differ from their frozen versions.")
            missing = [str(v) for v in s1.ASSETS.values() if not v.exists()]
            if missing:
                raise RuntimeError(f"Missing S1 assets: {missing}")
            conversion = json_read(s1.ASSETS["torchscript_record"])
            if (conversion["torchscript_sha256"] != sha(s1.ASSETS["torchscript"]) or conversion["engine_sha256"] != sha(s1.ASSETS["engine"])
                    or conversion["onnx_sha256"] != sha(s1.ASSETS["onnx"])):
                raise RuntimeError("The TorchScript file does not match its conversion record.")
            reference = S1_OUT / "reference_detections.json"
            if not reference.exists() or sha(reference) != json_read(S1_OUT / "reference_sha256.json")["sha256"]:
                raise RuntimeError(f"S1 reference detections missing or changed: {reference}")
            board = kit.Board(SimpleNamespace(device="jetson", experiment="t2", project=None, operands=None), out)
            import importlib
            versions = {m: importlib.import_module(m).__version__ for m in ("numpy", "tensorrt", "torch")}
            kit.freeze(out / "inputs.json", json.loads(json.dumps(dict(
                experiment="t2_detector_transfer", seed=SEED, blocks=BLOCKS, candidates=CANDIDATES, rungs=RUNGS,
                counts={f"{r}_{c}": v for (r, c), v in COUNTS.items()}, first_image=FIRST_IMAGE, layer=t2_worker.LAYER,
                frozen={k: sha(HERE / k) for k in FROZEN}, run_t2_sha256=sha(__file__),
                s1_frozen=s1.FROZEN_HASH, s1_reference_sha256=sha(reference),
                assets={k: dict(path=str(v), sha256=sha(v)) for k, v in s1.ASSETS.items()}, versions=versions,
                limits=dict(idle_s=board.idle, idle_tail_s=board.tail, recovery_s=board.recovery, gap_s=board.gap,
                            idle_drift_W=.10, max_Tj_C=60, external_load="T1 amendment 4; cpu4 processes exempt")))))
            launches = json_read(out / "launches.json") if (out / "launches.json").exists() else []
            launches.append(dict(phase=a.phase, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
            json_write(out / "launches.json", launches)
            source = out / "source"
            source.mkdir(exist_ok=True)
            for f in [*HERE.glob("*.py"), *HERE.glob("*.md")]:
                shutil.copy2(f, source / f.name)
            # Quality references, made once and frozen by hash.
            import numpy as np
            setup = out / "setup"
            setup.mkdir(exist_ok=True)
            layer_ref = setup / "layer_reference.npy"
            if not layer_ref.exists():
                np.save(layer_ref, t2_worker.layer_reference())
            global INPUTS
            INPUTS = out / "t2_inputs.json"
            paths = {k: str(v) for k, v in s1.ASSETS.items()}
            paths.update(layer_reference=str(layer_ref), synthetic_reference=str(setup / "synthetic_reference.npy"),
                         synthetic_reference_out=str(setup / "synthetic_reference.npy"))
            json_write(INPUTS, paths)
            s1.ASSETS_JSON = INPUTS
            if not (setup / "synthetic_reference.npy").exists():
                rung_worker(setup, "synref", "cpu4", 1, "ref")
            kit.freeze(out / "references_sha256.json", {n: sha(setup / n) for n in ("layer_reference.npy", "synthetic_reference.npy")})
            warm = out / f"warmup_{time.strftime('%Y%m%dT%H%M%S')}"
            warm.mkdir()
            for c in CANDIDATES:
                for r in RUNGS:
                    one(warm, r, c, SMOKE_COUNTS[(r, c)][0], "warmup", reference)
            if a.phase == "smoke":
                board.idle, board.tail = s1.SMOKE_IDLE
                kit.attempt(out / "smoke", lambda f: block(board, f, 0, reference, SMOKE_COUNTS))
            else:
                if not (out / "smoke" / "complete.json").exists():
                    raise RuntimeError("Run the smoke phase first: python3 -u run_t2.py --phase smoke")
                records = []
                for b in range(1, BLOCKS + 1):
                    print(f"Block {b} of {BLOCKS}", flush=True)
                    records.extend(kit.attempt(out / f"block_{b:02d}", lambda f: block(board, f, b, reference, COUNTS)))
                csv_write(out / "trials.csv", records)
                analyze_t2.run(out / "trials.csv", out / "t2_result.json")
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
