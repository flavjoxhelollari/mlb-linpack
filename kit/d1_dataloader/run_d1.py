#!/usr/bin/env python3
"""D1: how much energy does replacing the DataLoader save in the classifier training task? (PROTOCOL_D1.md)

Each scored process runs the T1 training loop with one of two data paths (d1_worker.py): the T1 DataLoader
("loader") or slices of a resident, shuffled index tensor that yields the same batches ("sliced"). Both arms
of a device run the same number of updates and must end with the same weights. Acquisition reuses the N1, T1
and L1 machinery unchanged: board checks, telemetry, idle anchors, recovery, gap, temperature and drift limits,
the T1 external load rule and the Pi clock helper at 1.5 GHz.

Usage, on the device:
  python3 -u run_d1.py pi --phase smoke          then   python3 -u run_d1.py pi --phase campaign
  python3 -u run_d1.py jetson --phase smoke      then   python3 -u run_d1.py jetson --phase campaign
"""
import argparse
from contextlib import nullcontext
import hashlib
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

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "t1_complete_task"))
import run as kit  # noqa: E402  (N1 acquisition machinery)
from campaign_io import archive_results, csv_write, json_read, json_write, run_lock  # noqa: E402
import t1_guard  # noqa: E402  (T1 amendments 2 and 4)

NS = 1_000_000_000
SEED = 261_209_400
BLOCKS = 8
ARMS = ("loader", "sliced")
DEVICES = {"jetson": ("cpu", "cuda"), "pi": ("cpu",)}
TARGET_LOOP_S = 6.0      # the faster arm of each device runs at least this long
MAX_REPEATS = 64
PILOT_REPEATS = 1
RECOVERED_ACCURACY = 0.9112745098039216   # T1 gate
ACCURACY_TOLERANCE = 0.005
MAX_WEIGHT_DIFF = 1e-6   # between the two arms of a device in the same block
SMOKE_IDLE = (20, 15)
INPUTS = HERE.parent / "t1_complete_task" / "inputs"
INPUT_HASH = {  # the T1 inputs, unchanged
    "features.npz": "b40697ed5674796c28a2dd82ff573499523209c031925af390cf1af5bc4310b4",
    "expected_predictions.npy": "cac6115606f9b4190177af3fc7032b3287ca55fab265efc576b23ff173d806f2",
    "tiny_mlp.pt": "a6a6223534b6f783906a7e8a7e7632f45491a715985c3100f1ca1f3e842b7301",
}
FROZEN = ("d1_worker.py", "run_d1.py", "analyze_d1.py", "PROTOCOL_D1.md")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_for(device):
    return [(d, arm) for d in DEVICES[device] for arm in ARMS]


def row_name(dev, arm):
    # "gpu_" marks rows whose work runs on the GPU, as in ../run.py: the CPU0 clock is recorded, not enforced.
    return f"{'gpu_' if dev == 'cuda' else ''}d1_{arm}_{dev}"


def env():
    return dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                OMP_DYNAMIC="FALSE", NVIDIA_TF32_OVERRIDE="0", NUMEXPR_NUM_THREADS="1")


def check_order(out, device):
    """Once per board, before the pilot: the sliced arm must reproduce the DataLoader's batch order."""
    path = out / "order_check.json"
    if path.exists() and json_read(path).get("order_matches"):
        return
    subprocess.run(["taskset", "-c", "0", sys.executable, str(HERE / "d1_worker.py"), "sliced", "cpu", "1",
                    str(INPUTS), str(path), "--check-order"], env=env(), check=True, timeout=600, cwd=out)
    rec = json_read(path)
    if not rec["order_matches"]:
        raise RuntimeError(f"The sliced arm does not reproduce the DataLoader order on this PyTorch ({rec}). "
                           "Stop: D1 cannot run on this installation without a protocol amendment.")
    print(f"Batch order check passed over {rec['epochs']} epochs on PyTorch {rec['torch']}.", flush=True)


def process(folder, dev, arm, repeats, label):
    folder = Path(folder).resolve()
    rid = f"{row_name(dev, arm)}_{label}"
    out = folder / f"{rid}.json"
    argv = ["taskset", "-c", "0", sys.executable, str(HERE / "d1_worker.py"), arm, dev, str(repeats),
            str(INPUTS), str(out)]
    with (folder / f"{rid}.log").open("w") as log:
        launch = time.monotonic_ns()
        done = subprocess.run(argv, env=env(), stdout=log, stderr=subprocess.STDOUT, timeout=3600, cwd=folder)
        exit_ns = time.monotonic_ns()
    if done.returncode:
        raise RuntimeError(f"{rid} exited {done.returncode}. See {folder / (rid + '.log')}")
    rec = json_read(out)
    if not launch < rec["loop_start_ns"] < rec["loop_end_ns"] < exit_ns:
        raise RuntimeError(f"{rid}: markers outside the process window")
    if not rec["finite"]:
        raise RuntimeError(f"{rid}: weights not finite")
    if rec["updates"] != 2800 * repeats:
        raise RuntimeError(f"{rid}: {rec['updates']} updates, expected {2800 * repeats}")
    if abs(rec["test_accuracy"] - RECOVERED_ACCURACY) > ACCURACY_TOLERANCE:
        raise RuntimeError(f"{rid}: quality gate failed, accuracy {rec['test_accuracy']:.4f}")
    loop_s = (rec["loop_end_ns"] - rec["loop_start_ns"]) / NS
    print(f"  {rid}: process {(exit_ns - launch) / NS:.2f} s, loop {loop_s:.2f} s, {rec['updates']} updates",
          flush=True)
    return dict(run_id=rid, row=row_name(dev, arm), device=dev, arm=arm, repeats=repeats, units=rec["updates"],
                launch_ns=launch, exit_ns=exit_ns, loop_start_ns=rec["loop_start_ns"], loop_end_ns=rec["loop_end_ns"],
                test_accuracy=rec["test_accuracy"], final_train_loss=rec["final_train_loss"],
                weights=str(out.with_suffix(".weights.npz")), torch=rec["torch"])


def same_weights(records):
    """The two arms of each device must end with the same weights. Returns the largest difference per device."""
    diffs = {}
    for dev in sorted({r["device"] for r in records}):
        w = {r["arm"]: np.load(r["weights"]) for r in records if r["device"] == dev}
        diff = max(float(np.abs(w["loader"][k] - w["sliced"][k]).max()) for k in w["loader"].files)
        if not diff <= MAX_WEIGHT_DIFF:
            raise RuntimeError(f"{dev}: the arms ended {diff:.3g} apart in weights, above {MAX_WEIGHT_DIFF}")
        diffs[dev] = diff
    return diffs


def pilot(out, board, device):
    """Freeze one repeat count per device: the faster arm's loop lasts at least TARGET_LOOP_S."""
    path = out / "pilot.json"
    if path.exists():
        return json_read(path)
    folder = out / "pilot"
    folder.mkdir(exist_ok=True)
    per_repeat, records = {}, []
    for dev, arm in rows_for(device):
        r = process(folder, dev, arm, PILOT_REPEATS, "pilot")
        records.append(r)
        per_repeat[f"{dev}_{arm}"] = (r["loop_end_ns"] - r["loop_start_ns"]) / NS / PILOT_REPEATS
    diffs = same_weights(records)
    counts = {dev: min(MAX_REPEATS, max(1, math.ceil(TARGET_LOOP_S / min(per_repeat[f"{dev}_{a}"] for a in ARMS))))
              for dev in DEVICES[device]}
    estimate = sum(per_repeat[f"{d}_{a}"] * counts[d] for d, a in rows_for(device))
    result = dict(seconds_per_repeat=per_repeat, counts=counts, target_loop_s=TARGET_LOOP_S,
                  estimated_loop_s_per_block=estimate, weight_diff_between_arms=diffs,
                  note="count is REPEATS of 2,800 updates, the same for both arms of a device")
    json_write(path, result)
    print(f"Pilot froze repeats {counts}. Loops take about {estimate / 60:.1f} min per block.", flush=True)
    return result


def block(board, folder, device, counts, b):
    schedule = rows_for(device)
    random.Random(SEED + b).shuffle(schedule)
    csv_write(folder / "schedule.csv", [dict(device=d, arm=a) for d, a in schedule])
    board.state(folder / "state_before.txt")
    raw = []
    with board.telemetry(folder):
        time.sleep(board.idle)
        pre_end = time.monotonic_ns()
        for i, (d, a) in enumerate(schedule, 1):
            time.sleep(board.recovery)
            raw.append(process(folder, d, a, counts[d], f"b{b:02d}_{i}"))
            csv_write(folder / "processes.csv", raw)
        time.sleep(board.recovery + board.idle)
        post_end = time.monotonic_ns()
        json_write(folder / "idle_windows.json", {"pre_end_ns": pre_end, "post_end_ns": post_end})
        time.sleep(max(.5, board.gap + .1))
    board.state(folder / "state_after.txt")
    diffs = same_weights(raw)
    samples = board.samples(folder / "telemetry.csv")
    task = [dict(run_id=r["run_id"], condition="gpu_proc_" + r["row"], start_ns=r["launch_ns"], end_ns=r["exit_ns"],
                 duration_s=(r["exit_ns"] - r["launch_ns"]) / NS) for r in raw]
    anchors = kit.integrate(samples, task, (pre_end, post_end), board)
    loop = [dict(run_id=r["run_id"], condition=r["row"], start_ns=r["loop_start_ns"], end_ns=r["loop_end_ns"],
                 duration_s=(r["loop_end_ns"] - r["loop_start_ns"]) / NS) for r in raw]
    kit.integrate(samples, loop, (pre_end, post_end), board)
    t1_guard.check(kit, folder, board.is_jet, task, (pre_end, post_end), board.tail)
    by_id = {t["run_id"]: t for t in task}
    loops = {t["run_id"]: t for t in loop}
    records = []
    for order, r in enumerate(raw, 1):
        t, lp = by_id[r["run_id"]], loops[r["run_id"]]
        records.append({**{k: v for k, v in r.items() if k != "weights"}, "block": b, "order": order,
                        "weight_diff_between_arms": diffs[r["device"]], "idle_W": t["idle_W"],
                        "process_s": t["duration_s"], "process_gross_J": t["gross_J"], "process_net_J": t["net_J"],
                        "loop_s": lp["duration_s"], "loop_gross_J": lp["gross_J"], "loop_net_J": lp["net_J"],
                        "max_temp_C": t["max_active_temp_C"], "loop_cpu0_in_tolerance": lp["cpu0_in_tolerance"]})
    json_write(folder / "quality.json", anchors)
    csv_write(folder / "trials.csv", records)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("device", choices=("jetson", "pi"))
    p.add_argument("--phase", choices=("smoke", "campaign"), required=True)
    p.add_argument("--project", type=Path)
    a = p.parse_args()
    out = (Path.home() / f"MLB_D1_{a.device}").resolve()
    out.mkdir(exist_ok=True)
    target = out.parent / f"MLB_D1_{a.device}_results.tar.gz"

    def interrupted(sig, _):
        raise KeyboardInterrupt(f"signal {sig}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    with run_lock(Path.home() / ".mlb_linpack_device"), run_lock(out):
        status = {"complete": False, "phase": a.phase}
        try:
            observed = {k: sha(INPUTS / k) for k in INPUT_HASH}
            if observed != INPUT_HASH:
                raise RuntimeError(f"D1 inputs differ from the T1 inputs: {observed}")
            board = kit.Board(SimpleNamespace(device=a.device, experiment="d1", project=a.project, operands=None), out)
            import torch
            if a.device == "jetson" and not torch.cuda.is_available():
                raise RuntimeError("PyTorch on the Jetson does not see CUDA. Use the Python of the T1 runs.")
            kit.freeze(out / "inputs.json", json.loads(json.dumps(dict(
                experiment="d1_dataloader", device=a.device, seed=SEED, blocks=BLOCKS, rows=rows_for(a.device),
                frozen={k: sha(HERE / k) for k in FROZEN}, inputs=INPUT_HASH, run_py_sha256=sha(HERE.parent / "run.py"),
                t1_guard_sha256=sha(HERE.parent / "t1_complete_task" / "t1_guard.py"),
                torch=torch.__version__, python=sys.version, rail_names=board.rail_names,
                quality_gate=dict(recovered_accuracy=RECOVERED_ACCURACY, tolerance=ACCURACY_TOLERANCE,
                                  max_weight_diff_between_arms=MAX_WEIGHT_DIFF),
                limits=dict(idle_s=board.idle, idle_tail_s=board.tail, recovery_s=board.recovery, gap_s=board.gap,
                            idle_drift_W=.10, max_Tj_C=60, CPU0_clock_MHz=board.clock,
                            CPU0_clock_rule=kit.CLOCK_RULE + "; applied to CPU loop windows",
                            external_load="T1 amendments 2 and 4")))))
            launches = json_read(out / "launches.json") if (out / "launches.json").exists() else []
            launches.append(dict(phase=a.phase, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
            json_write(out / "launches.json", launches)
            source = out / "source"
            source.mkdir(exist_ok=True)
            for f in [*HERE.glob("*.py"), *HERE.glob("*.md")]:
                shutil.copy2(f, source / f.name)
            with (out / "python_packages.txt").open("w") as log:
                subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"], timeout=60,
                               stdout=log, stderr=subprocess.STDOUT, check=False)
            check_order(out, a.device)
            with (nullcontext(None) if board.is_jet else kit.pi.clocks(out)) as clock:
                if clock is not None:
                    kit.pi.set_clock(clock, 1_500_000)
                # Discarded warm up at every launch, one process per row, so no scored process is the first of
                # its kind after a boot or a resume.
                warm = out / f"warmup_{time.strftime('%Y%m%dT%H%M%S')}"
                warm.mkdir()
                for d, arm in rows_for(a.device):
                    process(warm, d, arm, 1, "warmup")
                if a.phase == "smoke":
                    counts = pilot(out, board, a.device)["counts"]
                    board.idle, board.tail = SMOKE_IDLE
                    kit.attempt(out / "smoke", lambda f: block(board, f, a.device, counts, 0))
                else:
                    if not (out / "smoke" / "complete.json").exists():
                        raise RuntimeError(f"Run the smoke phase first: python3 -u run_d1.py {a.device} --phase smoke")
                    counts = json_read(out / "pilot.json")["counts"]
                    records = []
                    for b in range(1, BLOCKS + 1):
                        print(f"Block {b} of {BLOCKS}", flush=True)
                        records.extend(kit.attempt(out / f"block_{b:02d}", lambda f: block(board, f, a.device, counts, b)))
                    csv_write(out / "trials.csv", records)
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
