#!/usr/bin/env python3
"""L1: where does the classifier loop spend the energy the synthetic calibration missed? (PROTOCOL_L1.md)

Each scored process runs one rung of the loop ladder (l1_worker.py) at a count frozen by the smoke pilot.
Rungs are cumulative: the synthetic N1 loop, then the DataLoader, the module with biases, Adam and the per
batch .item() calls, ending at the T1 training loop. Inference adds the module, argmax and the indexed store.
Acquisition reuses the N1 and T1 machinery unchanged: board checks, telemetry, idle anchors, recovery, gap,
temperature and drift limits, the T1 external load rule and the Pi clock helper at 1.5 GHz.

Usage, on the device:
  python3 -u run_l1.py jetson --phase smoke      then   python3 -u run_l1.py jetson --phase campaign
  python3 -u run_l1.py pi --phase smoke          then   python3 -u run_l1.py pi --phase campaign
  python3 -u run_l1.py {jetson|pi} --phase profile     (operator profiles, no energy, after the campaign)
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "t1_complete_task"))
import run as kit  # noqa: E402  (N1 acquisition machinery)
from campaign_io import archive_results, csv_write, json_read, json_write, run_lock  # noqa: E402
import t1_guard  # noqa: E402  (T1 amendments 2 and 4)

NS = 1_000_000_000
SEED = 261_201_100
BLOCKS = 8
TRAIN = ("s0_synthetic", "s1_dataloader", "s2_module", "s3_adam", "s4_item")
INFER = ("i0_synthetic", "i1_module", "i2_argmax", "i3_indexed")
DEVICES = {"jetson": ("cpu", "cuda"), "pi": ("cpu",)}
TARGET_LOOP_S = 6.0          # the fastest rung of each device and mode runs at least this long
MAX_COUNT = {"train": 64, "infer": 1000}   # guard against a pilot that measured nothing
PILOT_COUNT = {"train": 1, "infer": 10}
RECOVERED_ACCURACY = 0.9112745098039216   # T1 gate
ACCURACY_TOLERANCE = 0.005
MIN_AGREEMENT = {"cpu": 1.0, "cuda": 0.999}
SMOKE_IDLE = (20, 15)
INPUTS = HERE.parent / "t1_complete_task" / "inputs"
INPUT_HASH = {  # the T1 inputs, unchanged
    "features.npz": "b40697ed5674796c28a2dd82ff573499523209c031925af390cf1af5bc4310b4",
    "expected_predictions.npy": "cac6115606f9b4190177af3fc7032b3287ca55fab265efc576b23ff173d806f2",
    "tiny_mlp.pt": "a6a6223534b6f783906a7e8a7e7632f45491a715985c3100f1ca1f3e842b7301",
}
FROZEN = ("l1_worker.py", "run_l1.py", "analyze_l1.py", "PROTOCOL_L1.md")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_for(device):
    return [(d, r) for d in DEVICES[device] for r in TRAIN + INFER]


def row_name(dev, rung):
    # "gpu_" marks rows whose work runs on the GPU, as in ../run.py: the CPU0 clock is recorded, not enforced.
    return f"{'gpu_' if dev == 'cuda' else ''}l1_{rung}_{dev}"


def process(folder, operands, dev, rung, count, label, profile=None):
    folder = Path(folder).resolve()
    rid = f"{row_name(dev, rung)}_{label}"
    out = folder / f"{rid}.json"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_DYNAMIC="FALSE", NVIDIA_TF32_OVERRIDE="0", NUMEXPR_NUM_THREADS="1")
    argv = ["taskset", "-c", "0", sys.executable, str(HERE / "l1_worker.py"), rung, dev, str(count),
            str(operands), str(INPUTS), str(out)]
    if profile:
        argv += ["--profile", str(profile)]
    with (folder / f"{rid}.log").open("w") as log:
        launch = time.monotonic_ns()
        done = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3600, cwd=folder)
        exit_ns = time.monotonic_ns()
    if done.returncode:
        raise RuntimeError(f"{rid} exited {done.returncode}. See {folder / (rid + '.log')}")
    rec = json_read(out)
    if not launch < rec["loop_start_ns"] < rec["loop_end_ns"] < exit_ns:
        raise RuntimeError(f"{rid}: markers outside the process window")
    if rung in TRAIN:
        units = rec["updates"]
        if not rec["valid"]:
            raise RuntimeError(f"{rid}: training check failed (finite {rec['finite']}, loss {rec['initial_loss']:.4f} "
                               f"to {rec['final_loss']:.4f})")
        if not profile:
            if units != 2800 * count:
                raise RuntimeError(f"{rid}: {units} updates, expected {2800 * count}")
            if rung in ("s3_adam", "s4_item") and abs(rec["test_accuracy"] - RECOVERED_ACCURACY) > ACCURACY_TOLERANCE:
                raise RuntimeError(f"{rid}: quality gate failed, accuracy {rec['test_accuracy']:.4f}")
    else:
        units = rec["inferences"]
        if units != 2040 * count:
            raise RuntimeError(f"{rid}: {units} inferences, expected {2040 * count}")
        if rung == "i0_synthetic" and not rec["valid"]:
            raise RuntimeError(f"{rid}: output error {rec['fp64_relative_error']:.2e} above 1e-5")
        if rung != "i0_synthetic" and rec["agreement_with_frozen"] < MIN_AGREEMENT[dev]:
            raise RuntimeError(f"{rid}: quality gate failed, agreement {rec['agreement_with_frozen']:.4f}")
    loop_s = (rec["loop_end_ns"] - rec["loop_start_ns"]) / NS
    print(f"  {rid}: process {(exit_ns - launch) / NS:.2f} s, loop {loop_s:.2f} s, {units} units", flush=True)
    return dict(run_id=rid, row=row_name(dev, rung), device=dev, rung=rung, mode="train" if rung in TRAIN else "infer",
                count=count, units=units, launch_ns=launch, exit_ns=exit_ns, loop_start_ns=rec["loop_start_ns"],
                loop_end_ns=rec["loop_end_ns"], test_accuracy=rec.get("test_accuracy", rec.get("accuracy")),
                agreement_with_frozen=rec.get("agreement_with_frozen"),
                max_abs_weight_diff_vs_frozen=rec.get("max_abs_weight_diff_vs_frozen"), torch=rec["torch"])


def pilot(out, board, device):
    """Freeze one count per device and mode: the fastest rung's loop lasts at least TARGET_LOOP_S."""
    path = out / "pilot.json"
    if path.exists():
        return json_read(path)
    folder = out / "pilot"
    folder.mkdir(exist_ok=True)
    per_unit = {}
    for dev, rung in rows_for(device):
        n = PILOT_COUNT["train" if rung in TRAIN else "infer"]
        r = process(folder, board.operands, dev, rung, n, "pilot")
        per_unit[f"{dev}_{rung}"] = (r["loop_end_ns"] - r["loop_start_ns"]) / NS / n
    counts = {}
    for dev in DEVICES[device]:
        for mode, rungs in (("train", TRAIN), ("infer", INFER)):
            fastest = min(per_unit[f"{dev}_{r}"] for r in rungs)
            counts[f"{dev}_{mode}"] = min(MAX_COUNT[mode], max(1, math.ceil(TARGET_LOOP_S / fastest)))
    estimate = sum(per_unit[f"{d}_{r}"] * counts[f"{d}_{'train' if r in TRAIN else 'infer'}"]
                   for d, r in rows_for(device))
    result = dict(seconds_per_unit_count=per_unit, counts=counts, target_loop_s=TARGET_LOOP_S,
                  estimated_loop_s_per_block=estimate,
                  note="count is REPEATS of 2,800 updates for training and PASSES of 2,040 windows for inference")
    json_write(path, result)
    print(f"Pilot froze counts {counts}. Loops take about {estimate / 60:.1f} min per block.", flush=True)
    return result


def block(board, folder, device, counts, b):
    schedule = rows_for(device)
    random.Random(SEED + b).shuffle(schedule)
    csv_write(folder / "schedule.csv", [dict(device=d, rung=r) for d, r in schedule])
    board.state(folder / "state_before.txt")
    raw = []
    with board.telemetry(folder):
        time.sleep(board.idle)
        pre_end = time.monotonic_ns()
        for i, (d, r) in enumerate(schedule, 1):
            time.sleep(board.recovery)
            n = counts[f"{d}_{'train' if r in TRAIN else 'infer'}"]
            raw.append(process(folder, board.operands, d, r, n, f"b{b:02d}_{i}"))
            csv_write(folder / "processes.csv", raw)
        time.sleep(board.recovery + board.idle)
        post_end = time.monotonic_ns()
        json_write(folder / "idle_windows.json", {"pre_end_ns": pre_end, "post_end_ns": post_end})
        time.sleep(max(.5, board.gap + .1))
    board.state(folder / "state_after.txt")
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
        records.append({**r, "block": b, "order": order, "idle_W": t["idle_W"],
                        "process_s": t["duration_s"], "process_gross_J": t["gross_J"], "process_net_J": t["net_J"],
                        "loop_s": lp["duration_s"], "loop_gross_J": lp["gross_J"], "loop_net_J": lp["net_J"],
                        "max_temp_C": t["max_active_temp_C"], "loop_cpu0_in_tolerance": lp["cpu0_in_tolerance"]})
    json_write(folder / "quality.json", anchors)
    csv_write(folder / "trials.csv", records)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("device", choices=("jetson", "pi"))
    p.add_argument("--phase", choices=("smoke", "campaign", "profile"), required=True)
    p.add_argument("--project", type=Path)
    a = p.parse_args()
    out = (Path.home() / f"MLB_L1_{a.device}").resolve()
    out.mkdir(exist_ok=True)
    target = out.parent / f"MLB_L1_{a.device}_results.tar.gz"

    def interrupted(sig, _):
        raise KeyboardInterrupt(f"signal {sig}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    with run_lock(Path.home() / ".mlb_linpack_device"), run_lock(out):
        status = {"complete": False, "phase": a.phase}
        try:
            observed = {k: sha(INPUTS / k) for k in INPUT_HASH}
            if observed != INPUT_HASH:
                raise RuntimeError(f"L1 inputs differ from the T1 inputs: {observed}")
            board = kit.Board(SimpleNamespace(device=a.device, experiment="l1", project=a.project, operands=None), out)
            import torch
            if a.device == "jetson" and not torch.cuda.is_available():
                raise RuntimeError("PyTorch on the Jetson does not see CUDA. Use the Python of the T1 runs.")
            kit.freeze(out / "inputs.json", json.loads(json.dumps(dict(
                experiment="l1_loop_ladder", device=a.device, seed=SEED, blocks=BLOCKS, rows=rows_for(a.device),
                frozen={k: sha(HERE / k) for k in FROZEN}, inputs=INPUT_HASH, run_py_sha256=sha(HERE.parent / "run.py"),
                t1_guard_sha256=sha(HERE.parent / "t1_complete_task" / "t1_guard.py"),
                torch=torch.__version__, python=sys.version, rail_names=board.rail_names,
                quality_gate=dict(recovered_accuracy=RECOVERED_ACCURACY, tolerance=ACCURACY_TOLERANCE,
                                  min_agreement=MIN_AGREEMENT, synthetic_inference_fp64_rel=1e-5),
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
            with (nullcontext(None) if board.is_jet else kit.pi.clocks(out)) as clock:
                if clock is not None:
                    kit.pi.set_clock(clock, 1_500_000)
                # Discarded warm up at every launch, one process per row, so no scored process is the first of
                # its kind after a boot or a resume.
                warm = out / f"warmup_{time.strftime('%Y%m%dT%H%M%S')}"
                warm.mkdir()
                for d, r in rows_for(a.device):
                    process(warm, board.operands, d, r, 1, "warmup")
                if a.phase == "profile":
                    folder = out / f"profile_{time.strftime('%Y%m%dT%H%M%S')}"
                    folder.mkdir()
                    for d, r in rows_for(a.device):
                        process(folder, board.operands, d, r, 1, "profile", profile=folder / "tables")
                elif a.phase == "smoke":
                    counts = pilot(out, board, a.device)["counts"]
                    board.idle, board.tail = SMOKE_IDLE
                    kit.attempt(out / "smoke", lambda f: block(board, f, a.device, counts, 0))
                else:
                    if not (out / "smoke" / "complete.json").exists():
                        raise RuntimeError(f"Run the smoke phase first: python3 -u run_l1.py {a.device} --phase smoke")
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
