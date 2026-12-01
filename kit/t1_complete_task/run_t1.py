#!/usr/bin/env python3
"""T1: energy of the complete EXP006 task at its recovered quality (PROTOCOL_T1.md).

Each scored process is one complete task: training the 18-32-3 classifier on the EXP-2026-006
features and evaluating it on the held-out conditions, or classifying the 2,040 held-out windows
with the frozen checkpoint. Acquisition reuses the N1 machinery of ../run.py unchanged: the same
board checks, telemetry, idle anchors, recovery, gap, temperature and drift limits, and the Pi
clock helper at 1.5 GHz. Every process must reproduce the recovered quality.

Usage, on the device:
  python3 -u run_t1.py jetson --phase smoke      then   python3 -u run_t1.py jetson --phase campaign
  python3 -u run_t1.py pi --phase smoke          then   python3 -u run_t1.py pi --phase campaign
"""
import argparse
from contextlib import nullcontext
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
sys.path.insert(0, str(HERE.parent))
import run as kit  # noqa: E402  (N1 acquisition machinery)
from campaign_io import archive_results, csv_write, json_read, json_write, run_lock  # noqa: E402
import t1_guard  # noqa: E402  (amendment 2)

NS = 1_000_000_000
SEED = 261_118_000
BLOCKS = 8
# Amendment 2: blocks run in the new folder ~/MLB_T1_<board>_a2. Pi 7 and 8 failed the external load rule,
# Jetson 5 failed twice on idle drift and telemetry gap under outside load, Jetson 6 to 8 never ran.
# Amendment 3: an apt upgrade on the Jetson during the first campaign changed its userspace (libc6, systemd and
# others; kernel and L4T unchanged). All eight Jetson blocks rerun on the new state in ~/MLB_T1_jetson_a3.
RERUN_BLOCKS = {"pi": (7, 8), "jetson": (1, 2, 3, 4, 5, 6, 7, 8)}
# Amendment 4: a background load near 7% on cores 1 to 3 passed the 10% rule in a3 blocks 1 to 4 and raised CPU
# training energy. Idle tails now must stay at or below 3%. All eight Jetson blocks run again in ~/MLB_T1_jetson_a4.
FOLDER = {"pi": "MLB_T1_pi_a2", "jetson": "MLB_T1_jetson_a4"}
AMENDMENT = {"pi": 2, "jetson": 4}


def software():
    """Operating system state of the board, frozen with the inputs (amendment 3)."""
    import platform
    def read(path):
        try:
            return Path(path).read_text().splitlines()[0].strip()
        except OSError:
            return None
    def dpkg(*names):
        done = subprocess.run(["dpkg-query", "-W", "-f", "${Package} ${Version}\\n", *names],
                              capture_output=True, text=True, check=False)
        return sorted(x for x in done.stdout.splitlines() if x.strip())
    pretty = [x.split("=", 1)[1].strip('"') for x in Path("/etc/os-release").read_text().splitlines()
              if x.startswith("PRETTY_NAME=")]
    return dict(kernel=platform.release(), libc=" ".join(platform.libc_ver()), os=pretty[0] if pretty else None,
                l4t=read("/etc/nv_tegra_release"),
                packages=dpkg("libc6", "systemd", "nvidia-l4t-core", "nvidia-l4t-kernel", "nvidia-l4t-cuda",
                              "cuda-runtime-12-6", "libcudnn9-cuda-12", "raspberrypi-kernel", "linux-image-rpi-2712"))
TRAIN_PASSES = 1
ROWS = {  # (device, mode, passes); one process each per block, in a seeded random order
    "jetson": (("cpu", "train", 1), ("cuda", "train", 1),
               ("cpu", "infer", 1), ("cpu", "infer", 40), ("cpu", "infer", 80),
               ("cuda", "infer", 1), ("cuda", "infer", 40), ("cuda", "infer", 80)),
    "pi": (("cpu", "train", 1), ("cpu", "infer", 1), ("cpu", "infer", 100), ("cpu", "infer", 200)),
}
RECOVERED_ACCURACY = 0.9112745098039216   # frozen checkpoint, 1,859 of 2,040 held-out windows
ACCURACY_TOLERANCE = 0.005                # training processes: about 10 windows
MIN_AGREEMENT = {"cpu": 1.0, "cuda": 0.999}   # inference processes, against the frozen predictions
SMOKE_IDLE = (20, 15)                     # idle seconds and anchor tail for the unscored smoke block
INPUT_HASH = {
    "inputs/features.npz": "b40697ed5674796c28a2dd82ff573499523209c031925af390cf1af5bc4310b4",
    "inputs/expected_predictions.npy": "cac6115606f9b4190177af3fc7032b3287ca55fab265efc576b23ff173d806f2",
    "inputs/tiny_mlp.pt": "a6a6223534b6f783906a7e8a7e7632f45491a715985c3100f1ca1f3e842b7301",
    "inputs/build_exp006_classifier.py": "b20f3d2a6910f4a2a5084bc99247724aa741f8025fe322a9360e9d2a7469e640",
    "inputs/make_t1_inputs.py": "7ac72b83b5358e9c2eb140c57a3c6d864b29f8d74b1c50e2d7fe23560de0a590",
}
FROZEN_HASH = {  # frozen 2026-11-18 before any T1 data; amendment 1 before data; amendments 2 to 4 after campaigns
    "t1_worker.py": "1419cb9b6b15b6750d8b5097e0e7aedde0f698884b88205f10cbc640cbd5ce60",
    "t1_frozen_predictions.json": "f4ae00dfdcca5b71e7b850007f57abc88d3b232e9bf3f74850133b6271586e38",
    "analyze_t1.py": "01bbcbc8dc3f67b5df8b8a3108d64d2d4ae4dc95e7d7523db01f71cc4553326f",
    "PROTOCOL_T1.md": "6ecf56b6b8212fb42cf38c222b46aa6f81b1403bc8841bfba0f081fe9b8d65ea",
    "AMENDMENT_T1_2.md": "c505c14cfcc8503754b6e0ac36c9d4d047e9868674150f4c642ef546f51710a3",
    "AMENDMENT_T1_3.md": "7cb6607fccc3920c47a61601d76bb86cb411a1f38e53901acb0d0a3adac71f6f",
    "AMENDMENT_T1_4.md": "5d47905cd932a2e11c7d4f0006e9aabade6f10f40f630c76a31d3b8fad604dbd",
    "t1_guard.py": "f6addb4d8bb9049edb5a59c829be1db5a3cc64ff7384384042724a35489fc883",
    "merge_t1.py": "b96d1eb2c7cf9c319916d258bc89fb2f9886f78f405efb6042401c1c1d83ed92",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def row_name(device, mode, passes):
    # Names starting with "gpu_" mark rows whose work runs on the GPU, as in ../run.py.
    return f"{'gpu_' if device == 'cuda' else ''}t1_{mode}_{device}_P{passes}"


def process(folder, device, mode, passes, label):
    rid = f"{row_name(device, mode, passes)}_{label}"
    out = folder / f"{rid}.json"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_DYNAMIC="FALSE", NVIDIA_TF32_OVERRIDE="0", NUMEXPR_NUM_THREADS="1")
    # No -I: PyTorch is installed in the user site on both boards (~/.local), which -I would hide.
    argv = ["taskset", "-c", "0", sys.executable, str(HERE / "t1_worker.py"), mode, device, str(passes),
            str(HERE / "inputs"), str(out)]
    with (folder / f"{rid}.log").open("w") as log:
        launch = time.monotonic_ns()
        done = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800, cwd=folder)
        exit_ns = time.monotonic_ns()
    if done.returncode:
        raise RuntimeError(f"{rid} exited {done.returncode}. See {folder / (rid + '.log')}")
    rec = json_read(out)
    if not launch < rec["loop_start_ns"] < rec["loop_end_ns"] < exit_ns:
        raise RuntimeError(f"{rid}: markers outside the process window")
    if mode == "train":
        if rec["updates"] != 2800 or abs(rec["accuracy"] - RECOVERED_ACCURACY) > ACCURACY_TOLERANCE:
            raise RuntimeError(f"{rid}: quality gate failed, accuracy {rec['accuracy']:.4f}, updates {rec['updates']}")
    elif rec["agreement_with_frozen"] < MIN_AGREEMENT[device] or rec["inferences"] != 2040 * passes:
        raise RuntimeError(f"{rid}: quality gate failed, agreement {rec['agreement_with_frozen']:.4f}")
    print(f"  {rid}: process {(exit_ns - launch) / NS:.2f} s, loop {(rec['loop_end_ns'] - rec['loop_start_ns']) / NS:.2f} s,"
          f" accuracy {rec['accuracy']:.4f}", flush=True)
    return dict(run_id=rid, row=row_name(device, mode, passes), device=device, mode=mode, passes=passes,
                launch_ns=launch, exit_ns=exit_ns, loop_start_ns=rec["loop_start_ns"], loop_end_ns=rec["loop_end_ns"],
                accuracy=rec["accuracy"], macro_f1=rec["macro_f1"], agreement_with_frozen=rec["agreement_with_frozen"],
                max_abs_weight_diff_vs_frozen=rec.get("max_abs_weight_diff_vs_frozen"), torch=rec["torch"],
                torch_path=rec["torch_path"], **{f"correct_{k}": v for k, v in rec["correct_by_condition"].items()})


def block(board, folder, device_rows, b):
    schedule = list(device_rows)
    random.Random(SEED + b).shuffle(schedule)
    csv_write(folder / "schedule.csv", [dict(device=d, mode=m, passes=p) for d, m, p in schedule])
    board.state(folder / "state_before.txt")
    raw = []
    with board.telemetry(folder):
        time.sleep(board.idle)
        pre_end = time.monotonic_ns()
        for i, (d, m, p) in enumerate(schedule, 1):
            time.sleep(board.recovery)
            raw.append(process(folder, d, m, p, f"b{b:02d}_{i}"))
            csv_write(folder / "processes.csv", raw)
        time.sleep(board.recovery + board.idle)
        post_end = time.monotonic_ns()
        json_write(folder / "idle_windows.json", {"pre_end_ns": pre_end, "post_end_ns": post_end})
        time.sleep(max(.5, board.gap + .1))
    board.state(folder / "state_after.txt")
    samples = board.samples(folder / "telemetry.csv")
    # Process windows: launch to exit. The CPU0 clock rule of run.py applies to the measured loops,
    # so process windows are integrated under a "gpu_" name, which records the clock without enforcing it.
    task = [dict(run_id=r["run_id"], condition="gpu_task_" + r["row"], start_ns=r["launch_ns"], end_ns=r["exit_ns"],
                 duration_s=(r["exit_ns"] - r["launch_ns"]) / NS) for r in raw]
    anchors = kit.integrate(samples, task, (pre_end, post_end), board)
    timed = [r for r in raw if r["mode"] == "train" or r["passes"] > 1]
    loop = [dict(run_id=r["run_id"], condition=r["row"], start_ns=r["loop_start_ns"], end_ns=r["loop_end_ns"],
                 duration_s=(r["loop_end_ns"] - r["loop_start_ns"]) / NS) for r in timed]
    kit.integrate(samples, loop, (pre_end, post_end), board)
    t1_guard.check(kit, folder, board.is_jet, task, (pre_end, post_end), board.tail)
    by_id = {t["run_id"]: t for t in task}
    loops = {t["run_id"]: t for t in loop}
    records = []
    for order, r in enumerate(raw, 1):
        t, lp = by_id[r["run_id"]], loops.get(r["run_id"])
        records.append({**r, "block": b, "order": order, "idle_W": t["idle_W"],
                        "task_s": t["duration_s"], "task_gross_J": t["gross_J"], "task_net_J": t["net_J"],
                        "task_max_temp_C": t["max_active_temp_C"], "task_cpu0_in_tolerance": t["cpu0_in_tolerance"],
                        "loop_s": lp["duration_s"] if lp else None, "loop_gross_J": lp["gross_J"] if lp else None,
                        "loop_net_J": lp["net_J"] if lp else None,
                        "loop_cpu0_in_tolerance": lp["cpu0_in_tolerance"] if lp else None})
    json_write(folder / "quality.json", anchors)
    csv_write(folder / "trials.csv", records)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("device", choices=("jetson", "pi"))
    p.add_argument("--phase", choices=("smoke", "campaign"), required=True)
    p.add_argument("--project", type=Path)
    a = p.parse_args()
    out = (Path.home() / FOLDER[a.device]).resolve()
    target = out.parent / (out.name + "_results.tar.gz")

    def interrupted(sig, _):
        raise KeyboardInterrupt(f"signal {sig}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    with run_lock(Path.home() / ".mlb_linpack_device"), run_lock(out):
        status = {"complete": False, "phase": a.phase}
        try:
            observed = {k: sha(HERE / k) for k in INPUT_HASH}
            if observed != INPUT_HASH:
                raise RuntimeError(f"T1 inputs differ from the frozen inputs: {observed}")
            if {k: sha(HERE / k) for k in FROZEN_HASH} != FROZEN_HASH:
                raise RuntimeError("T1 worker, forecasts, analysis or protocol differ from the frozen versions.")
            board = kit.Board(SimpleNamespace(device=a.device, experiment="t1", project=a.project, operands=None), out)
            import torch
            if a.device == "jetson" and not torch.cuda.is_available():
                raise RuntimeError("PyTorch on the Jetson does not see CUDA. Use the Python of the N1 framework campaigns.")
            kit.freeze(out / "inputs.json", json.loads(json.dumps(dict(
                experiment="t1", amendment=AMENDMENT[a.device], device=a.device, seed=SEED, blocks=RERUN_BLOCKS[a.device],
                rows=ROWS[a.device], software=software(),
                inputs=INPUT_HASH, frozen=FROZEN_HASH, run_t1_sha256=sha(__file__), run_py_sha256=sha(HERE.parent / "run.py"),
                torch=torch.__version__, python=sys.version, rail_names=board.rail_names, archived_inputs=board.archives,
                quality_gate=dict(recovered_accuracy=RECOVERED_ACCURACY, tolerance=ACCURACY_TOLERANCE,
                                  min_agreement=MIN_AGREEMENT),
                limits=dict(idle_s=board.idle, idle_tail_s=board.tail, recovery_s=board.recovery, gap_s=board.gap,
                            idle_drift_W=.10, max_Tj_C=60, CPU0_clock_MHz=board.clock,
                            CPU0_clock_rule=kit.CLOCK_RULE + "; applied to measured loops, recorded for process windows",
                            external_load=dict(pi="PROTOCOL_B1.md amendment 2 core rail rule",
                                               jetson_other_cores_max_pct=t1_guard.JETSON_OTHER_CORES_MAX_PCT))))))
            launches = json_read(out / "launches.json") if (out / "launches.json").exists() else []
            launches.append(dict(phase=a.phase, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
            json_write(out / "launches.json", launches)
            source = out / "source"
            source.mkdir(exist_ok=True)
            for f in [*HERE.glob("*.py"), *HERE.glob("*.json"), *HERE.glob("*.md"), HERE.parent / "run.py"]:
                shutil.copy2(f, source / f.name)
            with (out / "python_packages.txt").open("w") as log:
                subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"], timeout=60,
                               stdout=log, stderr=subprocess.STDOUT, check=False)
            with (nullcontext(None) if board.is_jet else kit.pi.clocks(out)) as clock:
                if clock is not None:
                    kit.pi.set_clock(clock, 1_500_000)
                # Discarded warm up, every launch: one process of each row type, so no scored process is the
                # first of its kind after a boot or a resume (X1 found a cold first GPU process).
                warm = out / f"warmup_{time.strftime('%Y%m%dT%H%M%S')}"
                warm.mkdir()
                for d, m, _ in dict.fromkeys((d, m, 1) for d, m, _ in ROWS[a.device]):
                    process(warm, d, m, 1, "warmup")
                if a.phase == "smoke":
                    board.idle, board.tail = SMOKE_IDLE
                    kit.attempt(out / "smoke", lambda f: block(board, f, ROWS[a.device], 0))
                else:
                    if not (out / "smoke" / "complete.json").exists():
                        raise RuntimeError("Run the smoke phase first: python3 -u run_t1.py "
                                           f"{a.device} --phase smoke")
                    records = []
                    for b in RERUN_BLOCKS[a.device]:
                        print(f"Block {b} (amendment {AMENDMENT[a.device]} blocks {RERUN_BLOCKS[a.device]})", flush=True)
                        records.extend(kit.attempt(out / f"block_{b:02d}", lambda f: block(board, f, ROWS[a.device], b)))
                    csv_write(out / "trials.csv", records)   # merged with the accepted first-folder blocks by merge_t1.py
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
