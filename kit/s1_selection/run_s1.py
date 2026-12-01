#!/usr/bin/env python3
"""S1 calibration: can an energy forecast choose a different implementation than a fixed or timing rule?

Jetson Orin NX at 10 W. Each scored process is one deployment of YOLO11n on Q COCO val images (s1_worker.py)
by one of three candidates: PyTorch CPU on 1 thread, on 4 threads (the bench ONNX graph as TorchScript,
amendment 1), or the TensorRT FP32 engine.
This phase measures the candidates at Q in {1, 8, 64} on calibration images only and then runs the frozen
design check (analyze_s1.py): which candidate each rule picks at each validation Q, from calibration data
alone. Validation is a separate, later protocol. Acquisition reuses ../run.py (board checks, telemetry, idle
anchors, recovery, gap, temperature, drift) and the external load rule of T1 amendment 4.

Usage, on the Jetson, after make_torchscript.py:  python3 -u run_s1.py --phase smoke    then    python3 -u run_s1.py --phase calibrate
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
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "t1_complete_task"))
import run as kit  # noqa: E402
from campaign_io import archive_results, csv_write, json_read, json_write, run_lock  # noqa: E402
import t1_guard  # noqa: E402
import analyze_s1  # noqa: E402

NS = 1_000_000_000
SEED = 261_118_100
BLOCKS = 4
CANDIDATES = ("cpu1", "cpu4", "gpu")
Q_CAL = (1, 8, 64)
CAL_FIRST = 0            # calibration images: 0 to 99 of the 500
VAL_FIRST, VAL_N = 244, 256   # validation images: 244 to 499, never run in this phase except by the reference
CORES = {"cpu1": "0", "cpu4": "0-3", "gpu": "0", "reference": "0-3"}
MIN_AGREEMENT = {"cpu1": 0.99, "cpu4": 0.99, "gpu": 0.98}
SMOKE_IDLE = (20, 15)
REF_MIN_PER_IMAGE = 2   # amendment 2
BENCH = Path.home() / "bench"
ASSETS = {"onnx": BENCH / "onnx" / "yolo11n_b1.onnx", "engine": BENCH / "engines" / "yolo11n_fp32_b1.engine",
          "images_u8": BENCH / "acc" / "coco_val_640.u8", "meta": BENCH / "acc" / "coco_val_meta.json",
          # amendment 1: the CPU candidates run the ONNX graph as TorchScript, made by make_torchscript.py
          "torchscript": Path.home() / "s1_assets" / "yolo11n_b1_torchscript.pt",
          "torchscript_record": Path.home() / "s1_assets" / "yolo11n_b1_torchscript.json"}
ASSETS_JSON = None   # set in main: the asset paths file the workers read
FROZEN_HASH = {  # frozen 2026-11-18, before any S1 data; amendments 1 and 2 added the last three
    "s1_worker.py": "378b663335cbc518e250587e140353af03bcef9e95e63630605b4edbd892bd11",
    "yolo_post.py": "6bafd79fff636895e864c813ce92454260310d7e04151202865d9ce526af591a",
    "analyze_s1.py": "dd8f9b070e2b0d07b2106fd94ad7f64f537cfe71db4d6b42f4bd2d089661986b",
    "PROTOCOL_S1_CALIBRATION.md": "633db9b897e446c9185c3417b3d91477f4435e70fab9ffa325aabf2a5a020668",
    "AMENDMENT_S1_1.md": "8e421e77d5a679cba1e4d22bb35b003d80b8f2686c9cdd6ec542b24c3247d46c",
    "AMENDMENT_S1_2.md": "55d0076256ea22a7e94a23be981feecfe1162cdba1dbf0f6af51512d49de6c03",
    "make_torchscript.py": "338629e023bc250eb45931e2c045ef04f7064b76f6b6d73ae5c8168fd79ad76f",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def row_name(cand, q):
    return f"{'gpu_' if cand == 'gpu' else ''}s1_{cand}_Q{q}"


def worker(folder, cand, q, first, label, reference=None):
    rid = f"{row_name(cand, q)}_{label}"
    out = folder / f"{rid}.json"
    env = dict(os.environ, OMP_NUM_THREADS="1" if cand == "cpu1" else "4", OPENBLAS_NUM_THREADS="1")
    env.pop("NVIDIA_TF32_OVERRIDE", None)   # amendment 2: TensorRT refuses an engine built without it
    argv = ["taskset", "-c", CORES[cand], sys.executable, str(HERE / "s1_worker.py"), cand, str(q), str(first),
            str(ASSETS_JSON), str(out)]
    if reference:
        argv.append(str(reference))
    with (folder / f"{rid}.log").open("w") as log:
        launch = time.monotonic_ns()
        done = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3600, cwd=HERE)
        exit_ns = time.monotonic_ns()
    if done.returncode:
        raise RuntimeError(f"{rid} exited {done.returncode}. See {folder / (rid + '.log')}")
    rec = json_read(out)
    if not launch < rec["loop_start_ns"] <= rec["loop_end_ns"] < exit_ns:
        raise RuntimeError(f"{rid}: markers outside the process window")
    if cand != "reference" and rec["agreement"] < MIN_AGREEMENT[cand]:
        raise RuntimeError(f"{rid}: quality gate failed, agreement {rec['agreement']:.4f} with the reference")
    print(f"  {rid}: process {(exit_ns - launch) / NS:.2f} s, loop {(rec['loop_end_ns'] - rec['loop_start_ns']) / NS:.2f} s,"
          f" {rec['detections']} detections" + (f", agreement {rec['agreement']:.4f}" if "agreement" in rec else ""), flush=True)
    return dict(run_id=rid, row=row_name(cand, q), candidate=cand, q=q, first=first, launch_ns=launch, exit_ns=exit_ns,
                ready_ns=rec["ready_ns"], loop_start_ns=rec["loop_start_ns"], loop_end_ns=rec["loop_end_ns"],
                detections=rec["detections"], agreement=rec.get("agreement")), rec


def load_guard(folder, raw, anchors, tail):
    """T1 amendment 4 rule. cpu4 processes use cores 1 to 3 by design, so only cpu1 and gpu process windows
    are checked for load on those cores; the idle rules apply to every block."""
    samples = t1_guard.jetson_other_cores(folder)

    def window(start, end):
        v = [u for t, u in samples if start <= t <= end]
        if len(v) < 8:
            raise RuntimeError(f"Insufficient tegrastats samples in [{start}, {end}]")
        return sum(v) / len(v)
    idle = [window(e - tail * NS, e) for e in anchors]
    procs = {r["run_id"]: window(r["launch_ns"], r["exit_ns"]) for r in raw if r["candidate"] != "cpu4"}
    json_write(folder / "external_load.json", dict(idle_other_cores_pct=idle, process_other_cores_pct=procs,
                                                   limit_pct=t1_guard.JETSON_OTHER_CORES_MAX_PCT,
                                                   idle_limit_pct=t1_guard.JETSON_IDLE_OTHER_CORES_MAX_PCT))
    if min(idle) > t1_guard.JETSON_IDLE_OTHER_CORES_MAX_PCT:
        raise RuntimeError(f"Both idle tails show cores 1-3 above 3% ({idle[0]:.1f}%, {idle[1]:.1f}%)")
    worst = max([*idle, *procs.values()])
    if worst > t1_guard.JETSON_OTHER_CORES_MAX_PCT:
        raise RuntimeError(f"Cores 1-3 at {worst:.1f}% exceed 10%: load from outside the test")


def block(board, folder, b, reference):
    schedule = [(c, q) for c in CANDIDATES for q in Q_CAL]
    random.Random(SEED + b).shuffle(schedule)
    csv_write(folder / "schedule.csv", [dict(candidate=c, q=q) for c, q in schedule])
    board.state(folder / "state_before.txt")
    raw = []
    with board.telemetry(folder):
        time.sleep(board.idle)
        pre_end = time.monotonic_ns()
        for i, (c, q) in enumerate(schedule, 1):
            time.sleep(board.recovery)
            raw.append(worker(folder, c, q, CAL_FIRST, f"b{b:02d}_{i}", reference)[0])
            csv_write(folder / "processes.csv", raw)
        time.sleep(board.recovery + board.idle)
        post_end = time.monotonic_ns()
        json_write(folder / "idle_windows.json", {"pre_end_ns": pre_end, "post_end_ns": post_end})
        time.sleep(max(.5, board.gap + .1))
    board.state(folder / "state_after.txt")
    samples = board.samples(folder / "telemetry.csv")
    windows = [dict(run_id=r["run_id"], condition="gpu_task_" + r["row"], start_ns=r["launch_ns"], end_ns=r["exit_ns"],
                    duration_s=(r["exit_ns"] - r["launch_ns"]) / NS) for r in raw]
    anchors = kit.integrate(samples, windows, (pre_end, post_end), board)
    load_guard(folder, raw, (pre_end, post_end), board.tail)
    by_id = {w["run_id"]: w for w in windows}
    records = [{**r, "block": b, "order": i, "idle_W": by_id[r["run_id"]]["idle_W"], "task_s": by_id[r["run_id"]]["duration_s"],
                "task_gross_J": by_id[r["run_id"]]["gross_J"], "task_net_J": by_id[r["run_id"]]["net_J"],
                "task_max_temp_C": by_id[r["run_id"]]["max_active_temp_C"]} for i, r in enumerate(raw, 1)]
    json_write(folder / "quality.json", anchors)
    csv_write(folder / "trials.csv", records)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("smoke", "calibrate"), required=True)
    a = p.parse_args()
    out = (Path.home() / "MLB_S1_jetson_calibration").resolve()
    target = out.parent / (out.name + "_results.tar.gz")

    def interrupted(sig, _):
        raise KeyboardInterrupt(f"signal {sig}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    with run_lock(Path.home() / ".mlb_linpack_device"), run_lock(out):
        status = {"complete": False, "phase": a.phase}
        try:
            if {k: sha(HERE / k) for k in FROZEN_HASH} != FROZEN_HASH:
                raise RuntimeError("S1 worker, postprocessing, analysis, protocol, amendment or converter differ from the frozen versions.")
            missing = [str(v) for v in ASSETS.values() if not v.exists()]
            if missing:
                raise RuntimeError(f"Missing bench assets: {missing}. For the TorchScript file run make_torchscript.py first.")
            conversion = json_read(ASSETS["torchscript_record"])
            if (conversion["torchscript_sha256"] != sha(ASSETS["torchscript"]) or conversion["onnx_sha256"] != sha(ASSETS["onnx"])
                    or conversion["engine_sha256"] != sha(ASSETS["engine"]) or conversion["agreement_trt_vs_torchscript"] < .98):
                raise RuntimeError("The TorchScript file does not match its conversion record, the ONNX file or the engine.")
            board = kit.Board(SimpleNamespace(device="jetson", experiment="s1", project=None, operands=None), out)
            import importlib
            versions = {m: importlib.import_module(m).__version__ for m in ("numpy", "tensorrt", "torch")}
            sys.path.insert(0, str(HERE.parent / "t1_complete_task"))
            import run_t1
            kit.freeze(out / "inputs.json", json.loads(json.dumps(dict(
                experiment="s1_calibration", seed=SEED, blocks=BLOCKS, candidates=CANDIDATES, q_calibration=Q_CAL,
                calibration_images=[CAL_FIRST, CAL_FIRST + max(Q_CAL)], validation_images=[VAL_FIRST, VAL_FIRST + VAL_N],
                cores=CORES, min_agreement=MIN_AGREEMENT, frozen=FROZEN_HASH, run_s1_sha256=sha(__file__),
                assets={k: dict(path=str(v), sha256=sha(v)) for k, v in ASSETS.items()}, versions=versions,
                software=run_t1.software(), rail_names=board.rail_names,
                limits=dict(idle_s=board.idle, idle_tail_s=board.tail, recovery_s=board.recovery, gap_s=board.gap,
                            idle_drift_W=.10, max_Tj_C=60, external_load="T1 amendment 4; cpu4 processes exempt from the process rule")))))
            launches = json_read(out / "launches.json") if (out / "launches.json").exists() else []
            launches.append(dict(phase=a.phase, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
            json_write(out / "launches.json", launches)
            source = out / "source"
            source.mkdir(exist_ok=True)
            for f in [*HERE.glob("*.py"), *HERE.glob("*.md")]:
                shutil.copy2(f, source / f.name)
            global ASSETS_JSON
            ASSETS_JSON = out / "assets.json"
            json_write(ASSETS_JSON, {k: str(v) for k, v in ASSETS.items()})
            # Reference detections, once: cpu4 on the calibration and validation images, unscored.
            reference = out / "reference_detections.json"
            if not reference.exists():
                setup = out / "setup"
                setup.mkdir(exist_ok=True)
                dets = []
                for first, n in ((CAL_FIRST, 100), (VAL_FIRST, VAL_N)):
                    got = worker(setup, "reference", n, first, f"ref{first}")[1]["detections_list"]
                    if len(got) < REF_MIN_PER_IMAGE * n:   # amendment 2
                        raise RuntimeError(f"Reference found {len(got)} objects in {n} images, fewer than"
                                           f" {REF_MIN_PER_IMAGE} per image: the images are not read as photographs")
                    dets += got
                tmp = reference.with_suffix(".tmp")
                tmp.write_text(json.dumps(dets))
                tmp.replace(reference)
            json_write(out / "reference_sha256.json", {"sha256": sha(reference)})
            warm = out / f"warmup_{time.strftime('%Y%m%dT%H%M%S')}"
            warm.mkdir()
            for c in CANDIDATES:
                worker(warm, c, 1, CAL_FIRST, "warmup", reference)
            if a.phase == "smoke":
                board.idle, board.tail = SMOKE_IDLE
                kit.attempt(out / "smoke", lambda f: block(board, f, 0, reference))
            else:
                if not (out / "smoke" / "complete.json").exists():
                    raise RuntimeError("Run the smoke phase first: python3 -u run_s1.py --phase smoke")
                records = []
                for b in range(1, BLOCKS + 1):
                    print(f"Block {b} of {BLOCKS}", flush=True)
                    records.extend(kit.attempt(out / f"block_{b:02d}", lambda f: block(board, f, b, reference)))
                csv_write(out / "trials.csv", records)
                analyze_s1.run(out / "trials.csv", out / "design_check.json")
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
