"""External load rule of T1 amendment 2 (AMENDMENT_T1_2.md).

All T1 work runs pinned to CPU core 0, so load on the other cores, or core rail power above what the
block's own processes draw, comes from outside the test.
  Pi 5     the core rail rule of PROTOCOL_B1.md amendment 2, unchanged (run.core_guard): each idle
           tail at most 0.60 W, and each process within 0.15 W of the block median.
  Jetson   mean utilization of cores 1 to 3 from tegrastats at most 10% in each idle tail and process
           window, and at most 3% in at least one of the two idle tails (amendment 4: a steady background
           load raises both).
check() writes external_load.json in the block folder and raises RuntimeError on a violation.
"""
import json
import re
from pathlib import Path
from statistics import mean

JETSON_OTHER_CORES_MAX_PCT = 10.0        # each process window
JETSON_IDLE_OTHER_CORES_MAX_PCT = 3.0    # amendment 4: a steady background shows in both idle tails
NS = 1_000_000_000


def jetson_other_cores(folder):
    """[(mono_ns, mean utilization of cores 1-3)] from the tegrastats lines of telemetry.csv."""
    out = []
    for line in (Path(folder) / "telemetry.csv").read_text().splitlines()[1:]:
        _, mono, rest = line.split(",", 2)
        cpu = re.search(r"CPU \[([^\]]*)\]", rest)
        if cpu:
            cores = cpu.group(1).split(",")[1:4]
            out.append((int(mono), mean(int(c.split("%")[0]) if "%" in c else 0 for c in cores)))
    return out


def check(kit, folder, is_jetson, windows, anchors, tail_s):
    """windows: [{run_id, start_ns, end_ns}] process windows; anchors: (pre_end_ns, post_end_ns)."""
    folder = Path(folder)
    if not is_jetson:
        try:
            kit.core_guard(folder, windows, anchors, tail_s)
        finally:
            report = folder / "core_guard.json"
            if report.exists():
                (folder / "external_load.json").write_text(report.read_text())
        return
    samples = jetson_other_cores(folder)

    def window(start, end):
        values = [u for t, u in samples if start <= t <= end]
        if len(values) < 8:
            raise RuntimeError(f"Insufficient tegrastats samples in [{start}, {end}]")
        return mean(values)
    idle = [window(end - tail_s * NS, end) for end in anchors]
    per_process = {w["run_id"]: window(w["start_ns"], w["end_ns"]) for w in windows}
    report = dict(idle_other_cores_pct=idle, process_other_cores_pct=per_process,
                  limit_pct=JETSON_OTHER_CORES_MAX_PCT, idle_limit_pct=JETSON_IDLE_OTHER_CORES_MAX_PCT)
    (folder / "external_load.json").write_text(json.dumps(report, indent=1))
    if min(idle) > JETSON_IDLE_OTHER_CORES_MAX_PCT:
        raise RuntimeError(f"Both idle tails show cores 1-3 above {JETSON_IDLE_OTHER_CORES_MAX_PCT}% "
                           f"({idle[0]:.1f}%, {idle[1]:.1f}%): steady background load from outside the test")
    worst = max([*idle, *per_process.values()])
    if worst > JETSON_OTHER_CORES_MAX_PCT:
        raise RuntimeError(f"Cores 1-3 at {worst:.1f}% exceed {JETSON_OTHER_CORES_MAX_PCT}%: load from outside the test")
