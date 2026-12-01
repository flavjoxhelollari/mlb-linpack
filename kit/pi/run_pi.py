#!/usr/bin/env python3
"""Extend the matched Pi EXP006 campaign by five paired frequency blocks."""
import argparse
import json
import re
import signal
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import run_pi_matched as pi
from pmic_logger import parse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from campaign_io import archive_results, csv_write, json_read, json_write, rows, run_checkpoint, run_lock, stats

FREQUENCIES = pi.FREQUENCIES
FIRST_BLOCK = 4
LAST_BLOCK = 8
ARCHIVED_SHA = "c3db2526ff84a8cfb862bfb1600577e1cf0413514d22ce568ea247a68e16dc59"
RECOVERABLE = (RuntimeError, subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError)


def order(block):
    return FREQUENCIES if block % 2 else FREQUENCIES[::-1]


def collect_block(out, source, binary, operands, process, rails, block, smoke=False):
    from analyze_pi5 import integrate

    result = []
    for khz in order(block):
        folder = out / f"{khz//1000}MHz"
        folder.mkdir()
        json_write(folder / "policy.json", pi.set_clock(process, khz))
        json_write(folder / "throttle_before.json", pi.check_throttle())
        pi.acquire(folder, source, binary, operands, block, khz, smoke)
        json_write(folder / "throttle_after.json", pi.check_throttle())
        result.extend(pi.analyze(folder, block, khz, len(rails), (2, 4) if smoke else pi.TARGETS, integrate))
    return result


def summarize(out, new):
    historic = rows(HERE / "historical_pi_slopes.csv")
    assert len(historic) == 12 and len(new) == 20
    keys = ("net_uJ", "gross_uJ", "time_us", "common_net_uJ")
    for row in historic:
        row.update(block=int(row["block"]), frequency_kHz=int(row["frequency_kHz"]))
        for key in keys:
            row[key] = float(row[key])
    for block in range(FIRST_BLOCK, LAST_BLOCK + 1):
        for op in ("train", "infer"):
            pair = [r for r in new if (r["block"], r["operation"]) == (block, op)]
            assert len(pair) == 2
            ref = sum(r[key] for r in pair for key in ("pre_idle_W", "post_idle_W"))/4
            for r in pair:
                r.update(common_reference_W=ref, common_net_uJ=r["gross_uJ"]-ref*r["time_us"])
    combined = historic + new
    csv_write(out / "pi_new_slopes.csv", new)
    csv_write(out / "pi_all_slopes.csv", combined)
    summary = {}
    for label, records in (("original_three", historic), ("five_fresh", new), ("all_eight", combined)):
        b_ids = sorted({r["block"] for r in records})
        lookup = {(r["block"], r["frequency_kHz"], r["operation"]): r for r in records}
        entry = {}
        for op in ("train", "infer", "sum"):
            ops = ("train", "infer") if op == "sum" else (op,)
            entry[op] = {}
            for key in keys:
                by_freq = [[sum(lookup[b,f,o][key] for o in ops) for b in b_ids] for f in FREQUENCIES]
                entry[op][key] = {"1500_MHz": stats(by_freq[0]), "2400_MHz": stats(by_freq[1]),
                                  "1500_minus_2400": stats(a-b for a,b in zip(*by_freq))}
        summary[label] = entry
    json_write(out / "pi_summary.json", summary)
    print("Pi combined results:", json.dumps(summary["all_eight"]["sum"]), flush=True)


def prepare(out, project):
    source, operands = project / "src", project / "operands/canonical"
    model = Path("/proc/device-tree/model").read_text().strip("\0")
    if "Raspberry Pi 5" not in model:
        raise RuntimeError(f"Expected Raspberry Pi 5, found {model}")
    pi.check_hashes(source, pi.SOURCE_HASHES)
    pi.check_hashes(operands, pi.OPERAND_HASHES)
    pi.check_throttle()
    rails, _ = parse(pi.command(["vcgencmd","pmic_read_adc"]))
    historical = json_read(HERE / "historical_manifest.json")
    if sorted(rails) != historical["rail_names"]:
        raise RuntimeError("PMIC rail list differs from the original three blocks")
    binary = HERE / "e4_cpu_bench_pi5"
    if pi.sha(binary) != ARCHIVED_SHA:
        raise RuntimeError("Archived Pi executable hash differs from the original campaign")
    binary.chmod(0o755)
    linked = pi.command(["ldd", str(binary)])
    if "not found" in linked:
        raise RuntimeError(f"Pi executable is missing a runtime library:\n{linked}")
    linked = re.sub(r" \(0x[0-9a-fA-F]+\)", "", linked)
    copies = out / "source"
    copies.mkdir(exist_ok=True)
    for p in HERE.iterdir():
        if p.suffix in (".py",".csv",".json") or p == binary:
            shutil.copy2(p, copies / p.name)
    shutil.copy2(HERE.parent / "common/campaign_io.py", copies / "campaign_io.py")
    manifest = {"model": model, "targets_s": list(pi.TARGETS),
                "order": {str(b): list(order(b)) for b in range(FIRST_BLOCK,LAST_BLOCK+1)},
                "source_hashes": pi.SOURCE_HASHES, "operand_hashes": pi.OPERAND_HASHES,
                "binary_sha256": ARCHIVED_SHA, "rail_names": sorted(rails),
                "linked_libraries": linked,
                "boot_ids": [],
                "max_gap_s": 1, "min_fraction_active_clock_within_2pct": .95,
                "protocol_sha256": {p.name: pi.sha(p) for p in copies.iterdir() if p.suffix in (".py",".csv",".json")}}
    path = out / "manifest.json"
    if path.exists():
        previous = json_read(path)
        manifest["boot_ids"] = previous["boot_ids"]
        if previous != manifest:
            raise RuntimeError("Existing checkpoints belong to a different Pi protocol")
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if boot_id not in manifest["boot_ids"]:
        manifest["boot_ids"].append(boot_id)
    json_write(path, manifest)
    return source, operands, binary, rails


def interrupt(signum, _):
    raise KeyboardInterrupt(f"Received signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=Path.home()/"MLB_EXP006_CPU")
    parser.add_argument("--output",type=Path,default=Path.home()/"MLB_EXP006_One_Shot_pi_results")
    args = parser.parse_args()
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)
    out = args.output.resolve()
    with run_lock(out):
        status = {"complete": False}
        try:
            source, operands, binary, rails = prepare(out,args.project.resolve())
            measured = []
            with pi.clocks(out) as process:
                run_checkpoint(out / "smoke",
                               lambda attempt: collect_block(attempt,source,binary,operands,process,rails,4,True),
                               RECOVERABLE)
                for b in range(FIRST_BLOCK,LAST_BLOCK+1):
                    result = run_checkpoint(out/f"paired_{b:02d}",
                                lambda attempt: collect_block(attempt,source,binary,operands,process,rails,b),RECOVERABLE)
                    measured.extend(result["result"])
            summarize(out, measured)
            (out / "error.txt").unlink(missing_ok=True)
            status["complete"] = True
        except (Exception, KeyboardInterrupt) as error:
            (out / "error.txt").write_text(traceback.format_exc())
            status["error"] = str(error)
        finally:
            archive_results(out,out.parent/"MLB_EXP006_pi_latest.tar.gz",status)
        return 0 if status["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
