#!/usr/bin/env python3
"""L1 analysis (PROTOCOL_L1.md). Frozen with the protocol at the first launch.

Usage: python3 analyze_l1.py RESULTS_DIR [RESULTS_DIR ...] [--out OUT_DIR]
Each RESULTS_DIR is an extracted MLB_L1_<board>_results folder holding trials.csv (and, after the profile
phase, profile_*/tables). Writes l1_summary.json, l1_rungs.csv, l1_steps.csv and l1_profile.csv.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from campaign_io import T95  # noqa: E402

TRAIN = ("s0_synthetic", "s1_dataloader", "s2_module", "s3_adam", "s4_item")
INFER = ("i0_synthetic", "i1_module", "i2_argmax", "i3_indexed")
N1 = json.loads((HERE.parent / "t1_complete_task" / "t1_frozen_predictions.json").read_text())["full_model_uJ"]
SCALE = (0.5, 2.0)


def interval(values):
    n = len(values)
    m = mean(values)
    if n < 2:
        return m, None, None
    h = T95[n] * stdev(values) / math.sqrt(n)
    return m, m - h, m + h


def geo(ratios):
    if any(r <= 0 for r in ratios):
        return None, None, None
    m, lo, hi = interval([math.log(r) for r in ratios])
    return math.exp(m), (math.exp(lo) if lo is not None else None), (math.exp(hi) if hi is not None else None)


def load(folder):
    path = Path(folder) / "trials.csv"
    board = "jetson" if "jetson" in Path(folder).name else "pi"
    out = []
    for r in csv.DictReader(path.open(newline="")):
        units = int(r["units"])
        out.append(dict(board=board, device=r["device"], rung=r["rung"], mode=r["mode"], block=int(r["block"]),
                        net_uJ=float(r["loop_net_J"]) / units * 1e6, gross_uJ=float(r["loop_gross_J"]) / units * 1e6,
                        time_us=float(r["loop_s"]) / units * 1e6,
                        power_W=float(r["loop_gross_J"]) / float(r["loop_s"]),
                        process_net_J=float(r["process_net_J"]), units=units))
    return out


def profile_rows(folder):
    """Top level categories from the operator tables of the profile phase, in ms per 1,000 units."""
    out = []
    for tables in sorted(Path(folder).glob("profile_*/tables")):
        for f in sorted(tables.glob("*_ops.json")):
            rung, dev = f.name[:-len("_ops.json")].rsplit("_", 1)
            ops = json.loads(f.read_text())
            log = next(Path(tables).parent.glob(f"*l1_{rung}_{dev}_profile.json"), None)
            rec = json.loads(log.read_text()) if log else {}
            wall_us = (rec["loop_end_ns"] - rec["loop_start_ns"]) / 1e3 if rec else None
            units = rec.get("updates") or rec.get("inferences")

            def total(match, field="cpu_total_us"):
                return sum(o[field] for o in ops if match(o["name"]))
            cat = dict(
                dataloader=total(lambda n: n.startswith("enumerate(DataLoader)")),
                optimizer_step=total(lambda n: n.startswith("Optimizer.step")),
                zero_grad=total(lambda n: n.startswith("Optimizer.zero_grad")),
                item=total(lambda n: n == "aten::item"),
                device_sync=total(lambda n: n in ("cudaStreamSynchronize", "cudaDeviceSynchronize")),
                host_to_device=total(lambda n: n == "cudaMemcpyAsync"),
                argmax=total(lambda n: n == "aten::argmax"),
                tensor_copy=total(lambda n: n == "aten::copy_", "self_cpu_us"),
            )
            # Categories that nest inside others (device_sync, host_to_device, tensor_copy) are not subtracted.
            named = sum(cat[k] for k in ("dataloader", "optimizer_step", "zero_grad", "item", "argmax"))
            row = dict(board=Path(folder).name, rung=rung, device=dev, units=units,
                       wall_us_per_unit=(wall_us / units) if wall_us and units else None)
            for k, v in cat.items():
                row[f"{k}_us_per_unit"] = v / units if units else None
            if wall_us and units:
                row["rest_us_per_unit"] = (wall_us - named) / units
            out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="+")
    p.add_argument("--out", type=Path, default=Path("."))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = [r for f in a.results for r in load(f)]
    rung_rows, step_rows, summary = [], [], {}
    for board in sorted({r["board"] for r in data}):
        for dev in sorted({r["device"] for r in data if r["board"] == board}):
            for mode, rungs in (("train", TRAIN), ("infer", INFER)):
                cell = [r for r in data if r["board"] == board and r["device"] == dev and r["mode"] == mode]
                if not cell:
                    continue
                blocks = sorted({r["block"] for r in cell})
                get = {(r["rung"], r["block"]): r for r in cell}
                complete = [b for b in blocks if all((g, b) in get for g in rungs)]
                key = f"{board}_{dev}_{mode}"
                s = summary[key] = dict(blocks=len(complete), rungs={}, steps={})
                for g in rungs:
                    vals = {q: [get[(g, b)][q] for b in complete] for q in ("net_uJ", "gross_uJ", "time_us", "power_W")}
                    ratio = geo([get[(g, b)]["net_uJ"] / get[(rungs[0], b)]["net_uJ"] for b in complete])
                    tratio = geo([get[(g, b)]["time_us"] / get[(rungs[0], b)]["time_us"] for b in complete])
                    row = dict(board=board, device=dev, mode=mode, rung=g, blocks=len(complete))
                    for q, v in vals.items():
                        row[q], row[q + "_lo"], row[q + "_hi"] = interval(v)
                    row["net_over_rung0"], row["net_over_rung0_lo"], row["net_over_rung0_hi"] = ratio
                    row["time_over_rung0"], row["time_over_rung0_lo"], row["time_over_rung0_hi"] = tratio
                    rung_rows.append(row)
                    s["rungs"][g] = row
                total_gap = mean(get[(rungs[-1], b)]["net_uJ"] - get[(rungs[0], b)]["net_uJ"] for b in complete)
                total_tgap = mean(get[(rungs[-1], b)]["time_us"] - get[(rungs[0], b)]["time_us"] for b in complete)
                for prev, g in zip(rungs, rungs[1:]):
                    d = [get[(g, b)]["net_uJ"] - get[(prev, b)]["net_uJ"] for b in complete]
                    dt = [get[(g, b)]["time_us"] - get[(prev, b)]["time_us"] for b in complete]
                    m, lo, hi = interval(d)
                    mt, tlo, thi = interval(dt)
                    row = dict(board=board, device=dev, mode=mode, step=f"{prev} to {g}", added=g.split("_", 1)[1],
                               net_uJ=m, net_uJ_lo=lo, net_uJ_hi=hi, time_us=mt, time_us_lo=tlo, time_us_hi=thi,
                               share_of_net_gap=m / total_gap if total_gap else None,
                               share_of_time_gap=mt / total_tgap if total_tgap else None,
                               resolved=bool(lo is not None and (lo > 0 or hi < 0)))
                    step_rows.append(row)
                    s["steps"][row["added"]] = row
                # Anchors. The synthetic rung against the frozen N1 full model row that T1 scaled (descriptive).
                n1 = N1.get(board, {}).get(f"{mode}_{dev}")
                if n1:
                    r0 = s["rungs"][rungs[0]]["net_uJ"]
                    s["anchor_rung0_over_N1"] = r0 / n1
                    s["anchor_top_over_N1"] = s["rungs"][rungs[-1]]["net_uJ"] / n1
                    s["N1_full_model_uJ"] = n1
    prof = [row for f in a.results for row in profile_rows(f)]
    for name, rows_ in (("l1_rungs.csv", rung_rows), ("l1_steps.csv", step_rows), ("l1_profile.csv", prof)):
        if rows_:
            with (a.out / name).open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows_ for k in r)))
                w.writeheader()
                w.writerows(rows_)
    (a.out / "l1_summary.json").write_text(json.dumps(summary, indent=1))
    for key, s in summary.items():
        print(f"\n{key}, {s['blocks']} blocks")
        for g, r in s["rungs"].items():
            print(f"  {g:15s} {r['net_uJ']:10.2f} uJ  {r['time_us']:10.2f} us  {r['power_W']:.3f} W  "
                  f"x{r['net_over_rung0']:.2f} of rung 0" if r["net_over_rung0"] else f"  {g}")
        for k, r in s["steps"].items():
            print(f"  + {k:13s} {r['net_uJ']:+10.2f} uJ [{r['net_uJ_lo']:+.2f}, {r['net_uJ_hi']:+.2f}]  "
                  f"{100 * r['share_of_net_gap']:5.1f}% of the gap")
        if "anchor_rung0_over_N1" in s:
            print(f"  rung 0 over N1 full model row {s['anchor_rung0_over_N1']:.2f}, top rung {s['anchor_top_over_N1']:.2f}")


if __name__ == "__main__":
    main()
