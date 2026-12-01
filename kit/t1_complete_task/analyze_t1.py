#!/usr/bin/env python3
"""Analysis of T1 (PROTOCOL_T1.md), frozen before acquisition.

Endpoints per block and processor, all above idle (net) and also gross and time:
  train_task   whole training process, launch to exit (import, data load, 100 epochs, evaluation)
  train_loop   the 2,800 updates of the training loop
  infer_once   whole process that classifies the 2,040 held-out windows once (P = 1)
  infer_pass   one pass over the 2,040 windows at batch 1, from the loops at the two larger P:
               (E(P_hi) - E(P_lo)) / (P_hi - P_lo)
Blocks are the units: means with nominal 95% t intervals over the eight blocks.
Usage: python3 analyze_t1.py TRIALS_CSV [FROZEN_JSON] [OUT_JSON]
"""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

HERE = Path(__file__).resolve().parent
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262,
       11: 2.228, 12: 2.201, 13: 2.179, 14: 2.160, 15: 2.145, 16: 2.131}


def interval(values):
    values = [float(v) for v in values]
    n = len(values)
    m = mean(values)
    h = T95[n] * stdev(values) / math.sqrt(n) if n in T95 else float("nan")
    return dict(n=n, mean=m, low=m - h, high=m + h)


def ratio_interval(values):
    """Geometric mean of positive block ratios with a t interval on the log scale; None if any ratio <= 0."""
    if any(v <= 0 for v in values):
        return None
    logs = interval([math.log(v) for v in values])
    return dict(n=logs["n"], mean=math.exp(logs["mean"]), low=math.exp(logs["low"]), high=math.exp(logs["high"]))


def endpoints(rows):
    """Per block dictionary {block: {(device, endpoint): {net, gross, s}}}."""
    blocks = {}
    for r in rows:
        blocks.setdefault(int(r["block"]), []).append(r)
    out = {}
    for b, rs in sorted(blocks.items()):
        e = {}
        for device in sorted({r["device"] for r in rs}):
            mine = [r for r in rs if r["device"] == device]
            train = [r for r in mine if r["mode"] == "train"]
            if len(train) != 1:
                raise ValueError(f"Block {b} {device}: expected one training process")
            t = train[0]
            e[device, "train_task"] = dict(net=float(t["task_net_J"]), gross=float(t["task_gross_J"]), s=float(t["task_s"]))
            e[device, "train_loop"] = dict(net=float(t["loop_net_J"]), gross=float(t["loop_gross_J"]), s=float(t["loop_s"]))
            infer = sorted((r for r in mine if r["mode"] == "infer"), key=lambda r: int(r["passes"]))
            if len(infer) != 3 or int(infer[0]["passes"]) != 1:
                raise ValueError(f"Block {b} {device}: expected inference at P = 1 and two larger P")
            once, lo, hi = infer
            e[device, "infer_once"] = dict(net=float(once["task_net_J"]), gross=float(once["task_gross_J"]), s=float(once["task_s"]))
            dp = int(hi["passes"]) - int(lo["passes"])
            e[device, "infer_pass"] = {k: (float(hi[f"loop_{c}"]) - float(lo[f"loop_{c}"])) / dp
                                       for k, c in (("net", "net_J"), ("gross", "gross_J"), ("s", "s"))}
        out[b] = e
    return out


def run(trials_csv, frozen_json=HERE / "t1_frozen_predictions.json", out_json=None):
    rows = list(csv.DictReader(open(trials_csv)))
    frozen = json.loads(Path(frozen_json).read_text())
    board = "jetson" if any(r["device"] == "cuda" for r in rows) or "jetson" in str(trials_csv) else "pi"
    per_block = endpoints(rows)
    keys = sorted({k for e in per_block.values() for k in e})
    blocks = sorted(per_block)
    task = frozen["task"]
    ref, full = frozen["reference_uJ"][board], frozen["full_model_uJ"][board]
    summary = dict(board=board, blocks=blocks, endpoints={}, quality={}, floor_gap={}, scale_forecast={}, ranking={})
    for device, name in keys:
        vals = [per_block[b][device, name] for b in blocks]
        summary["endpoints"][f"{device}/{name}"] = {k: interval([v[k] for v in vals]) for k in ("net", "gross", "s")}
    # Quality of every scored process.
    for device in sorted({r["device"] for r in rows}):
        for mode in ("train", "infer"):
            rs = [r for r in rows if r["device"] == device and r["mode"] == mode]
            if rs:
                acc = [float(r["accuracy"]) for r in rs]
                summary["quality"][f"{device}/{mode}"] = dict(
                    processes=len(rs), accuracy_min=min(acc), accuracy_max=max(acc),
                    macro_f1_min=min(float(r["macro_f1"]) for r in rs),
                    agreement_min=min(float(r["agreement_with_frozen"]) for r in rs))
    # F1: task gap above the reference floor.
    for device in sorted({d for d, _ in keys}):
        floor_train = task["updates_per_training"] * ref[f"train_{device}"] * 1e-6
        floor_pass = task["windows_per_pass"] * ref["infer_cpu"] * 1e-6
        for name, floor in (("train_loop", floor_train), ("train_task", floor_train), ("infer_pass", floor_pass),
                            ("infer_once", floor_pass)):
            gaps = [per_block[b][device, name]["net"] / floor for b in blocks]
            summary["floor_gap"][f"{device}/{name}"] = dict(floor_J=floor, gap=ratio_interval(gaps),
                                                            all_blocks_above_floor=all(g > 1 for g in gaps))
        # F2: scale forecast from the N1 full model rows.
        for name, forecast in (("train_loop", task["updates_per_training"] * full[f"train_{device}"] * 1e-6),
                               ("infer_pass", task["windows_per_pass"] * full[f"infer_{device}"] * 1e-6)):
            ratios = [per_block[b][device, name]["net"] / forecast for b in blocks]
            ri = ratio_interval(ratios)
            lo, hi = frozen["scale_bounds"]
            verdict = ("unresolved" if ri is None else "consistent" if lo <= ri["low"] and ri["high"] <= hi
                       else "inconsistent" if ri["high"] < lo or ri["low"] > hi else "unresolved")
            summary["scale_forecast"][f"{device}/{name}"] = dict(forecast_J=forecast, ratio=ri, verdict=verdict)
        # Share of the training process spent outside the loop.
        share = [1 - per_block[b][device, "train_loop"]["net"] / per_block[b][device, "train_task"]["net"] for b in blocks]
        summary["floor_gap"][f"{device}/train_outside_loop_share"] = interval(share)
    # F3: Jetson ranking, CPU minus CUDA per block.
    if board == "jetson":
        for name in ("train_task", "train_loop", "infer_once", "infer_pass"):
            for objective in ("net", "gross", "s"):
                d = interval([per_block[b]["cpu", name][objective] - per_block[b]["cuda", name][objective] for b in blocks])
                entry = summary["ranking"].setdefault(name, {})
                entry[f"cpu_minus_cuda_{objective}"] = d
            d = entry["cpu_minus_cuda_net"]
            entry["decision_net"] = "confirmed" if d["high"] < 0 else "refuted" if d["low"] > 0 else "unresolved"
    if out_json:
        Path(out_json).write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    args = sys.argv[1:]
    result = run(args[0], *(args[1:2] or [HERE / "t1_frozen_predictions.json"]), *(args[2:3] or [None]))
    print(json.dumps(result, indent=1))
