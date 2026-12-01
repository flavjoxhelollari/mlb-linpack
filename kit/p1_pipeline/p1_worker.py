#!/usr/bin/env python3
"""P1 worker: one process of the EXP006 classifier pipeline from raw logs (PROTOCOL_P1.md).

The 54 raw compute logs of EXP-2026-006 are processed PASSES times in a row, in the order of the original
script (sorted cond-*/ *dut_pi_compute_log.csv). Rungs:
  parse     per log: the original parse_header and pd.read_csv(path, comment="#")
  features  per log: the original make_windows (its own read, trim, 1 s windows, 18 features)
  pipeline  features, then the frozen standardization and the frozen checkpoint, one window at a time
            (batch 1, as the T1 inference process), predictions for all 9,180 windows
The functions come from build_exp006_classifier.py unchanged (its data section up to the first print).
PyTorch and the process run on one thread, core 0. Quality, on the last pass:
  parse     total data rows equal the frozen count
  features  9,180 windows in the frozen order, every feature within 1e-5 relative of all_windows.npz
  pipeline  as features, and every prediction equal to the frozen checkpoint's prediction
Usage: p1_worker.py RUNG PASSES INPUTS_JSON OUT_JSON
"""
import json
import sys
import time

T_START = time.monotonic_ns()
import numpy as np  # noqa: E402

FEATURE_RTOL = 1e-5


def load_functions(build_script):
    src = open(build_script).read()
    ns = {"__name__": "p1_functions"}
    exec(compile(src[:src.index('print("=" * 80)')], "build_exp006_classifier.py", "exec"), ns)
    return ns


def main():
    rung, passes, inputs, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    if rung not in ("parse", "features", "pipeline"):
        raise ValueError(rung)
    cfg = json.load(open(inputs))
    from pathlib import Path
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ns = load_functions(cfg["build_script"])
    pd, parse_header, make_windows = ns["pd"], ns["parse_header"], ns["make_windows"]
    files = sorted(Path(cfg["log_root"]).glob("cond-*/*dut_pi_compute_log.csv"))
    if len(files) != 54:
        raise ValueError(f"expected 54 compute logs, found {len(files)}")
    if rung == "pipeline":
        frozen = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)

        class TinyMLP(torch.nn.Module):
            def __init__(self, d, h, c):
                super().__init__()
                self.fc1 = torch.nn.Linear(d, h)
                self.act = torch.nn.ReLU()
                self.fc2 = torch.nn.Linear(h, c)

            def forward(self, x):
                return self.fc2(self.act(self.fc1(x)))
        model = TinyMLP(int(frozen["D"]), int(frozen["H"]), int(frozen["C"]))
        model.load_state_dict(frozen["model_state_dict"])
        model.eval()
        mu, sd = np.asarray(frozen["mean"], np.float32), np.asarray(frozen["std"], np.float32)
    ready = time.monotonic_ns()
    loop_start = time.monotonic_ns()
    for _ in range(passes):
        if rung == "parse":
            n_rows = 0
            for p in files:
                parse_header(p)
                n_rows += len(pd.read_csv(p, comment="#"))
            continue
        rows = []
        for p in files:
            rows.extend(make_windows(p))
        if rung == "pipeline":
            x = (np.stack([r["x"] for r in rows]).astype(np.float32) - mu) / sd
            xt = torch.from_numpy(x.astype(np.float32))
            pred = np.empty(len(rows), dtype=np.int64)
            with torch.no_grad():
                for i in range(len(rows)):
                    pred[i] = int(model(xt[i:i + 1]).argmax(dim=1)[0])
    loop_end = time.monotonic_ns()
    record = dict(rung=rung, passes=passes, start_ns=T_START, ready_ns=ready, loop_start_ns=loop_start,
                  loop_end_ns=loop_end, logs=len(files), torch=torch.__version__, pandas=pd.__version__,
                  numpy=np.__version__, threads=torch.get_num_threads())
    if rung == "parse":
        record.update(rows=n_rows, quality_ok=n_rows == cfg["frozen_rows"])
    else:
        ref = np.load(cfg["windows"])
        feats = np.stack([r["x"] for r in rows]).astype(np.float32)
        same_order = (len(rows) == len(ref["x"]) and [r["condition"] for r in rows] == ref["condition"].tolist()
                      and [r["group"] for r in rows] == ref["family"].tolist())
        rel = float(np.max(np.abs(feats - ref["x"]) / np.maximum(np.abs(ref["x"]), 1e-6))) if same_order else None
        record.update(windows=len(rows), same_order=same_order, max_feature_relative_difference=rel)
        ok = same_order and rel <= FEATURE_RTOL
        if rung == "pipeline":
            expected = np.load(cfg["all_predictions"])
            record.update(prediction_agreement=float((pred == expected).mean()), inferences=passes * len(rows))
            ok = ok and bool((pred == expected).all())
        record["quality_ok"] = bool(ok)
    json.dump(record, open(out, "w"))


if __name__ == "__main__":
    main()
