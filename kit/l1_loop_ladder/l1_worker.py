#!/usr/bin/env python3
"""L1 worker: one rung of the classifier loop ladder in one process (PROTOCOL_L1.md).

The ladder starts at the synthetic full model loop of the N1 calibration and adds, one at a time and
cumulatively, each difference between that loop and the T1 task loop. The last rung is the T1 loop.

Training rungs (2,800 updates per repeat, REPEATS repeats in one timed loop, state reset at each repeat):
  s0_synthetic   N1 full model step: weight tensors without biases, SGD (lr 0.05), one resident batch of
                 the canonical operands, cross entropy (framework.torch_steps, full=True)
  s1_dataloader  + batches from the T1 DataLoader (real standardized features, shuffle, seed 42),
                 copied to the device each batch
  s2_module      + the T1 nn.Module with bias terms and model.train() per epoch (still SGD, lr 0.05)
  s3_adam        + Adam (lr 0.001), as T1
  s4_item        + loss.item() and accuracy .item() after every batch: the T1 training loop
Inference rungs (2,040 inferences per pass, PASSES passes in one timed loop):
  i0_synthetic   N1 full model inference: weights without biases, bank of 16 resident inputs
  i1_module      + the frozen T1 nn.Module with biases under no_grad, on the 2,040 real rows
  i2_argmax      + argmax of each output
  i3_indexed     + out_pred[i] = ...[0], one indexed store per row: the T1 inference loop

Usage: l1_worker.py RUNG DEVICE COUNT OPERANDS INPUT_DIR OUT_JSON [--profile PROFILE_DIR]
Profile runs (not used for energy) record every operator and cover 10 epochs of training.
COUNT is REPEATS for training rungs and PASSES for inference rungs.
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pi"))
import validate_outputs as validation  # noqa: E402

SEED, HIDDEN, BATCH, EPOCHS, LR_ADAM = 42, 32, 256, 100, 1e-3   # T1 / build_exp006_classifier.py
LR_SGD = 0.05                                                    # N1 full model rows
UPDATES = 2800
WINDOWS = 2040
K = 16
TRAIN_RUNGS = ("s0_synthetic", "s1_dataloader", "s2_module", "s3_adam", "s4_item")
INFER_RUNGS = ("i0_synthetic", "i1_module", "i2_argmax", "i3_indexed")


class TinyMLP(nn.Module):
    def __init__(self, d, h, c):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(h, c)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def synthetic_operands(operands):
    """The N1 full model operands (framework.model_inputs)."""
    ops = validation.load(operands)
    x = ops["X"]
    xb = ops["XB"].reshape(K, -1)
    w1 = ops["W0"]
    w2 = ops["WI"][:3, :].T.copy() * .25
    labels = ops["Y"][:, :3].argmax(axis=1)
    return x, xb, w1, w2, labels


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def train(rung, device, repeats, operands, data, sync, epochs=EPOCHS):
    """Returns (loop, finish). loop() runs the timed work, finish() returns quality fields."""
    level = TRAIN_RUNGS.index(rung)
    f32 = dict(dtype=torch.float32, device=device)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if device == "cuda":
        torch.cuda.manual_seed_all(SEED)
    x_train, y_train, x_test = data["x_train"], data["y_train"], data["x_test"]
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd[sd < 1e-8] = 1.0
    x_train = (x_train - mu) / sd
    x_test = (x_test - mu) / sd
    sx, _, sw1, sw2, slabels = synthetic_operands(operands)
    generator = torch.Generator()
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
                        batch_size=BATCH, shuffle=True, generator=generator)
    criterion = nn.CrossEntropyLoss()
    if level >= 2:
        model = TinyMLP(x_train.shape[1], HIDDEN, int(data["groups"].shape[0])).to(device)
        params = list(model.parameters())
        initial = {k: v.detach().clone() for k, v in model.state_dict().items()}

        def forward(xb):
            return model(xb)

        def reset():
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    v.copy_(initial[k])
    else:
        w1 = torch.tensor(sw1, **f32).requires_grad_(True)
        w2 = torch.tensor(sw2, **f32).requires_grad_(True)
        params = [w1, w2]
        o1, o2 = w1.detach().clone(), w2.detach().clone()

        def forward(xb):
            return (xb @ w1).relu() @ w2

        def reset():
            with torch.no_grad():
                w1.copy_(o1)
                w2.copy_(o2)
    if level >= 3:
        def new_optimizer():
            return torch.optim.Adam(params, lr=LR_ADAM)
    else:
        def new_optimizer():
            return torch.optim.SGD(params, lr=LR_SGD, foreach=False)
    resident_x = torch.tensor(sx, **f32)
    resident_y = torch.tensor(slabels, dtype=torch.long, device=device)
    stats = dict(updates=0, total_loss=0.0, total=0, correct=0)

    def loop():
        updates = 0
        for _ in range(repeats):
            reset()
            optimizer = new_optimizer()
            generator.manual_seed(SEED)
            if level == 0:
                for i in range(UPDATES * epochs // EPOCHS):
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(forward(resident_x), resident_y)
                    loss.backward()
                    optimizer.step()
                    updates += 1
                    if updates % 8192 == 0:
                        sync()
                continue
            for _ in range(epochs):
                if level >= 2:
                    model.train()
                total_loss, total, correct = 0.0, 0, 0
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = forward(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    optimizer.step()
                    if level >= 4:
                        total_loss += loss.item() * len(xb)
                        correct += (logits.argmax(dim=1) == yb).sum().item()
                        total += len(xb)
                    updates += 1
            if level >= 4:
                stats.update(total_loss=total_loss, total=total, correct=correct)
        stats["updates"] = updates

    def finish():
        out = dict(updates=stats["updates"])
        with torch.no_grad():
            if level == 0:
                final = float(criterion(forward(resident_x), resident_y))
                params_ok = all(bool(torch.isfinite(p).all()) for p in params)
                reset()
                start = float(criterion(forward(resident_x), resident_y))
                out.update(initial_loss=start, final_loss=final, finite=params_ok, valid=params_ok and final < start)
                return out
            if level >= 2:
                model.eval()
            xt = torch.from_numpy(x_train).to(device)
            yt = torch.from_numpy(y_train).to(device)
            final = float(criterion(forward(xt), yt))
            pred = forward(torch.from_numpy(x_test).to(device)).argmax(dim=1).cpu().numpy()
            params_ok = all(bool(torch.isfinite(p).all()) for p in params)
            weights = None
            if level >= 2:
                frozen = torch.load(Path(data_dir) / "tiny_mlp.pt", map_location="cpu", weights_only=False)
                weights = max(float((v.detach().cpu() - frozen["model_state_dict"][k]).abs().max())
                              for k, v in model.state_dict().items())
            reset()
            start = float(criterion(forward(xt), yt))
        out.update(initial_loss=start, final_loss=final, finite=params_ok, valid=params_ok and final < start,
                   test_accuracy=float((pred == data["y_test"]).mean()), max_abs_weight_diff_vs_frozen=weights)
        if level >= 4:
            out.update(final_train_loss=stats["total_loss"] / stats["total"],
                       final_train_accuracy=stats["correct"] / stats["total"])
        return out
    return loop, finish


def infer(rung, device, passes, operands, data, frozen):
    level = INFER_RUNGS.index(rung)
    f32 = dict(dtype=torch.float32, device=device)
    _, sxb, sw1, sw2, _ = synthetic_operands(operands)
    n = WINDOWS * passes
    if level == 0:
        w1, w2 = torch.tensor(sw1, **f32), torch.tensor(sw2, **f32)
        bank = list(torch.tensor(sxb, **f32).unbind())
        results = [None] * K

        def loop():
            for i in range(n):
                k = i % K
                results[k] = (bank[k] @ w1).relu() @ w2

        def finish():
            got = torch.stack(results).cpu().numpy().astype(np.float64)
            ref = np.maximum(sxb @ sw1, 0) @ sw2
            err = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
            return dict(inferences=n, fp64_relative_error=err, valid=bool(np.isfinite(err) and err <= 1e-5))
        return loop, finish
    model = TinyMLP(int(frozen["D"]), int(frozen["H"]), int(frozen["C"]))
    model.load_state_dict(frozen["model_state_dict"])
    model.to(device).eval()
    x = (data["x_test"] - np.asarray(frozen["mean"], np.float32)) / np.asarray(frozen["std"], np.float32)
    x = torch.from_numpy(x.astype(np.float32)).to(device)
    rows = [x[i:i + 1] for i in range(len(x))]
    out_pred = torch.empty(len(rows), dtype=torch.long, device=device)
    held = [None] * len(rows)

    def loop():
        with torch.no_grad():
            for _ in range(passes):
                if level == 1:
                    for i, row in enumerate(rows):
                        held[i] = model(row)
                elif level == 2:
                    for i, row in enumerate(rows):
                        held[i] = model(row).argmax(dim=1)
                else:
                    for i, row in enumerate(rows):
                        out_pred[i] = model(row).argmax(dim=1)[0]

    def finish():
        if level == 1:
            pred = torch.cat(held).argmax(dim=1).cpu().numpy()
        elif level == 2:
            pred = torch.cat(held).cpu().numpy()
        else:
            pred = out_pred.cpu().numpy()
        expected = np.load(Path(data_dir) / "expected_predictions.npy")
        agreement = float((pred == expected).mean())
        return dict(inferences=n, agreement_with_frozen=agreement,
                    accuracy=float((pred == data["y_test"]).mean()))
    return loop, finish


data_dir = None


def main():
    global data_dir
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rung", choices=TRAIN_RUNGS + INFER_RUNGS)
    p.add_argument("device", choices=("cpu", "cuda"))
    p.add_argument("count", type=int)
    p.add_argument("operands")
    p.add_argument("input_dir")
    p.add_argument("out")
    p.add_argument("--profile", help="write a torch.profiler table and trace to this folder (not for energy runs)")
    a = p.parse_args()
    configure()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    data_dir = a.input_dir
    data = np.load(Path(a.input_dir) / "features.npz")

    def sync():
        if a.device == "cuda":
            torch.cuda.synchronize()
    if a.rung in TRAIN_RUNGS:
        # profile runs record every operator, so they cover 10 of the 100 epochs (280 updates) only
        loop, finish = train(a.rung, a.device, a.count, a.operands, data, sync, epochs=10 if a.profile else EPOCHS)
    else:
        frozen = torch.load(Path(a.input_dir) / "tiny_mlp.pt", map_location="cpu", weights_only=False)
        loop, finish = infer(a.rung, a.device, a.count, a.operands, data, frozen)
    record = dict(rung=a.rung, device=a.device, count=a.count, torch=torch.__version__,
                  threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                  python=sys.executable, affinity=sorted(os.sched_getaffinity(0)),
                  cuda_available=torch.cuda.is_available() if a.device == "cuda" else None)
    sync()
    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if a.device == "cuda" else [])
        with profile(activities=acts) as prof:
            record["loop_start_ns"] = time.monotonic_ns()
            loop()
            sync()
            record["loop_end_ns"] = time.monotonic_ns()
        folder = Path(a.profile)
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for e in prof.key_averages():
            rows.append(dict(name=e.key, count=e.count, self_cpu_us=e.self_cpu_time_total,
                             cpu_total_us=e.cpu_time_total,
                             self_device_us=getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))))
        tag = f"{a.rung}_{a.device}"
        (folder / f"{tag}_ops.json").write_text(json.dumps(rows, indent=1))
        (folder / f"{tag}_table.txt").write_text(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=40))
    else:
        record["loop_start_ns"] = time.monotonic_ns()
        loop()
        sync()
        record["loop_end_ns"] = time.monotonic_ns()
    record.update(finish())
    Path(a.out).write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
