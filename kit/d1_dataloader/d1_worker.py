#!/usr/bin/env python3
"""D1 worker: the T1 classifier training loop with one of two data paths, in one process (PROTOCOL_D1.md).

  loader  the T1 training loop as measured in T1 and as the top training rung of L1 (s4_item): batches from
          a PyTorch DataLoader over a TensorDataset of the standardized features (batch 256, shuffle,
          generator seeded 42), each batch copied to the device.
  sliced  the same loop with the DataLoader replaced: the standardized features and labels stay resident on
          the device, and each batch is a slice of one shuffled index tensor per epoch. The index tensor is drawn
          from the same generator in the same way as the DataLoader's RandomSampler draws it, so both arms see the
          same batches in the same order and must end with the same weights.

Everything else is the T1 loop: the TinyMLP module with bias terms, model.train() per epoch, Adam (lr 0.001),
cross entropy, loss.item() and accuracy .item() after every batch. REPEATS x 2,800 updates (100 epochs of 28
batches) run in one timed loop, with model, optimizer and generator reset at the start of every repeat.

Usage: d1_worker.py ARM DEVICE REPEATS INPUT_DIR OUT_JSON [--check-order]
--check-order compares the sliced arm's batch order with the DataLoader's over 100 epochs and exits. It is run
once per board before the pilot (run_d1.py), never inside a scored process.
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

SEED, HIDDEN, BATCH, EPOCHS, LR_ADAM = 42, 32, 256, 100, 1e-3   # T1 / build_exp006_classifier.py
UPDATES = 2800
ARMS = ("loader", "sliced")


class TinyMLP(nn.Module):
    def __init__(self, d, h, c):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(h, c)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def standardized(data):
    x_train, x_test = data["x_train"], data["x_test"]
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (x_train - mu) / sd, (x_test - mu) / sd


def epoch_order(generator, n):
    """The index order one epoch of DataLoader(shuffle=True, generator=g) yields, drawn the same way.

    Creating the DataLoader iterator draws one int64 base seed from the generator. RandomSampler then draws one
    permutation, yields it, and on exhaustion draws a second, empty slice of another permutation. Each draw is
    repeated here so that the generator advances exactly as it does inside the DataLoader."""
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    order = torch.randperm(n, generator=generator)
    torch.randperm(n, generator=generator)
    return order


def check_order(data):
    x_train, _ = standardized(data)
    n = len(x_train)
    g_loader, g_sliced = torch.Generator(), torch.Generator()
    g_loader.manual_seed(SEED)
    g_sliced.manual_seed(SEED)
    loader = DataLoader(TensorDataset(torch.arange(n)), batch_size=BATCH, shuffle=True, generator=g_loader)
    for epoch in range(EPOCHS):
        expected = torch.cat([b[0] for b in loader])
        if not torch.equal(epoch_order(g_sliced, n), expected):
            return dict(order_matches=False, first_mismatch_epoch=epoch)
    return dict(order_matches=True, epochs=EPOCHS)


def build(arm, device, repeats, data, sync):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if device == "cuda":
        torch.cuda.manual_seed_all(SEED)
    x_train, x_test = standardized(data)
    y_train = data["y_train"]
    n = len(x_train)
    generator = torch.Generator()
    model = TinyMLP(x_train.shape[1], HIDDEN, int(data["groups"].shape[0])).to(device)
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    criterion = nn.CrossEntropyLoss()
    if arm == "loader":
        loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
                            batch_size=BATCH, shuffle=True, generator=generator)
    else:
        x_dev = torch.from_numpy(x_train).to(device)
        y_dev = torch.from_numpy(y_train).to(device)
    stats = dict(updates=0, total_loss=0.0, total=0, correct=0)

    def reset():
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(initial[k])

    def batches():
        if arm == "loader":
            for xb, yb in loader:
                yield xb.to(device), yb.to(device)
        else:
            order = epoch_order(generator, n).to(device)
            for start in range(0, n, BATCH):
                idx = order[start:start + BATCH]
                yield x_dev[idx], y_dev[idx]

    def loop():
        updates = 0
        for _ in range(repeats):
            reset()
            optimizer = torch.optim.Adam(model.parameters(), lr=LR_ADAM)
            generator.manual_seed(SEED)
            for _ in range(EPOCHS):
                model.train()
                total_loss, total, correct = 0.0, 0, 0
                for xb, yb in batches():
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * len(xb)
                    correct += (logits.argmax(dim=1) == yb).sum().item()
                    total += len(xb)
                    updates += 1
            stats.update(total_loss=total_loss, total=total, correct=correct)
        stats["updates"] = updates

    def finish(weights_out):
        model.eval()
        with torch.no_grad():
            pred = model(torch.from_numpy(x_test).to(device)).argmax(dim=1).cpu().numpy()
            state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
            finite = all(bool(np.isfinite(v).all()) for v in state.values())
        np.savez(weights_out, **state)
        return dict(updates=stats["updates"], finite=finite, test_accuracy=float((pred == data["y_test"]).mean()),
                    final_train_loss=stats["total_loss"] / stats["total"],
                    final_train_accuracy=stats["correct"] / stats["total"])
    return loop, finish


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("device", choices=("cpu", "cuda"))
    p.add_argument("repeats", type=int)
    p.add_argument("input_dir")
    p.add_argument("out")
    p.add_argument("--check-order", action="store_true")
    a = p.parse_args()
    configure()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    data = np.load(Path(a.input_dir) / "features.npz")
    if a.check_order:
        Path(a.out).write_text(json.dumps(dict(check_order(data), torch=torch.__version__), indent=1))
        return

    def sync():
        if a.device == "cuda":
            torch.cuda.synchronize()
    loop, finish = build(a.arm, a.device, a.repeats, data, sync)
    record = dict(arm=a.arm, device=a.device, repeats=a.repeats, torch=torch.__version__,
                  threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                  python=sys.executable, affinity=sorted(os.sched_getaffinity(0)))
    sync()
    record["loop_start_ns"] = time.monotonic_ns()
    loop()
    sync()
    record["loop_end_ns"] = time.monotonic_ns()
    record.update(finish(str(Path(a.out).with_suffix(".weights.npz"))))
    Path(a.out).write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
