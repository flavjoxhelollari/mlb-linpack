#!/usr/bin/env python3
"""T1 worker: one complete EXP006 task in one process (PROTOCOL_T1.md).

train  Train the 18-32-3 classifier exactly as build_exp006_classifier.py does (same seeds, model,
       DataLoader shuffle, Adam, 100 epochs, per batch loss.item() and accuracy), then evaluate it on
       the held-out conditions. Inputs are the frozen features of that script, so feature extraction
       is outside the task.
infer  Load the frozen checkpoint and classify the 2,040 held-out windows one at a time (batch 1),
       PASSES times in a row.

Writes one JSON with CLOCK_MONOTONIC markers (loop_start_ns, loop_end_ns, both after a device
synchronize) and the quality result. The parent measures the process window.
Usage: t1_worker.py {train|infer} {cpu|cuda} PASSES INPUT_DIR OUT_JSON
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED, HIDDEN, BATCH, EPOCHS, LR = 42, 32, 256, 100, 1e-3   # build_exp006_classifier.py


class TinyMLP(nn.Module):
    def __init__(self, d, h, c):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(h, c)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def quality(pred, y, expected, groups, conditions):
    c = len(groups)
    cm = np.zeros((c, c), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    recall = cm.diagonal() / cm.sum(1)
    precision = cm.diagonal() / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return dict(accuracy=float((pred == y).mean()), macro_f1=float(f1.mean()), confusion=cm.tolist(),
                agreement_with_frozen=float((pred == expected).mean()), windows=int(len(y)),
                correct_by_condition={str(k): int((pred[conditions == k] == y[conditions == k]).sum())
                                      for k in sorted(set(conditions.tolist()))})


def main():
    mode, device, passes, inputs, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    data = np.load(inputs / "features.npz")
    groups = [str(g) for g in data["groups"]]
    expected = np.load(inputs / "expected_predictions.npy")
    y_test = data["y_test"]

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    record = dict(mode=mode, device=device, passes=passes, torch=torch.__version__, threads=torch.get_num_threads(),
                  interop_threads=torch.get_num_interop_threads(), python=sys.executable, torch_path=torch.__file__,
                  cuda_available=torch.cuda.is_available() if device == "cuda" else None,
                  affinity=sorted(os.sched_getaffinity(0)))
    if mode == "train":
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if device == "cuda":   # the original seeds CUDA when present; CPU rows skip it so no CUDA driver
            torch.cuda.manual_seed_all(SEED)   # starts in their process. CPU results are unaffected.
        x_train, y_train, x_test = data["x_train"], data["y_train"], data["x_test"]
        mu = x_train.mean(axis=0)
        sd = x_train.std(axis=0)
        sd[sd < 1e-8] = 1.0
        x_train = (x_train - mu) / sd
        x_test = (x_test - mu) / sd
        model = TinyMLP(x_train.shape[1], HIDDEN, len(groups)).to(device)
        generator = torch.Generator()
        generator.manual_seed(SEED)
        loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
                            batch_size=BATCH, shuffle=True, generator=generator)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        updates = 0
        sync()
        record["loop_start_ns"] = time.monotonic_ns()
        for _ in range(EPOCHS):
            model.train()
            total_loss, total, correct = 0.0, 0, 0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(xb)
                correct += (logits.argmax(dim=1) == yb).sum().item()
                total += len(xb)
                updates += 1
        sync()
        record["loop_end_ns"] = time.monotonic_ns()
        model.eval()
        with torch.no_grad():
            pred = model(torch.from_numpy(x_test).to(device)).argmax(dim=1).cpu().numpy()
        frozen = torch.load(inputs / "tiny_mlp.pt", map_location="cpu", weights_only=False)
        record.update(updates=updates, final_train_loss=total_loss / total, final_train_accuracy=correct / total,
                      max_abs_weight_diff_vs_frozen=max(float((v.detach().cpu() - frozen["model_state_dict"][k]).abs().max())
                                                        for k, v in model.state_dict().items()),
                      max_abs_mean_diff_vs_frozen=float(np.abs(mu - np.asarray(frozen["mean"])).max()),
                      max_abs_std_diff_vs_frozen=float(np.abs(sd - np.asarray(frozen["std"])).max()))
    elif mode == "infer":
        frozen = torch.load(inputs / "tiny_mlp.pt", map_location="cpu", weights_only=False)
        model = TinyMLP(int(frozen["D"]), int(frozen["H"]), int(frozen["C"]))
        model.load_state_dict(frozen["model_state_dict"])
        model.to(device).eval()
        x = (data["x_test"] - np.asarray(frozen["mean"], np.float32)) / np.asarray(frozen["std"], np.float32)
        x = torch.from_numpy(x.astype(np.float32)).to(device)
        rows = [x[i:i + 1] for i in range(len(x))]
        out_pred = torch.empty(len(rows), dtype=torch.long, device=device)
        with torch.no_grad():
            sync()
            record["loop_start_ns"] = time.monotonic_ns()
            for _ in range(passes):
                for i, row in enumerate(rows):
                    out_pred[i] = model(row).argmax(dim=1)[0]
            sync()
            record["loop_end_ns"] = time.monotonic_ns()
        pred = out_pred.cpu().numpy()
        record["inferences"] = passes * len(rows)
    else:
        raise ValueError(mode)
    record.update(quality(pred, y_test, expected, groups, data["test_condition"]))
    out.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
