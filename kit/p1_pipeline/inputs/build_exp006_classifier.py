#!/usr/bin/env python3

from pathlib import Path
import re
import json
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path("experiments/EXP-2026-006")
SEED = 42
WINDOW_S = 1.0
TRIM_S = 5.0
HIDDEN = 32
BATCH = 256
EPOCHS = 100
LR = 1e-3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_header(path):
    meta = {}
    with open(path, "r", errors="replace") as f:
        for line in f:
            if not line.startswith("#"):
                break
            line = line[1:].strip()
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    return meta


def slope(x):
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    x = x[ok]
    if len(x) < 2:
        return np.nan
    t = np.arange(len(x), dtype=np.float64)
    return np.polyfit(t, x, 1)[0]


def make_windows(path):
    meta = parse_header(path)

    group = meta.get("group", "").strip()
    condition = meta.get("condition_id", "").strip()
    trial = meta.get("trial_id", path.stem).strip()
    workload = meta.get("workload", "").strip()

    if not group or not condition:
        raise RuntimeError(f"Missing group/condition metadata in {path}")

    df = pd.read_csv(path, comment="#")

    needed = [
        "timestamp",
        "cpu0_util_pct",
        "cpu1_util_pct",
        "cpu2_util_pct",
        "cpu3_util_pct",
        "cpu_freq_MHz",
        "cpu_temp_C",
        "memory_util_pct",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise RuntimeError(f"{path}: missing columns {missing}")

    for c in needed:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["timestamp"]).copy()
    if len(df) < 10:
        return []

    t0 = df["timestamp"].iloc[0]
    df["elapsed_s"] = df["timestamp"] - t0

    duration = float(df["elapsed_s"].max())

    # Remove startup/shutdown transition regions where possible.
    if duration > 2 * TRIM_S + WINDOW_S:
        df = df[
            (df["elapsed_s"] >= TRIM_S)
            & (df["elapsed_s"] <= duration - TRIM_S)
        ].copy()

    df["window"] = np.floor(df["elapsed_s"] / WINDOW_S).astype(int)

    rows = []

    for _, w in df.groupby("window"):
        # About 100 Hz. Require >= 50 samples so badly incomplete windows vanish.
        if len(w) < 50:
            continue

        cpu = []
        valid = True

        for c in [
            "cpu0_util_pct",
            "cpu1_util_pct",
            "cpu2_util_pct",
            "cpu3_util_pct",
        ]:
            vals = w[c].dropna().to_numpy(dtype=float)
            if len(vals) < 20:
                valid = False
                break
            cpu += [np.mean(vals), np.std(vals)]

        if not valid:
            continue

        freq = w["cpu_freq_MHz"].dropna().to_numpy(dtype=float)
        temp = w["cpu_temp_C"].dropna().to_numpy(dtype=float)
        mem = w["memory_util_pct"].dropna().to_numpy(dtype=float)

        if min(len(freq), len(temp), len(mem)) < 20:
            continue

        features = cpu + [
            np.mean(freq),
            np.std(freq),
            np.mean(temp),
            np.std(temp),
            np.min(temp),
            np.max(temp),
            slope(temp),
            np.mean(mem),
            np.std(mem),
            slope(mem),
        ]

        # 4 CPUs * (mean,std) = 8
        # freq = 2
        # temperature = 5
        # memory = 3
        # total D = 18

        features = np.asarray(features, dtype=np.float32)

        if not np.all(np.isfinite(features)):
            continue

        rows.append({
            "x": features,
            "group": group,
            "condition": condition,
            "trial": trial,
            "workload": workload,
        })

    return rows


print("=" * 80)
print("EXP-2026-006 TINY CLASSIFIER")
print("=" * 80)

files = sorted(ROOT.glob("cond-*/*dut_pi_compute_log.csv"))

print(f"Compute files found: {len(files)}")

all_rows = []
condition_meta = {}

for p in files:
    meta = parse_header(p)
    condition_meta[meta.get("condition_id", p.parent.name)] = (
        meta.get("group", "UNKNOWN"),
        meta.get("workload", "UNKNOWN"),
    )
    all_rows.extend(make_windows(p))

print("\nCONDITION MAP")
print("-" * 80)
for cond in sorted(condition_meta):
    g, w = condition_meta[cond]
    print(f"{cond:10s}  {g:24s}  {w}")

groups = sorted({r["group"] for r in all_rows})
conditions = sorted({r["condition"] for r in all_rows})

print("\nDATASET")
print("-" * 80)
print("Groups:     ", groups)
print("Conditions: ", len(conditions))
print("Windows:    ", len(all_rows))

for g in groups:
    n = sum(r["group"] == g for r in all_rows)
    cs = sorted({r["condition"] for r in all_rows if r["group"] == g})
    print(f"{g:24s}: {n:5d} windows, {len(cs):2d} conditions -> {cs}")

if len(groups) < 2:
    raise RuntimeError("Need at least two groups for classification.")

# ----------------------------------------------------------------------
# Condition-level split.
# No condition appears in both train and test.
# Hold out ~20% of conditions independently inside every group.
# ----------------------------------------------------------------------

rng = np.random.default_rng(SEED)
test_conditions = set()

for g in groups:
    cs = sorted({r["condition"] for r in all_rows if r["group"] == g})
    if len(cs) < 2:
        raise RuntimeError(
            f"Group {g} only has {len(cs)} condition(s); "
            "cannot perform condition-held-out evaluation."
        )

    ntest = max(1, int(round(0.20 * len(cs))))
    chosen = rng.choice(cs, size=ntest, replace=False)
    test_conditions.update(chosen.tolist())

train_rows = [r for r in all_rows if r["condition"] not in test_conditions]
test_rows  = [r for r in all_rows if r["condition"] in test_conditions]

print("\nSPLIT")
print("-" * 80)
print("Held-out conditions:", sorted(test_conditions))
print("Train windows:", len(train_rows))
print("Test windows: ", len(test_rows))

label_to_id = {g: i for i, g in enumerate(groups)}
id_to_label = {i: g for g, i in label_to_id.items()}

X_train = np.stack([r["x"] for r in train_rows]).astype(np.float32)
y_train = np.array([label_to_id[r["group"]] for r in train_rows], dtype=np.int64)

X_test = np.stack([r["x"] for r in test_rows]).astype(np.float32)
y_test = np.array([label_to_id[r["group"]] for r in test_rows], dtype=np.int64)

# Standardize using TRAIN ONLY.
mu = X_train.mean(axis=0)
sd = X_train.std(axis=0)
sd[sd < 1e-8] = 1.0

X_train = (X_train - mu) / sd
X_test = (X_test - mu) / sd

D = X_train.shape[1]
C = len(groups)


class TinyMLP(nn.Module):
    def __init__(self, d, h, c):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(h, c)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


model = TinyMLP(D, HIDDEN, C).to(DEVICE)

train_ds = TensorDataset(
    torch.from_numpy(X_train),
    torch.from_numpy(y_train),
)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH,
    shuffle=True,
    generator=generator,
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

print("\nTRAINING")
print("-" * 80)
print("Device:", DEVICE)
print(f"Architecture: {D} -> {HIDDEN} -> {C}")
print("Batch:", BATCH)

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0

    for xb, yb in train_loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(xb)
        pred = logits.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += len(xb)

    if epoch == 1 or epoch % 10 == 0:
        print(
            f"epoch {epoch:3d} | "
            f"loss {total_loss/total:.5f} | "
            f"train_acc {correct/total:.4f}"
        )


model.eval()

with torch.no_grad():
    xt = torch.from_numpy(X_test).to(DEVICE)
    logits = model(xt)
    pred = logits.argmax(dim=1).cpu().numpy()

acc = float((pred == y_test).mean())

cm = np.zeros((C, C), dtype=int)
for truth, guess in zip(y_test, pred):
    cm[truth, guess] += 1

print("\nRESULTS")
print("=" * 80)
print(f"Condition-held-out accuracy: {acc:.4f}")
print("\nConfusion matrix")
print("rows=true, cols=predicted")
print("labels:", groups)
print(cm)

print("\nPer-class accuracy")
for i, name in id_to_label.items():
    denom = cm[i].sum()
    a = cm[i, i] / denom if denom else float("nan")
    print(f"{name:24s}: {a:.4f} ({cm[i,i]}/{denom})")

# ----------------------------------------------------------------------
# Candidate MLB dimensions.
#
# Main hidden-layer training arithmetic:
#     X[B,D] @ W[D,H]
#
# Inference:
#     x[1,D] @ W[D,H]
#
# We print the second output layer separately too.
# ----------------------------------------------------------------------

train_flops_fc1 = 2 * BATCH * D * HIDDEN
infer_flops_fc1 = 2 * D * HIDDEN

train_flops_fc2 = 2 * BATCH * HIDDEN * C
infer_flops_fc2 = 2 * HIDDEN * C

print("\nCANDIDATE MLB MAPPING")
print("=" * 80)
print(f"Feature dimension D       = {D}")
print(f"Hidden width H            = {HIDDEN}")
print(f"Classes C                 = {C}")
print(f"Reference batch B         = {BATCH}")
print()
print("Primary training GEMM:")
print(f"  ({BATCH} x {D}) @ ({D} x {HIDDEN}) -> ({BATCH} x {HIDDEN})")
print(f"  FLOPs = {train_flops_fc1:,}")
print()
print("Primary inference GEMV:")
print(f"  (1 x {D}) @ ({D} x {HIDDEN}) -> (1 x {HIDDEN})")
print(f"  FLOPs = {infer_flops_fc1:,}")
print()
print("Output-layer training GEMM:")
print(f"  ({BATCH} x {HIDDEN}) @ ({HIDDEN} x {C}) -> ({BATCH} x {C})")
print(f"  FLOPs = {train_flops_fc2:,}")
print()
print("Output-layer inference GEMV:")
print(f"  (1 x {HIDDEN}) @ ({HIDDEN} x {C}) -> (1 x {C})")
print(f"  FLOPs = {infer_flops_fc2:,}")

outdir = ROOT / "mlb_classifier"
outdir.mkdir(exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "D": D,
        "H": HIDDEN,
        "C": C,
        "B": BATCH,
        "groups": groups,
        "mean": mu,
        "std": sd,
        "held_out_conditions": sorted(test_conditions),
        "seed": SEED,
    },
    outdir / "tiny_mlp.pt",
)

with open(outdir / "benchmark.json", "w") as f:
    json.dump(
        {
            "dataset": "EXP-2026-006",
            "task": "operating-condition-family classification",
            "window_seconds": WINDOW_S,
            "feature_dimension": D,
            "hidden_width": HIDDEN,
            "classes": C,
            "batch_size": BATCH,
            "architecture": [D, HIDDEN, C],
            "labels": groups,
            "held_out_conditions": sorted(test_conditions),
            "seed": SEED,
            "training_gemm_fc1": [BATCH, D, HIDDEN],
            "inference_gemv_fc1": [1, D, HIDDEN],
            "training_flops_fc1": train_flops_fc1,
            "inference_flops_fc1": infer_flops_fc1,
        },
        f,
        indent=2,
    )

print()
print("Saved:")
print(" ", outdir / "tiny_mlp.pt")
print(" ", outdir / "benchmark.json")
