#!/usr/bin/env python3
"""Numerical validity of every stored output behind the reference table (registry/validity_v1.0.csv).

Each scored run wrote its FP32 result: the weights after the first update for training (`*_first.bin`,
D x H) and the 16 bank outputs for inference (`*_final.bin`, 16 x 1 x H). The canonical operands travel
inside each archive under `operands/` and are checked against their frozen SHA256 before use. Every result
is compared with an FP64 evaluation of the same operation. Two candidate scalings are reported, because the
program has not yet agreed how the training update and the inference map onto the scaled residual of the
solicitation's Figure 8:

  componentwise   max over entries of |error| / a priori FP32 bound. This is the acceptance rule the
                  experiments applied (kit/pi/validate_outputs.py). Valid if <= 1.
  normwise        HPL form, ||error||_inf / S with u = 2^-24 and S the normwise error budget of the operation.
                  Inference y = xW:  S = u D ||x|| ||W||.
                  Update W1 = W0 - eta X^T R, R = X W0 - Y:
                      S = u (||W0|| + eta (B ||X^T|| ||R|| + ||X^T|| (D ||X|| ||W0|| + ||Y||))).
                  The threshold is for the program to set.
                  HPL's own default of 16 is shown for reference only. It is not part of Figure 8.

Usage: python3 -I registry/validity/residual_check.py          (from the repository root)
Needs NumPy.
"""
import csv
import hashlib
import io
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "registry" / "validity_v1.0.csv"
U = 2.0 ** -24
B, D, H, K = 256, 18, 32, 16
OPERAND_HASHES = {
    "X.f32le.bin": "6fcdc9ed7570e0e5a30cc2f7b62c51627fc79e92ac9ed9e34ebb26bc7e11485e",
    "Y.f32le.bin": "cfc6c1ef560a9c53172054dfbf01358d73b8209f852116e58fe59de07701a27f",
    "W0.f32le.bin": "013ee2f7fd80cdac3d056009d23c629990a46e5431c478cf9e472329db2c604b",
    "W_infer.f32le.bin": "cfcbc8d793bc598716cc8ad02d91894ea5c4a8e1a6bd0db397706211c10a93f5",
    "X_infer_bank.f32le.bin": "bacd3a02f5a88fd25dd22a9b470d01253eb2df4c1d0b6910543bb84086b48774",
    "eta_eff.f32le.bin": "503eaa851ba8295078b7662b53dba9018868b95b18cf93a8b691e5d787bb5b35",
}
# (archive, run prefix, mode, registry entries the implementation backs, how)
SOURCES = [
    ("data/raw/c1_graph_comparison/MLB_C1_jetson_train_results.tar.gz", "ref_cpu_train", "train",
     "J-U-CPU, J-U-CPU-C1", "same executable as the confirmation, by SHA256"),
    ("data/raw/c1_graph_comparison/MLB_C1_jetson_train_results.tar.gz", "ref_gpu_train", "train",
     "J-U-GPU-CUBLAS, J-U-GPU-CUBLAS-C1", "same executable as the confirmation, by SHA256"),
    ("data/raw/c1_graph_comparison/MLB_C1_jetson_train_results.tar.gz", "torch_graph_train", "train",
     "J-U-GPU-TORCHGRAPH-C1", "runs of the entry"),
    ("data/raw/e2_inference_repeatability/MLB_E2_jetson_infer_results.tar.gz", "ref_cpu_infer", "infer",
     "J-I-CPU", "runs of the entry"),
    ("data/raw/b1_build_agreement/MLB_B1_pi_train_results.tar.gz", "ref_archived_train", "train",
     "P-U-1.5", "archived Pi executable at 1.5 GHz, by SHA256"),
    ("data/raw/b1_build_agreement/MLB_B1_pi_infer_results.tar.gz", "ref_archived_infer", "infer",
     "P-I-1.5", "archived Pi executable at 1.5 GHz, by SHA256"),
]
g = lambda n: n * U / (1 - n * U)   # noqa: E731
inf = lambda a: float(np.abs(np.atleast_2d(a)).sum(axis=1).max())   # noqa: E731  (infinity norm, max row sum)


def operands(tar, top):
    ops = {}
    for name, digest in OPERAND_HASHES.items():
        data = tar.extractfile(f"{top}/operands/{name}").read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{top}/operands/{name} differs from the canonical operand")
        ops[name] = np.frombuffer(data, dtype="<f4").astype(np.float64)
    return dict(X=ops["X.f32le.bin"].reshape(B, D), Y=ops["Y.f32le.bin"].reshape(B, H),
                W0=ops["W0.f32le.bin"].reshape(D, H), WI=ops["W_infer.f32le.bin"].reshape(D, H),
                XB=ops["X_infer_bank.f32le.bin"].reshape(K, 1, D), eta=float(ops["eta_eff.f32le.bin"][0]))


def check_train(o, w1):
    X, Y, W0, eta = o["X"], o["Y"], o["W0"], o["eta"]
    R = X @ W0 - Y
    ref = W0 - eta * (X.T @ R)
    aX = np.abs(X)
    BR = g(D + 1) * (aX @ np.abs(W0) + np.abs(Y))
    BW = eta * (aX.T @ BR) + g(B + 2) * (np.abs(W0) + eta * (aX.T @ (np.abs(R) + BR)))
    err = np.abs(w1 - ref)
    # error budget of W0 - eta X^T (X W0 - Y): forward product (k = D), gradient product (k = B), subtraction
    scale = U * (inf(W0) + eta * (B * inf(X.T) * inf(R) + inf(X.T) * (D * inf(X) * inf(W0) + inf(Y))))
    return float((err / BW).max()), float(inf(w1 - ref) / scale)


def check_infer(o, y):
    ref = o["XB"] @ o["WI"]
    bound = g(D) * (np.abs(o["XB"]) @ np.abs(o["WI"]))
    err = np.abs(y - ref)
    normwise = max(inf(y[k] - ref[k]) / (U * D * inf(o["XB"][k]) * inf(o["WI"])) for k in range(K))
    return float((err / bound).max()), float(normwise)


def main():
    rows = []
    for archive, prefix, mode, entries, how in SOURCES:
        with tarfile.open(ROOT / archive) as tar:
            top = tar.getnames()[0].split("/")[0]
            o = operands(tar, top)
            suffix = "_first.bin" if mode == "train" else "_final.bin"
            files = [n for n in tar.getnames() if n.split("/")[-1].startswith(prefix + "_N") and n.endswith(suffix)
                     and "/block_" in n]
            comp, norm, finite = [], [], True
            for n in files:
                a = np.frombuffer(tar.extractfile(n).read(), dtype="<f4").astype(np.float64)
                a = a.reshape(D, H) if mode == "train" else a.reshape(K, 1, H)
                finite &= bool(np.isfinite(a).all())
                c, w = check_train(o, a) if mode == "train" else check_infer(o, a)
                comp.append(c)
                norm.append(w)
        rows.append(dict(entries=entries, implementation=prefix, operation="update" if mode == "train" else "inference",
                         outputs_checked=len(files), all_finite=finite, componentwise_max=f"{max(comp):.3g}",
                         componentwise_valid=max(comp) <= 1, normwise_max=f"{max(norm):.3g}",
                         normwise_below_hpl_default_16=max(norm) <= 16, archive=archive, link=how))
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"{'entries':34s} {'outputs':>7s} {'componentwise':>14s} {'normwise':>9s}")
    for r in rows:
        print(f"{r['entries']:34s} {r['outputs_checked']:7d} {r['componentwise_max']:>14s} {r['normwise_max']:>9s}")


if __name__ == "__main__":
    sys.exit(main())
