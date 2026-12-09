#!/usr/bin/env python3
"""FP32 correctness check against FP64, component by component, with a priori rounding bounds.

training : the one-step W1 written by the benchmark (from W0) must satisfy
           |W1 - W1_64| <= B_W, where
           B_R = g(D+1) (|X||W0| + |Y|)
           B_W = eta |X|^T B_R + g(B+2) (|W0| + eta |X|^T (|R_64| + B_R))
           and the run's final W must be finite and, for EXP006, within 1e-4 (relative Frobenius) of W*;
           for ladder shapes (dims.txt present; possibly rank-deficient) the training loss must fall from W0.
inference: each of the 16 bank outputs must satisfy |y - y_64| <= g(D) |x||W_infer|.
g(n) = n u / (1 - n u), u = 2^-24.
"""
import numpy as np
from pathlib import Path

B, D, H, K = 256, 18, 32, 16   # EXP006 defaults; ladder shapes read dims.txt
U = 2.0 ** -24
g = lambda n: n * U / (1 - n * U)


def load(opdir):
    dp = Path(opdir) / 'dims.txt'
    b, d, h, m, k = map(int, dp.read_text().split()) if dp.exists() else (B, D, H, 1, K)
    f = lambda n, s: np.fromfile(Path(opdir) / n, dtype='<f4').reshape(s).astype(np.float64)
    ops = dict(X=f('X.f32le.bin', (b, d)), Y=f('Y.f32le.bin', (b, h)), W0=f('W0.f32le.bin', (d, h)),
               WI=f('W_infer.f32le.bin', (d, h)), XB=f('X_infer_bank.f32le.bin', (k, m, d)),
               eta=float(np.fromfile(Path(opdir) / 'eta_eff.f32le.bin', dtype='<f4')[0]),
               dims=dict(B=b, D=d, H=h, M=m, K=k), ladder=dp.exists())
    ops['flops'] = dict(train=4 * b * d * h + b * h + 2 * d * h, infer=2 * m * d * h)
    if not ops['ladder']:
        ops['Wstar'] = np.linalg.lstsq(ops['X'], ops['Y'], rcond=None)[0]
    return ops


def check_train(ops, w1_path, final_path):
    X, Y, W0, eta = ops['X'], ops['Y'], ops['W0'], ops['eta']
    w1 = np.fromfile(w1_path, dtype='<f4').reshape(W0.shape).astype(np.float64)
    R = X @ W0 - Y
    W1 = W0 - eta * (X.T @ R)
    aX = np.abs(X)
    b, d, h = ops['dims']['B'], ops['dims']['D'], ops['dims']['H']
    BR = g(d + 1) * (aX @ np.abs(W0) + np.abs(Y))
    BW = eta * (aX.T @ BR) + g(b + 2) * (np.abs(W0) + eta * (aX.T @ (np.abs(R) + BR)))
    err = np.abs(w1 - W1)
    ok_step = bool(np.all(np.isfinite(w1)) and np.all(err <= BW))
    wf = np.fromfile(final_path, dtype='<f4').reshape(W0.shape).astype(np.float64)
    if ops['ladder']:   # loss must fall from W0 (valid for rank-deficient shapes)
        loss = lambda W: float(np.linalg.norm(X @ W - Y))
        rel = loss(wf) / loss(W0); ok_final = bool(np.all(np.isfinite(wf)) and rel < 1.0)
    else:
        rel = float(np.linalg.norm(wf - ops['Wstar']) / np.linalg.norm(ops['Wstar']))
        ok_final = bool(np.all(np.isfinite(wf)) and rel <= 1e-4)
    return dict(valid=ok_step and ok_final, step_max_err_over_bound=float((err / BW).max()), final_rel_to_Wstar=rel)


def check_infer(ops, out_path):
    XB, WI = ops['XB'], ops['WI']
    d = ops['dims']['D']
    y = np.fromfile(out_path, dtype='<f4').reshape(XB.shape[0], XB.shape[1], WI.shape[1]).astype(np.float64)
    ref = XB @ WI
    bound = g(d) * (np.abs(XB) @ np.abs(WI))
    err = np.abs(y - ref)
    return dict(valid=bool(np.all(np.isfinite(y)) and np.all(err <= bound)),
                step_max_err_over_bound=float((err / bound).max()), final_rel_to_Wstar=float('nan'))


if __name__ == '__main__':
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument('--operands', required=True); ap.add_argument('--mode', required=True, choices=['train', 'infer'])
    ap.add_argument('--output', required=True); ap.add_argument('--w1')
    a = ap.parse_args(); ops = load(a.operands)
    r = check_train(ops, a.w1, a.output) if a.mode == 'train' else check_infer(ops, a.output)
    print(json.dumps(r)); raise SystemExit(0 if r['valid'] else 3)
