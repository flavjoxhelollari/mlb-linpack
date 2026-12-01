"""Isolated EXP006 worker. Each invocation writes one marker and FP32 outputs."""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"pi"))
import validate_outputs as validation

B, D, H, K = 256, 18, 32, 16


def store(path, data):
    np.asarray(data, dtype="<f4").tofile(path)


def model_inputs(ops):
    x = ops["X"]
    x_infer = ops["XB"].reshape(K, D)
    w1 = ops["W0"]
    w2 = ops["WI"][:3, :].T.copy() * .25
    labels = ops["Y"][:, :3].argmax(axis=1)
    return x, x_infer, w1, w2, labels


def full_prediction(x, w1, w2):
    return np.maximum(x @ w1, 0) @ w2


def full_loss_grad(x, w1, w2, labels):
    z1 = x @ w1
    hidden = np.maximum(z1, 0)
    logits = hidden @ w2
    shifted = logits - logits.max(axis=1, keepdims=True)
    prob = np.exp(shifted)
    norm = prob.sum(axis=1, keepdims=True)
    idx = np.arange(len(labels))
    loss = np.mean(np.log(norm[:, 0]) - shifted[idx, labels])
    prob /= norm
    prob[idx, labels] -= 1
    prob /= len(labels)
    return loss, x.T @ ((prob @ w2.T) * (z1 > 0)), hidden.T @ prob


def check_full(ops, mode, first, output):
    x, xb, w1, w2, labels = model_inputs(ops)
    final = np.fromfile(output, dtype="<f4").astype(np.float64)
    if mode == "infer":
        target = full_prediction(xb, w1, w2)
        z_bound = validation.g(D) * (abs(xb) @ abs(w1))
        bound = z_bound @ abs(w2) + validation.g(H) * ((abs(np.maximum(xb @ w1, 0)) + z_bound) @ abs(w2))
        err = float(np.max(np.abs(final.reshape(K, 3) - target) / np.maximum(bound, 1e-30)))
        return {"valid": bool(np.isfinite(err) and err <= 1), "fp64_error_over_bound": err}
    def split(weights):
        return weights[:D*H].reshape(D, H), weights[D*H:].reshape(H, 3)
    first = np.fromfile(first, dtype="<f4").astype(np.float64)
    loss0, dw1, dw2 = full_loss_grad(x, w1, w2, labels)
    target = np.r_[(w1 - .05*dw1).ravel(), (w2 - .05*dw2).ravel()]
    err = float(np.linalg.norm(first-target) / np.linalg.norm(target))
    loss, _, _ = full_loss_grad(x, *split(final), labels)
    return {"valid": bool(np.isfinite(final).all() and err <= 1e-5 and loss <= loss0 + 1e-10),
            "first_step_relative_error": err, "initial_loss_fp64": float(loss0), "final_loss_fp64": float(loss)}


def numpy_steps(ops, mode):
    x, y, initial, xb, wi, eta = (np.asarray(ops[k], dtype=np.float32)
                                 for k in ("X", "Y", "W0", "XB", "WI", "eta"))
    xt, xb, w = x.T, xb.reshape(K, D), initial.copy()
    residual, grad = np.empty((B, H), dtype=np.float32), np.empty_like(w)
    results = np.empty((K, H), dtype=np.float32)
    bank = list(xb)
    output_bank = list(results)
    def step(i):
        if mode == "train":
            np.matmul(x, w, out=residual)
            np.subtract(residual, y, out=residual)
            np.matmul(xt, residual, out=grad)
            np.multiply(grad, eta, out=grad)
            np.subtract(w, grad, out=w)
        else:
            np.matmul(bank[i % K], wi, out=output_bank[i % K])
    return step, lambda: np.copyto(w, initial), lambda: w.copy() if mode == "train" else results.copy(), lambda: None


def torch_steps(ops, mode, backend, full):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    cuda = backend in ("torch_cuda", "torch_graph")
    device = "cuda" if cuda else "cpu"
    def tensor(value):
        return torch.tensor(value, dtype=torch.float32, device=device)
    def sync():
        if cuda:
            torch.cuda.synchronize()
    graph_step = None
    if full:
        x_np, xb_np, w1_np, w2_np, label_np = model_inputs(ops)
        x, xb, w1, w2 = map(tensor, (x_np, xb_np, w1_np, w2_np))
        w1.requires_grad_(mode == "train")
        w2.requires_grad_(mode == "train")
        orig_w1, orig_w2 = w1.detach().clone(), w2.detach().clone()
        labels = torch.tensor(label_np, dtype=torch.long, device=device)
        opt = torch.optim.SGD((w1, w2), lr=.05, foreach=False)
        bank = list(xb.unbind())
        results = [None]*K
        def step(i):
            if mode == "train":
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy((x @ w1).relu() @ w2, labels)
                loss.backward()
                opt.step()
            else:
                k = i % K
                results[k] = (bank[k] @ w1).relu() @ w2
        def reset():
            with torch.no_grad():
                w1.copy_(orig_w1)
                w2.copy_(orig_w2)
        def output():
            if mode == "train":
                return torch.cat((w1.detach().flatten(), w2.detach().flatten())).cpu().numpy()
            return torch.stack(results).cpu().numpy()
    elif mode == "train":
        x, y, initial = map(tensor, (ops["X"], ops["Y"], ops["W0"]))
        w = initial.clone()
        xt = x.T
        eta = float(ops["eta"])
        def step(_):
            residual = x @ w - y
            w.addmm_(xt, residual, beta=1, alpha=-eta)
        def reset():
            w.copy_(initial)
        def output():
            return w.cpu().numpy().copy()
    else:
        w, xb = map(tensor, (ops["WI"], ops["XB"].reshape(K, D)))
        bank = list(xb.unbind())
        results = list(torch.empty((K, H), dtype=torch.float32, device=device).unbind())
        def step(i):
            k = i % K
            torch.matmul(bank[k], w, out=results[k])
        def output():
            return torch.stack(results).cpu().numpy()
        def reset():
            pass
    if backend == "torch_graph":
        # Warm libraries on a side stream before capturing dependent in-place updates.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for i in range(16):
                step(i)
        torch.cuda.current_stream().wait_stream(side)
        sync()
        reset()
        captured = []
        for start in range(0, K if mode == "infer" else 8, 8):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for i in range(start, start+8):
                    step(i)
            captured.append(graph)
        sync()
        reset()
        def graph_step(i):
            captured[(i//8) % len(captured)].replay()
    return step, reset, output, sync, graph_step


def onnx_steps(ops):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
    weight = numpy_helper.from_array(ops["WI"].astype(np.float32), name="weight")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weight"], ["y"])], "EXP006",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, D])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, H])], [weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    bank = [{"x": x} for x in ops["XB"].astype(np.float32)]
    outputs = [None]*K
    def step(i):
        k = i % K
        outputs[k], = session.run(["y"], bank[k])
    return step, lambda: None, lambda: np.concatenate(outputs), lambda: None


def run(a):
    ops = validation.load(a.operands)
    full = a.backend.startswith("full_")
    if a.backend == "numpy":
        step, reset, output, sync = numpy_steps(ops, a.mode)
        graph_step = None
    elif a.backend == "onnx":
        step, reset, output, sync = onnx_steps(ops)
        graph_step = None
    else:
        step, reset, output, sync, graph_step = torch_steps(ops, a.mode, a.backend.removeprefix("full_"), full)
    stride = 8 if graph_step else 1
    loop = graph_step or step
    if a.mode == "infer" and a.count % K:
        raise RuntimeError("Inference count must be a multiple of 16")
    if a.count % stride:
        raise RuntimeError("CUDA Graph count must be a multiple of eight")
    for i in range(0, a.warm, stride):
        loop(i)
        if (i+stride) % 8192 == 0:
            sync()
    sync()
    reset()
    if a.mode == "train":
        step(0)
        sync()
        store(a.first, output())
        reset()
    sync()
    start = time.monotonic_ns()
    for i in range(0, a.count, stride):
        loop(i)
        if (i+stride) % 8192 == 0:
            sync()
    sync()
    end = time.monotonic_ns()
    store(a.output, output())
    with open(a.marker, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "logical_ops", "start_mono_ns", "end_mono_ns"])
        w.writerow([a.id, a.count, start, end])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend")
    p.add_argument("mode", choices=("train", "infer"))
    for item in ("count", "warm"):
        p.add_argument(item, type=int)
    for item in ("operands", "id", "marker", "output", "first"):
        p.add_argument(item)
    run(p.parse_args())
