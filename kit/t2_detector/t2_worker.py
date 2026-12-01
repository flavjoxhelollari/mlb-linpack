#!/usr/bin/env python3
"""T2 worker: one process of a rung below the YOLO11n task (PROTOCOL_T2.md).

  layer      the largest YOLO11n convolution alone: 64 to 64 channels, 3 x 3, stride 1, padding 1, bias,
             input 1 x 64 x 80 x 80, FP32, seeded operands, executed COUNT times
               cpu1, cpu4  PyTorch CPU conv2d, 1 or 4 intra-op threads
               gpu         PyTorch CUDA conv2d (cuDNN), TF32 off, one synchronization after the loop
  synthetic  the task's model call COUNT times on one seeded input in [0, 1], batch 1, without reading
             images, preprocessing or postprocessing
               cpu1, cpu4  the S1 TorchScript file, 1 or 4 threads
               gpu         the S1 TensorRT FP32 engine, host to device copy, execute, synchronize, copy back
  synref     unscored: one synthetic inference by cpu4, saved as the synthetic reference output
Quality: the last output against the reference (float64 convolution for layer, synref for synthetic),
relative L2 error at most 1e-4 for layer and 1e-3 (CPU) or 1e-2 (GPU) for synthetic.
Usage: t2_worker.py RUNG CANDIDATE COUNT INPUTS_JSON OUT_JSON
"""
import json
import sys
import time

T_START = time.monotonic_ns()
import numpy as np  # noqa: E402

SIDE = 640
LAYER = dict(c_in=64, c_out=64, k=3, h=80, w=80, seed=20261123)
TOL = {"layer": {"cpu1": 1e-4, "cpu4": 1e-4, "gpu": 1e-4}, "synthetic": {"cpu1": 1e-3, "cpu4": 1e-3, "gpu": 1e-2}}


def layer_operands():
    rng = np.random.RandomState(LAYER["seed"])
    x = rng.uniform(-1, 1, (1, LAYER["c_in"], LAYER["h"], LAYER["w"])).astype(np.float32)
    fan_in = LAYER["c_in"] * LAYER["k"] ** 2
    w = (rng.standard_normal((LAYER["c_out"], LAYER["c_in"], LAYER["k"], LAYER["k"])) * np.sqrt(2 / fan_in)).astype(np.float32)
    b = (rng.standard_normal(LAYER["c_out"]) * 0.1).astype(np.float32)
    return x, w, b


def layer_reference():
    """float64 convolution by im2col, the layer reference output (1, 64, 80, 80)."""
    x, w, b = (a.astype(np.float64) for a in layer_operands())
    k, h, wd = LAYER["k"], LAYER["h"], LAYER["w"]
    xp = np.pad(x[0], ((0, 0), (1, 1), (1, 1)))
    cols = np.stack([xp[:, i:i + h, j:j + wd] for i in range(k) for j in range(k)], axis=1)  # c_in, k*k, h, w
    out = w.reshape(LAYER["c_out"], -1) @ cols.reshape(-1, h * wd) + b[:, None]
    return out.reshape(1, LAYER["c_out"], h, wd)


def synthetic_input():
    return np.random.RandomState(LAYER["seed"] + 1).uniform(0, 1, (1, 3, SIDE, SIDE)).astype(np.float32)


def rel(a, ref):
    a, ref = np.asarray(a, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(a - ref) / np.linalg.norm(ref))


def main():
    rung, cand, count, inputs, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
    cfg = json.load(open(inputs))
    import torch
    if cand in ("cpu1", "cpu4"):
        torch.set_num_threads(1 if cand == "cpu1" else 4)
        torch.set_num_interop_threads(1)
    elif cand != "gpu":
        raise ValueError(cand)
    if rung == "synref" and cand != "cpu4":
        raise ValueError("synref runs on cpu4")

    if rung == "layer":
        x, w, b = layer_operands()
        dev = "cuda" if cand == "gpu" else "cpu"
        if dev == "cuda":
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        tx, tw, tb = (torch.from_numpy(a).to(dev) for a in (x, w, b))
        conv = torch.nn.functional.conv2d
        sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
        with torch.inference_mode():
            y = conv(tx, tw, tb, padding=1)     # one untimed execution, initializes the library
            sync()
            ready = time.monotonic_ns()
            loop_start = time.monotonic_ns()
            for _ in range(count):
                y = conv(tx, tw, tb, padding=1)
            sync()
            loop_end = time.monotonic_ns()
        last = y.cpu().numpy()
        reference = np.load(cfg["layer_reference"])
    else:
        x = synthetic_input()
        if cand == "gpu":
            import tensorrt as trt
            runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
            with open(cfg["engine"], "rb") as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            context = engine.create_execution_context()
            names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
            inp = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
            outn = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
            d_in = torch.empty((1, 3, SIDE, SIDE), dtype=torch.float32, device="cuda")
            d_out = torch.empty(tuple(engine.get_tensor_shape(outn)), dtype=torch.float32, device="cuda")
            context.set_tensor_address(inp, d_in.data_ptr())
            context.set_tensor_address(outn, d_out.data_ptr())
            stream = torch.cuda.Stream()

            def infer(a):
                d_in.copy_(torch.from_numpy(a), non_blocking=False)
                context.execute_async_v3(stream.cuda_stream)
                stream.synchronize()
                return d_out[0].cpu().numpy()
            sync = torch.cuda.synchronize
        else:
            model = torch.jit.load(cfg["torchscript"], map_location="cpu").eval()

            def infer(a):
                with torch.inference_mode():
                    return model(torch.from_numpy(a))[0].numpy()
            sync = lambda: None  # noqa: E731
        ready = time.monotonic_ns()
        n = 1 if rung == "synref" else count
        loop_start = time.monotonic_ns()
        for _ in range(n):
            last = infer(x)
        sync()
        loop_end = time.monotonic_ns()
        if rung == "synref":
            np.save(cfg["synthetic_reference_out"], last)
            json.dump(dict(rung=rung, candidate=cand, start_ns=T_START, ready_ns=ready, loop_start_ns=loop_start,
                           loop_end_ns=loop_end, shape=list(last.shape)), open(out, "w"))
            return
        reference = np.load(cfg["synthetic_reference"])
    if last.shape != reference.shape or not np.all(np.isfinite(last)):
        raise ValueError(f"output shape {last.shape} or nonfinite values")
    error = rel(last, reference)
    json.dump(dict(rung=rung, candidate=cand, count=count, start_ns=T_START, ready_ns=ready, loop_start_ns=loop_start,
                   loop_end_ns=loop_end, relative_error=error, tolerance=TOL[rung][cand],
                   torch=torch.__version__, threads=torch.get_num_threads()), open(out, "w"))


if __name__ == "__main__":
    main()
