#!/usr/bin/env python3
"""S1 worker: one deployment of the YOLO11n detector in one process (PROTOCOL_S1_CALIBRATION.md).

A newly launched process detects objects in Q COCO val2017 images, one at a time (batch 1), and exits:
  cpu1   PyTorch CPU, the bench ONNX graph as TorchScript, 1 thread (the launcher pins it to core 0)
  cpu4   PyTorch CPU, the same TorchScript file, 4 threads (cores 0 to 3, every core online at 10 W)
  gpu    TensorRT 10 FP32 engine (TF32 off), device buffers from PyTorch (core 0)
Every candidate runs the same preprocessed images (uint8 NHWC transposed to NCHW, x / 255) and the same postprocessing
(yolo_post.image_detections at the deployment threshold, confidence 0.25, IoU 0.7). Quality: the
detections are matched to the reference detections (same class, IoU >= 0.9) and the agreement
2 x matched / (ours + reference) is reported. The reference run (mode "reference") writes them.
Usage: s1_worker.py CANDIDATE Q FIRST_IMAGE INPUTS_JSON OUT_JSON [REFERENCE_JSON]
"""
import json
import sys
import time

T_START = time.monotonic_ns()
import numpy as np  # noqa: E402

import yolo_post  # noqa: E402

CONF, IOU = 0.25, 0.7
SIDE, NO, ANCHORS = 640, 84, 8400


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    h = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = w * h
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def agreement(ours, ref):
    """2 x matched / (len(ours) + len(ref)) over all images; greedy by score, same class, IoU >= 0.9."""
    by_img = {}
    for d in ref:
        by_img.setdefault(d["image_id"], []).append(d)
    matched = 0
    for d in sorted(ours, key=lambda x: -x["score"]):
        cands = [r for r in by_img.get(d["image_id"], []) if r["category_id"] == d["category_id"] and not r.get("_m")]
        best = max(cands, key=lambda r: iou(d["bbox"], r["bbox"]), default=None)
        if best is not None and iou(d["bbox"], best["bbox"]) >= 0.9:
            best["_m"] = True
            matched += 1
    total = len(ours) + len(ref)
    return 1.0 if total == 0 else 2 * matched / total


def main():
    cand, q, first, inputs, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    reference = sys.argv[6] if len(sys.argv) > 6 else None
    cfg = json.load(open(inputs))
    meta = json.load(open(cfg["meta"]))
    images = meta["images"][first:first + q]
    if len(images) != q:
        raise ValueError(f"images {first} to {first + q} are not all in the metadata")
    # amendment 2: the bench stores the letterboxed images as N x 640 x 640 x 3 (its onnx.py reader)
    data = np.memmap(cfg["images_u8"], dtype=np.uint8, mode="r", shape=(len(meta["images"]), SIDE, SIDE, 3))

    if cand in ("cpu1", "cpu4", "reference"):
        import torch  # amendment 1: the bench ONNX graph as TorchScript (ONNX Runtime aborts with offline cores)
        torch.set_num_threads(1 if cand == "cpu1" else 4)
        torch.set_num_interop_threads(1)
        model = torch.jit.load(cfg["torchscript"], map_location="cpu").eval()

        def infer(x):
            with torch.inference_mode():
                return model(torch.from_numpy(x))[0].numpy()
        ready = time.monotonic_ns()
        sync = lambda: None  # noqa: E731
    elif cand == "gpu":
        import tensorrt as trt
        import torch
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

        def infer(x):
            d_in.copy_(torch.from_numpy(x), non_blocking=False)
            context.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            return d_out[0].cpu().numpy()
        sync = torch.cuda.synchronize
        ready = time.monotonic_ns()
    else:
        raise ValueError(cand)

    dets = []
    loop_start = time.monotonic_ns()
    for k, img in enumerate(images):
        x = np.ascontiguousarray(data[first + k].transpose(2, 0, 1), dtype=np.float32)[None] * np.float32(1 / 255)
        pred = infer(x)
        if pred.shape != (NO, ANCHORS):
            raise ValueError(f"output shape {pred.shape}")
        dets += yolo_post.image_detections(pred, img, meta["cat_ids"], conf=CONF, iou=IOU)
    sync()
    loop_end = time.monotonic_ns()
    record = dict(candidate=cand, q=q, first=first, start_ns=T_START, ready_ns=ready, loop_start_ns=loop_start,
                  loop_end_ns=loop_end, detections=len(dets))
    if cand == "reference":
        record["detections_list"] = dets
    elif reference:
        ref = [d for d in json.load(open(reference)) if d["image_id"] in {i["id"] for i in images}]
        record["reference_detections"] = len(ref)
        record["agreement"] = agreement(dets, ref)
    json.dump(record, open(out, "w"))


if __name__ == "__main__":
    main()
