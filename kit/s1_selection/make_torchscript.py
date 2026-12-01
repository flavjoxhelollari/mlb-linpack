#!/usr/bin/env python3
"""S1 amendment 1: convert the bench ONNX model to TorchScript once, on the Jetson, and check it.

ONNX Runtime aborts on this board in 10 W mode (cores 4 to 7 offline), so the CPU candidates run the
same ONNX graph in PyTorch. onnx2torch converts it; torch.jit.trace on one real image makes a TorchScript
file that loads with PyTorch alone. onnx2torch imports torchvision only for the NMS and RoiAlign
converters, which YOLO11n does not use, and torchvision is not installed on the board, so a stand-in
module that raises on use takes its place during the conversion.

Checks, all on calibration images 0 to 9, before the file is accepted:
  1. the reloaded TorchScript file reproduces the converted model (max abs difference <= 1e-4)
  2. the TorchScript output agrees with the bench TensorRT FP32 engine built from the same ONNX file:
     detection agreement (same matching as the quality gate) at least 0.98, the gpu gate
  3. (amendment 2) both give at least 20 detections on the 10 images, two per image
Writes the TorchScript file and a record (hashes, versions, differences, agreement) beside it.
Usage: PYTHONPATH=~/s1_pkgs/o2t python3 make_torchscript.py
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
BENCH = Path.home() / "bench"
ONNX = BENCH / "onnx" / "yolo11n_b1.onnx"
ENGINE = BENCH / "engines" / "yolo11n_fp32_b1.engine"
IMAGES, META = BENCH / "acc" / "coco_val_640.u8", BENCH / "acc" / "coco_val_meta.json"
OUT = Path.home() / "s1_assets" / "yolo11n_b1_torchscript.pt"
RECORD = OUT.with_suffix(".json")
N_CHECK, SIDE = 10, 640
MIN_DETECTIONS = 2 * N_CHECK   # amendment 2: two empty outputs agree perfectly, so require real detections


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def torchvision_standin():
    def unavailable(*_a, **_k):
        raise NotImplementedError("torchvision is not installed; YOLO11n should not need it")
    tv, ops = types.ModuleType("torchvision"), types.ModuleType("torchvision.ops")
    ops.nms = ops.box_convert = ops.roi_align = unavailable
    tv.ops = ops
    sys.modules.setdefault("torchvision", tv)
    sys.modules.setdefault("torchvision.ops", ops)


def trt_runner(path):
    import tensorrt as trt
    import torch
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(path.read_bytes())
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inp = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
    outn = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
    d_in = torch.empty((1, 3, SIDE, SIDE), dtype=torch.float32, device="cuda")
    d_out = torch.empty(tuple(engine.get_tensor_shape(outn)), dtype=torch.float32, device="cuda")
    context.set_tensor_address(inp, d_in.data_ptr())
    context.set_tensor_address(outn, d_out.data_ptr())
    stream = torch.cuda.Stream()

    def run(x):
        d_in.copy_(torch.from_numpy(x))
        context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return d_out[0].cpu().numpy()
    return run, trt.__version__


def main():
    torchvision_standin()
    import numpy as np
    import onnx
    import onnx2torch
    import torch
    sys.path.insert(0, str(HERE))
    import s1_worker
    import yolo_post

    torch.set_num_threads(4)
    meta = json.load(open(META))
    data = np.memmap(IMAGES, dtype=np.uint8, mode="r", shape=(len(meta["images"]), SIDE, SIDE, 3))  # amendment 2
    xs = [np.ascontiguousarray(data[k].transpose(2, 0, 1), dtype=np.float32)[None] * np.float32(1 / 255)
          for k in range(N_CHECK)]

    model = onnx2torch.convert(onnx.load(str(ONNX))).eval()
    with torch.inference_mode():
        traced = torch.jit.trace(model, torch.from_numpy(xs[0]), check_trace=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    traced.save(str(tmp))
    loaded = torch.jit.load(str(tmp), map_location="cpu").eval()

    diff_converted, ts_out = 0.0, []
    with torch.inference_mode():
        for x in xs:
            a = model(torch.from_numpy(x))[0].numpy()
            b = loaded(torch.from_numpy(x))[0].numpy()
            if b.shape != (s1_worker.NO, s1_worker.ANCHORS):
                raise SystemExit(f"FAIL: output shape {b.shape}")
            diff_converted = max(diff_converted, float(np.abs(a - b).max()))
            ts_out.append(b)

    run_trt, trt_version = trt_runner(ENGINE)
    ts_dets, trt_dets, diff_trt = [], [], 0.0
    for k, (x, b) in enumerate(zip(xs, ts_out)):
        c = run_trt(x)
        diff_trt = max(diff_trt, float(np.abs(b - c).max()))
        img = meta["images"][k]
        ts_dets += yolo_post.image_detections(b, img, meta["cat_ids"], conf=s1_worker.CONF, iou=s1_worker.IOU)
        trt_dets += yolo_post.image_detections(c, img, meta["cat_ids"], conf=s1_worker.CONF, iou=s1_worker.IOU)
    agree = s1_worker.agreement(trt_dets, ts_dets)

    record = dict(onnx=str(ONNX), onnx_sha256=sha(ONNX), engine=str(ENGINE), engine_sha256=sha(ENGINE),
                  torchscript_sha256=sha(tmp), check_images=[0, N_CHECK - 1],
                  max_abs_diff_torchscript_vs_converted=diff_converted, max_abs_diff_torchscript_vs_trt=diff_trt,
                  detections_torchscript=len(ts_dets), detections_trt=len(trt_dets), agreement_trt_vs_torchscript=agree,
                  versions=dict(torch=torch.__version__, onnx=onnx.__version__, numpy=np.__version__,
                                onnx2torch=importlib.metadata.version("onnx2torch"), tensorrt=trt_version),
                  python=sys.executable)
    print(json.dumps(record, indent=1))
    if diff_converted > 1e-4:
        raise SystemExit(f"FAIL: TorchScript differs from the converted model by {diff_converted:.3g}")
    if min(len(ts_dets), len(trt_dets)) < MIN_DETECTIONS:
        raise SystemExit(f"FAIL: {len(ts_dets)} TorchScript and {len(trt_dets)} TensorRT detections on {N_CHECK} images,"
                         f" fewer than {MIN_DETECTIONS}: the images are not being read as COCO photographs")
    if agree < 0.98:
        raise SystemExit(f"FAIL: agreement with the TensorRT engine {agree:.4f} < 0.98")
    tmp.replace(OUT)
    RECORD.write_text(json.dumps(record, indent=1))
    print(f"OK {OUT}\nsha256 {record['torchscript_sha256']}")


if __name__ == "__main__":
    main()
