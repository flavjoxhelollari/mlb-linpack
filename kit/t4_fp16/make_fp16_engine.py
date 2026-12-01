#!/usr/bin/env python3
"""T4: build the YOLO11n TensorRT FP16 engine from the bench ONNX file (PROTOCOL_T4.md).

FP16 kernels allowed (BuilderFlag.FP16), TF32 off, batch 1, static 1 x 3 x 640 x 640 input, FP32 input and
output tensors so that the S1 and T2 workers run it unchanged. Layer information is kept (DETAILED) so the
record shows how many layers TensorRT actually placed in FP16. The launcher removes NVIDIA_TF32_OVERRIDE
from the environment, as for every S1 process (AMENDMENT_S1_2.md).

Usage: make_fp16_engine.py ONNX ENGINE_OUT RECORD_JSON
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import tensorrt as trt


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    onnx, engine_out, record_out = map(Path, sys.argv[1:4])
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    major = int(trt.__version__.split(".")[0])
    flags = 0 if major >= 10 else 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx.read_bytes()):
        raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    inputs = [network.get_input(i) for i in range(network.num_inputs)]
    if len(inputs) != 1 or tuple(inputs[0].shape) != (1, 3, 640, 640):
        raise RuntimeError(f"Unexpected input {[(t.name, tuple(t.shape)) for t in inputs]}")
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    start = time.monotonic()
    blob = builder.build_serialized_network(network, config)
    seconds = time.monotonic() - start
    if blob is None:
        raise RuntimeError("TensorRT returned no engine")
    engine_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = engine_out.with_suffix(".building")
    tmp.write_bytes(bytes(blob))
    tmp.replace(engine_out)
    engine = trt.Runtime(logger).deserialize_cuda_engine(engine_out.read_bytes())
    io = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        io[name] = dict(mode=str(engine.get_tensor_mode(name)), dtype=str(engine.get_tensor_dtype(name)),
                        shape=list(engine.get_tensor_shape(name)))
    if any("FLOAT" not in v["dtype"] or "HALF" in v["dtype"] for v in io.values()):
        raise RuntimeError(f"Input and output tensors must stay FP32: {io}")
    precisions = Counter()
    try:
        info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
        for layer in info.get("Layers", []):
            if isinstance(layer, dict):
                outs = layer.get("Outputs", [])
                fmt = outs[0].get("Format/Datatype", "unknown") if outs and isinstance(outs[0], dict) else "unknown"
                precisions["FP16" if "Half" in fmt or "FP16" in fmt else "FP32" if "Float" in fmt or "FP32" in fmt
                           else "other"] += 1
    except Exception as error:  # the record says why the layer summary is missing
        precisions["inspector_error: " + str(error)[:80]] += 1
    record = dict(onnx=str(onnx), onnx_sha256=sha(onnx), engine=str(engine_out), engine_sha256=sha(engine_out),
                  tensorrt=trt.__version__, flags=["FP16", "no TF32"], profiling_verbosity="DETAILED",
                  build_seconds=seconds, io=io, layer_output_precision=dict(precisions),
                  utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    record_out.write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    if precisions.get("FP16", 0) == 0 and precisions.get("FP32", 0) > 0:
        raise RuntimeError("TensorRT placed no layer in FP16. The engine would not test reduced precision.")


if __name__ == "__main__":
    main()
