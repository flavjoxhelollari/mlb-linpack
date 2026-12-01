# S1 amendment 1: CPU candidates run in PyTorch

Dated 18 November 2026, before any S1 data. Covered by SHA256 at every launch with the frozen protocol.

## What happened

The first smoke launch stopped while writing the reference detections. ONNX Runtime 1.19.2 aborts on
the Jetson in 10 W mode (`stl_vector.h` assertion `__n < this->size()`) while it creates the CPU
session. Version 1.20.1 aborts the same way. Cores 4 to 7 are offline in that mode, the likely cause.
No detection, timing or energy value was produced. That folder is kept as `MLB_S1_failed_ort` and is
not analysed.

## Change

1. `make_torchscript.py`, run once on the Jetson, converts the bench ONNX file (`yolo11n_b1.onnx`) to
   PyTorch with onnx2torch and traces it to TorchScript on one calibration image. torchvision is not
   installed on the board. onnx2torch needs it only for NMS and RoiAlign, which YOLO11n does not contain,
   so a stand-in that raises on use replaces it during the conversion.
2. The conversion is accepted only if the reloaded file reproduces the converted model (max abs
   difference at most 1e-4) and its detections on calibration images 0 to 9 agree with the bench TensorRT
   FP32 engine at 0.98 or more (the gpu gate). The file, its record and their SHA256 are frozen with the
   other assets at the first launch, and every launch checks that the record matches the ONNX file, the
   engine and the TorchScript file.
3. Candidates cpu1 and cpu4 and the reference run load that file in PyTorch on the CPU
   (`torch.set_num_threads` 1 or 4, one interop thread, inference mode). Cores, image handling,
   postprocessing, quality gates, acquisition, schedule and design check are unchanged.

## Consequences

- The CPU runtime is PyTorch, as in T1, instead of ONNX Runtime. S1 compares PyTorch CPU on 1 and 4
  threads with TensorRT on the GPU.
- The reference and the CPU candidates run the same file, so the cpu1 and cpu4 gates check only thread
  count effects. The gpu gate compares TensorRT with the converted model, which also checks the
  conversion on every scored gpu process.
- The bench mAP50-95 of 38.81 was measured with ONNX Runtime on another machine. It is not remeasured
  here. Agreement with the TensorRT engine is the quality link to the bench model.
