# S1 amendment 2: image layout, detection floors, TensorRT environment

Dated 18 November 2026, before any S1 data. Covered by SHA256 at every launch with the frozen protocol
and amendment 1.

## What happened

The second smoke launch (after amendment 1) wrote reference detections and then stopped at the gpu warm
up process. No process was scored. Two faults:

1. Image layout. The protocol and the worker read `coco_val_640.u8` as 500 x 3 x 640 x 640 (NCHW). The
   bench writes and reads it as 500 x 640 x 640 x 3 (`ml2p-bench/setup/models/onnx.py`, lines 462, 536
   and 555), so every process ran on scrambled pixels. The reference found 10 objects in 356 images, most
   of them low score boxes covering the whole frame. A diagnostic on images 0 to 9 gave 0 detections
   (mean top score 0.019) for the NCHW reading and 50 detections (mean top score 0.778) for the bench
   reading.
2. The amendment 1 conversion check passed on those scrambled images because TensorRT and TorchScript
   both found almost nothing, and agreement between two empty outputs is 1.
3. The gpu process did not start: TensorRT refuses an engine at execution when `NVIDIA_TF32_OVERRIDE`
   is set and it was not set at build ("Inconsistent setting of NVIDIA_TF32_OVERRIDE env var at build -1
   and at execution 0"). The launcher set it to 0.

That folder is kept as `MLB_S1_failed_layout` and is not analysed.

## Change

1. The worker and `make_torchscript.py` read the images as the bench does: N x 640 x 640 x 3, transposed
   to channels first, channel order as stored, scaled by 1/255. This replaces "uint8 NCHW" in the
   protocol's task section.
2. Detection floors. `make_torchscript.py` accepts the conversion only if TorchScript and TensorRT each
   give at least 20 detections on images 0 to 9. The reference run must give at least two detections per
   image on the calibration images and on the validation images, or the launch stops.
3. The launcher removes `NVIDIA_TF32_OVERRIDE` from the environment of every process. TF32 stays off
   through the engine's build flags. The CPU candidates do not use TF32.
4. `make_torchscript.py` is run again on the corrected images before the next launch. The graph it traces
   does not depend on the input values. The rerun repeats the checks on real photographs.

Candidates, cores, postprocessing, quality gates, acquisition, schedule and design check are unchanged.

## Limits of the floors

The floors catch an input that gives almost no detections, the failure seen here. They do not check
detection accuracy, which needs the COCO annotations that are not on the board. Agreement with the
TensorRT engine and the bench record remain the link to the bench mAP.
