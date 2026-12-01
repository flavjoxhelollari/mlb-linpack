# PROTOCOL S1, calibration phase: does an energy forecast choose differently?

Frozen 18 November 2026, before any S1 data. Covered by SHA256 at every launch: `s1_worker.py`,
`yolo_post.py`, `analyze_s1.py` and this file. Replaces the open items of `PROTOCOL_S1_DRAFT.md` for the
calibration phase. The validation phase gets its own protocol, frozen only after the design check.

## Question

T1 tested whether a reference transfers to its own task. S1 asks whether choosing an implementation by
an energy forecast saves gross energy on a different task, against every fixed rule and against a timing
rule, at matched detection quality. This phase answers only the prior question: from calibration data
alone, does the forecast choose differently from those rules at all?

## Task

- Detector: YOLO11n (Ultralytics release v8.3.0, `yolo11n.pt` SHA256 `0ebbc80d...`), exported to ONNX
  opset 17 and built as a TensorRT FP32 engine (TF32 off, batch 1) by the lab bench in `~/bench`. The
  SHA256 of the ONNX file, the engine, the image file and its metadata are frozen at the first launch.
- Images: the bench's 500 COCO val2017 images, letterboxed to 640 x 640, uint8 NCHW, scaled by 1/255.
  Calibration uses images 0 to 99. Images 244 to 499 are reserved for validation and are used here only
  by the reference run.
- Postprocessing: `yolo_post.py` of the bench (the Ultralytics validator procedure), at the deployment
  threshold, confidence 0.25 and IoU 0.7, inside every process. The bench records mAP50-95 38.81 for the
  ONNX model on the 500 images at the validator threshold.
- A deployment is one newly launched process that detects objects in Q images one at a time and exits.

## Candidates

| Name | Runtime | Threads and cores |
|---|---|---|
| cpu1 | ONNX Runtime 1.19.2, CPU execution provider | 1 intra-op thread, core 0 |
| cpu4 | ONNX Runtime 1.19.2, CPU execution provider | 4 intra-op threads, cores 0 to 3 (all cores online at 10 W) |
| gpu | TensorRT 10.3 FP32 engine, buffers from PyTorch | core 0 |

Three candidates give the timing rule room to disagree with energy: cpu4 is expected to be faster than
cpu1 but not necessarily cheaper.

## Quality

A reference run (cpu4, unscored, once) writes detections for the calibration and validation images.
Every scored process matches its detections to the reference (same class, IoU at least 0.9, greedy by
score) and reports agreement 2 x matched / (own + reference). A process counts only with agreement at
least 0.99 (cpu1, cpu4) or 0.98 (gpu). A failed gate fails the block attempt.

## Acquisition

`../run.py` machinery as in T1: Jetson Orin NX at 10 W (mode 1), `VDD_IN` at 100 ms, idle anchors (90 s
idle, 60 s tail), recovery 8 s, gap, temperature and drift limits, net and gross energy per process window
from launch to exit. External load rule of T1 amendment 4: at least one idle tail with cores 1 to 3 at or
below 3%, every idle tail and every cpu1 and gpu process at or below 10%. cpu4 processes use cores 1 to 3
by design and are exempt from the process rule. The operating system state is frozen with the inputs.
No other session may use the board during the campaign.

Every launch runs one discarded process of each candidate (warm up). A smoke block with short idle
windows comes first and is not scored. Then four blocks, each running every candidate at Q in {1, 8, 64}
in a seeded random order (seed 261118100 + block). A block that fails a check is repeated once.

## Design check (`analyze_s1.py`), from the four calibration blocks only

Per candidate, least squares fits of gross process energy and of process time on Q. At each validation
regime Q in {1, 2, 4, 8, 16, 64, 256}, equal weights:

- F, the energy forecast, chooses the candidate with the lowest predicted gross energy;
- the timing rule chooses the candidate with the lowest predicted time;
- the fixed rules always choose cpu1, cpu4 or gpu.

Verdict:

- `fixed_only` if F chooses one candidate at every regime: S1 cannot show a selection advantage over a
  fixed rule, and no validation time is spent on that claim.
- `timing_only` if F differs from every fixed rule but chooses exactly as the timing rule: validation could
  separate F from the fixed rules but not from timing. Recorded, and discussed before any validation.
- `validate` if F differs from every fixed rule and from the timing rule at one regime or more.

Also reported: predicted weighted decision cost of each rule, and regimes where F's predicted margin is
below 5% (near ties). The validation protocol (fresh boots, matched blocks at every regime, decision cost
against each rule with block and boot intervals, calibration cost) is written and frozen after this check.
