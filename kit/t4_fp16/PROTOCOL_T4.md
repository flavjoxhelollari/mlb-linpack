# PROTOCOL T4: YOLO11n on TensorRT FP16

Written 2026-11-30, before any T4 data. `run_t4.py` records the SHA256 of this file, the runner, the analysis
and the engine builder in `inputs.json` at the first launch and refuses to continue if any of them changes.

## Question

Every earlier measurement used FP32. The paper expects that FP16 on the Jetson lowers the energy of the model
call, leaves image reading and processing on the CPU unchanged, and so widens the gap between a synthetic
model call forecast and the task. T4 measures this on the same task, with FP32 and FP16 TensorRT in the same
blocks.

## Engine (build phase, unscored)

- Source: the bench ONNX file of S1 (`~/bench/onnx/yolo11n_b1.onnx`, hash checked).
- `make_fp16_engine.py`: TensorRT Python API, `BuilderFlag.FP16`, TF32 off, batch 1, static input
  1 x 3 x 640 x 640, FP32 input and output tensors, layer information kept. Built once, written to
  `~/t4_assets/yolo11n_fp16_b1.engine`, hash frozen in `t4_gates.json`. The build stops if the engine
  inspector shows no FP16 layer.
- The FP32 engine is the S1 bench engine, unchanged. The two engines were built by different tools with the
  same TensorRT; precision is the intended difference, and the build record lists the rest.

## Quality gates (frozen by the build pilot, before any scored block)

The pilot runs, once each, the complete task on calibration images 0 to 99 (which T2, T3 and T4 never score)
and one synthetic call, at both precisions.

- FP32 task: detection agreement with the S1 reference at least 0.98 (the S1 gate).
- FP16 task: at least the pilot agreement minus 0.02, rounded down to two decimals. If that is below 0.90,
  T4 stops: FP16 changes the detections too much to count as the same task.
- FP32 synthetic: relative L2 error against the T2 synthetic reference at most 1e-2 (the T2 gate).
- FP16 synthetic: at most max(1e-2, twice the pilot error rounded up to one significant digit). T4 stops if
  the pilot error exceeds 2.5e-2.

## Design

| Item | Value |
|---|---|
| Board and state | Jetson Orin NX, 10 W (mode 1), native `VDD_IN` |
| Rows | precision (fp32, fp16) x rung (synthetic model call, complete task) x count (16, 256 items), one newly launched process each, core 0 |
| Workers | `../t2_detector/t2_worker.py` synthetic gpu and `../s1_selection/s1_worker.py` gpu, both unchanged, reading the engine path from a per precision assets file. T4 applies its own quality gates |
| Images | task 244 to 499 (the T2 and T3 GPU images, with S1 reference detections) |
| Session | one, in a boot no earlier T4 session attempt used, uptime at least 300 s |
| Blocks | 6, 8 processes each, order seeded by 261201400 + block |
| Acquisition | as T2 and T3: 100 ms telemetry, 90 s idle and 60 s tail, 8 s recovery, drift 0.10 W, 60 C, T1 amendment 4 load rule |
| Smoke | one unscored block at 2 and 4 items with 20 s idle windows |

A block that fails a check is repeated once. A failed session is kept, never resumed, and repeated after a
reboot. Every attempt is logged in `~/MLB_T4_fp16/attempts.csv` and reported.

## Endpoints and decisions (`analyze_t4.py`)

Cost per item per block, precision and rung: (E(256) - E(16)) / 240 over process windows, for net energy,
gross energy and time. Blocks are the units.

- E1 (primary): FP16 task over FP16 synthetic, net energy, geometric mean of block ratios with a t interval
  on the log scale. Consistent if inside [0.5, 2], inconsistent if wholly outside, unresolved otherwise.
  Gross energy with the same rule, secondary.
- E2: FP16 minus FP32 task cost per image, paired, for net, gross and time. FP16 lower if the interval lies
  below zero.
- E3: share of task energy outside the model call, 1 - synthetic / task, FP16 minus FP32 paired. Gross is
  primary for E3, net reported. Grows at FP16 if the interval lies above zero.
- E4: ln(task / synthetic) at FP16 minus the same at FP32, paired. Gross primary, net reported. The synthetic
  forecast misses by more at FP16 if the interval lies above zero.

## Expectations stated before data

E2 lower for FP16 in net and gross energy. E3 and E4 above zero for gross energy, because CPU image handling
is unchanged while the model call shrinks. E1 consistent for net energy, as for FP32 (1.00 to 1.09 in T2 and
T3), unless FP16 shifts more work to the CPU than expected. INT8 needs a calibration set and is out of scope.

## Planning numbers

The build takes about 5 to 15 minutes, the pilot about 2. A block of 8 processes takes about 7 minutes, so the
session takes about 45 minutes after the 5 minute settle, about 1.5 hours in total with smoke and a reboot.

No amendment is made after data without a dated entry below that states what changed, why, and when.

## Amendments
