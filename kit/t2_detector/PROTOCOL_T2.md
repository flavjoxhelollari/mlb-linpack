# PROTOCOL T2: does a reference below the detector task predict its energy per image?

Frozen 2026-11-23, before any T2 data. Covered by SHA256 in `inputs.json` at every launch:
`t2_worker.py`, `analyze_t2.py`, this file, and the frozen S1 files (`s1_worker.py`, `yolo_post.py`,
the converter) through the S1 hash table.

## Question

T1 tested transfer on one task, the 18-32-3 classifier. T2 repeats the transfer test on a task of a
different kind: the YOLO11n detector of S1, 88 convolutions and 3.24 GMAC per image. It asks, for each
of the three S1 candidates,

1. how far the task sits above a multiple of its largest layer (F1, reported),
2. whether the model call alone, on synthetic input, predicts the task cost per image within a factor of
   two (F2, decided),
3. whether the order of candidates by the model call predicts their order on the task (F3, decided per pair).

The S1 calibration measured the task slopes on images 0 to 99, so the task's order of magnitude is known.
The forecasts below have no fitted parameters: each is a fixed function of a lower rung measured in the
same block, so that knowledge cannot tune them.

## Rungs (one newly launched process each)

| Rung | What runs | cpu1 / cpu4 | gpu | Counts low, high |
|---|---|---|---|---|
| layer | largest YOLO11n convolution alone: 64 to 64 channels, 3 x 3, stride 1, padding 1, bias, 1 x 64 x 80 x 80, FP32, seeded operands | PyTorch CPU `conv2d`, 1 or 4 threads | PyTorch CUDA `conv2d` (cuDNN), TF32 off, one synchronization after the loop | CPU 64, 512; GPU 1024, 8192 executions |
| synthetic | the task's model call on one seeded input in [0, 1], without image reading, preprocessing or postprocessing | S1 TorchScript file | S1 TensorRT FP32 engine, copy in, execute, synchronize, copy out | CPU 8, 64; GPU 16, 256 inferences |
| task | the S1 deployment process unchanged (`s1_worker.py`) on COCO val images 244 onward | as S1 | as S1 | CPU 8, 64; GPU 16, 256 images |

Four layers tie for the largest MAC count (235.9 M each). The chosen one is
`/model.23/cv2.0/cv2.0.1/conv`, the stride 1 member. The ratio of all convolution MACs to this layer is
3240531200 / 235929600 = 13.7352. The two attention products (about 0.6% of MACs) are not counted.

Images 244 to 499 were reserved for S1 validation. S1 ended at `fixed_only`, so they were never used for
scoring. T2 uses them with the S1 reference detections, checked by hash.

## Quality

- task: the S1 gate, agreement with the reference detections at least 0.99 (CPU) or 0.98 (GPU).
- layer: last output against a float64 convolution of the same operands, relative L2 error at most 1e-4.
  This also rejects TF32, which gives about 7e-4 on these operands.
- synthetic: last output against one cpu4 inference made once at the first launch, relative L2 error at
  most 1e-3 (CPU) or 1e-2 (GPU).
- A failed gate fails the block attempt.

## Acquisition

As S1: Jetson Orin NX at 10 W (mode 1), `VDD_IN` at 100 ms, 90 s idle and 60 s tail before and after each
block, 8 s recovery before each process, gap, temperature (60 C) and drift (0.10 W) limits, gross and net
energy per process window from launch to exit, and the external load rule of T1 amendment 4 with every cpu4
process exempt from the process rule. Every launch runs one discarded process of each rung and candidate.
A smoke block with short idle windows and small counts runs first and is not scored. Then six blocks of
18 processes each, in a seeded random order (seed 261123200 + block). A block that fails a check is
repeated once. No other session may use the board.

## Endpoints

For each block, candidate and rung, the marginal cost per item is (E(high) - E(low)) / (high - low), for
net energy, gross energy and process time. Blocks are the units. Ratios are geometric means of block
ratios with t intervals on the log scale over six blocks.

## Forecasts and decisions (`analyze_t2.py`)

- F1, reference multiple: forecast = 13.7352 x layer cost. Task over forecast is reported, not decided.
  The layer is the most efficient shape in the model, so a ratio above 1 is expected.
- F2, scale (primary, net energy as in T1 F2): forecast = synthetic cost per inference. Consistent if the
  95% interval of task over forecast lies in [0.5, 2], inconsistent if wholly outside, unresolved
  otherwise or if any block ratio is not positive. Gross energy is reported with the same rule.
  The task adds image reading, conversion to float, the transpose and postprocessing, so a ratio above 1
  is expected.
- F3, ranking: for each pair of candidates, the synthetic means predict which is cheaper per image. The
  paired task contrast over six blocks decides: confirmed if its interval excludes zero in the predicted
  direction, refuted if it excludes zero in the other, unresolved otherwise. Decided for gross and for net.
  Whether the layer multiple predicts the same order is reported.
- Also reported: energy outside the model call, task minus synthetic per image, with its share of the task.

## Planning numbers

S1 calibration task slopes (gross, net, time per image): cpu1 4.87 J, 0.73 J, 0.83 s; cpu4 3.92 J, 0.78 J,
0.63 s; gpu 0.288 J, 0.103 J, 0.037 s. The gross order is gpu, cpu4, cpu1. The net order of the two CPU
candidates is reversed, which makes the cpu1 against cpu4 pair the informative F3 test. Expected bench
time is about 12 minutes per block, about 90 minutes in total with smoke and warm up.

No amendment is made after data without a dated entry below that states what changed, why, and when.

## Amendments
