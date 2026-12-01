# PROTOCOL T3: YOLO11n with a forecast calibrated on an earlier boot

Frozen 2026-11-24, before any T3 data. `run_t3.py` records the SHA256 of this file, the runner, the
analysis and `FORECAST_T3.json` in every session's `inputs.json`.

## Question

In T2 the detector forecast came from synthetic measurements taken in the same block as the task, and it
predicted the task within 9%. The classifier forecast came from a separate experiment and missed by factors
of 2.1 to 13.7. Workload and calibration design changed together. T3 holds the workload fixed and changes
the calibration design: does the T2 synthetic cost, frozen from an earlier boot, still predict the
detector task in fresh boots?

## Forecasts

- Independent: the T2 synthetic cost per inference for each path, means over its six blocks, frozen in
  `FORECAST_T3.json` (net, gross and time). No T3 data can change it.
- Same block: the synthetic call measured again in every T3 block. It gives a second forecast for the same
  task observations.

## Design

| Item | Value |
|---|---|
| Board and state | Jetson Orin NX, 10 W (mode 1), boundary native `VDD_IN` |
| Paths | PyTorch CPU 1 thread, PyTorch CPU 4 threads, TensorRT FP32 (the S1 and T2 assets, hash checked) |
| Rungs | synthetic model call (`t2_worker.py`), complete task (`s1_worker.py`, unchanged) |
| Counts | CPU 8 and 64, GPU 16 and 256 (as T2) |
| Images | CPU tasks 436 to 499, GPU task 244 to 499, all with S1 reference detections |
| Sessions | 3, each in a boot no earlier T3 attempt used, uptime at least 300 s before the first run |
| Blocks | 3 per session, 12 fresh processes each, order seeded by 261124300 + 10 x session + block |
| Acquisition | as T2: 100 ms telemetry, 90 s idle and 60 s tail, 8 s recovery, drift 0.10 W, 60 C, T1 amendment 4 load rule |
| Quality | task detection agreement as S1; synthetic output against the T2 synthetic reference (1e-3 CPU, 1e-2 GPU) |

A block that fails a check is repeated once inside the session. A failed session is repeated after a reboot,
and every attempt is logged in `~/MLB_T3/attempts.csv` and reported. A smoke block with short idle windows
and small counts runs first and is not scored.

The CPU tasks use images that T2 did not use for those paths. The GPU task needs 256 images with reference
detections, which only the set 244 to 499 provides, so it repeats the T2 images.

## Endpoints and decisions (`analyze_t3.py`)

Per block and path, the cost per item is (E(high) - E(low)) / (high - low) over process windows. Blocks are
the units for the primary intervals, as in T2 and Fig. 8 of the paper, nine blocks in total.

- D1 (primary, energy above idle, per path): task over the independent forecast, geometric mean of block
  ratios with a t interval on the log scale. Consistent if the interval lies in [0.5, 2], inconsistent if
  wholly outside, unresolved otherwise or if any block ratio is not positive.
- D2 (per path): paired difference in absolute log error, independent minus same block, mean and t interval
  over blocks. A positive value means the same block forecast was closer.
- Gross energy with the same rules, as secondary. TensorRT preprocessing raised gross energy by 54% in T2.
- Also reported: session level intervals over the three session means, the drift of the synthetic cost
  between boots (same block over frozen), and mean absolute percentage errors of both forecasts.

The factor of two criterion keeps comparability with T1 and T2. Passing it does not mean the 9% agreement
of T2 was reproduced, so the actual errors are reported for every path.

## Planning numbers

About 10 minutes per block (T2 blocks with 18 processes took about 12), about 35 minutes per session with warm
up, and about 2 hours in total with smoke and reboots.

No amendment is made after data without a dated entry below that states what changed, why, and when.

## Amendments
