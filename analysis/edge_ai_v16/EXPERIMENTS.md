# Experiment index

## Jetson Orin NX

The [initial periodic test](protocols/T5.md) and [follow up](protocols/T6.md)
each use four sessions after separate restarts. T5 has 96 measurement windows
at 1, 5 and 10 frames per second. T6 has 64 at 4 and 5. Each window covers
256 frame periods with the detector resident in memory. The primary rates
are 5 for T5 and 4 for T6. Both protocols are the original acquisition
documents. They describe lab procedures and materials beyond this offline replay.

The six consecutive image blocks per Jetson in `consecutive.csv` support
the T4 predictions. Only the NX has scored periodic detector observations.
Do not combine the two NX tests at 5 frames per second. The second follows
the first and reuses the same board and images.

## Jetson Orin Nano Super

The cumulative extract contains 133 accepted blocks in 21 studies on one
board in the 25 W mode. [Block counts and samples](expected/nano_inventory.csv)
refer to the accepted runs. An earlier build attempt stopped after a telemetry
gap. Pilots and interrupted attempts contribute no scored blocks. The PyTorch
build warned about compute capability 8.7. The recorded numerical checks passed.

| Study | Blocks | Work and comparison |
| --- | ---: | --- |
| reference | 8 | CPU reference update and inference with one or four threads allowed for inference |
| e2 | 8 | Repeat the CPU inference reference with a four thread limit |
| search | 3 | Screen CPU implementations and thread limits |
| build | 8 | Compare reference and timed executables at matched work |
| period | 8 | CPU requests spaced ten seconds apart, 24 requests per block |
| n1train | 5 | Layer and model updates across CPU and GPU implementations |
| n1infer | 5 | Layer and model inference across CPU and GPU implementations |
| onnx | 5 | CPU reference and ONNX Runtime inference |
| n3 | 4 | Arithmetic, memory and kernel launch probes |
| c1 | 16 | Paired CPU, cuBLAS and PyTorch graph updates |
| gfit | 3 | Fit time per update at 2, 8 and 32 updates per launch |
| gtest | 3 | Check the time forecast at 4, 16 and 64 updates per launch |
| contrast | 8 | Compare 2 and 64 updates per launch directly |
| sqfit | 3 | Calibrate CPU and GPU process costs for a layer of width 192 |
| sqtest | 6 | Score choices for 96,000, 240,000 and 384,000 inferences |
| t1 | 8 | Train and evaluate the telemetry classifier from prepared features |
| l1 | 8 | Add loader, module and other operations in sequence |
| d1 | 8 | Compare the standard loader with indexed batches in the same order |
| s1 | 4 | Fit detector startup and image costs. All choices favor the GPU, so validation stops |
| t2 | 6 | Compare a detector layer, synthetic model call and complete detection task |
| t4 | 6 | Compare FP32 and FP16 on consecutive inputs for the model and complete task |

The CPU request test is distinct from periodic detection. Nano T5 has a pilot only.
Nano T6 and the detector calibration across restarts (T3) have no scored results here.
There are no external meter readings. A new measurement requires a separate
extract and a revision of the expected results.

## Earlier measurements reused

The batch construction comparison adds the Nano to the original Pi 5 and
Orin NX measurements. The forecast comparison uses 336 Orin NX process
measurements from four sessions. X1 tests seven request sizes. The Nano
square layer study uses three sizes and a different calibration. They are
reported separately. The [earlier repository](../../README.md#earlier-study)
retains the original acquisition kits, Kria results and replay instructions.
