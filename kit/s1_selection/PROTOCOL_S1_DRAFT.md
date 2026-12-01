# S1 DRAFT: does acting on an energy forecast save energy on a second task?

Draft, 18 November 2026. Not frozen. Open items are marked **OPEN** and must be closed before the
calibration data are taken. Design after the Astra review of v38.

## Question

T1 tests whether a reference transfers to the task it came from. S1 tests whether choosing an
implementation by an energy forecast saves gross energy on a different task, against every fixed rule and
against a timing rule, at matched detection quality.

## Task, fixed for the whole experiment

- Detector: YOLOv8n, one checkpoint fixed by SHA256. **OPEN:** the exact file on the Jetson.
- Input: 640 x 640 letterbox, FP32 on both processors, the preprocessing and postprocessing of one pinned
  Ultralytics version (confidence 0.001, IoU 0.7, at most 300 detections). **OPEN:** installed versions.
- Images: COCO val2017. Calibration images and validation images are disjoint and listed by file name in
  the frozen inputs. **OPEN:** whether the boards hold val2017, otherwise a fixed subset copied with checksums.
- Quality criterion: mAP50-95 on the validation list, computed on each processor once per boot. A process
  counts only if its detections match its processor's reference run (box tolerance declared at freeze), and
  CPU and GPU mAP50-95 must agree within 0.005.

## Candidates and deployment regimes

- Candidates on the Jetson Orin NX at 10 W: CPU (PyTorch, threads declared at freeze) and GPU (PyTorch CUDA,
  eager). Two candidates keep the decision rule transparent.
- Regime: the number of images Q one newly launched process handles, the deployment condition the selector
  knows before execution. Short lived processes with small queues and persistent services with large ones.
  Proposed Q in {1, 2, 4, 8, 16, 64, 256}, equal weights. **OPEN:** final set and weights, fixed by the
  design check below.
- Objective: gross process energy, launch to exit, from the same telemetry and acceptance rules as T1,
  including the external load rule and the software state freeze.

## Forecasts, from calibration data only

- Calibration: one boot, both processors at Q in {1, 8, 32} on the calibration images, discarded warm up
  processes first as in X1 and T1, every process gated on quality.
- Forecast model F: gross energy E_p(Q) = a_p + b_p Q per processor, fitted on calibration processes.
  Choice at each Q: the processor with the lower predicted E. A minimum worthwhile saving is declared at
  freeze, below which F keeps the fixed default.
- Baselines given the same calibration data: always CPU, always GPU, choose fastest (the same affine fit to
  process time), and an affine energy fit on the loop alone as in X1.

## Design check, before any validation bench time

From the calibration data alone, write down the choice of every rule at every Q.

1. If F chooses one processor at every positively weighted Q, it equals a fixed rule. Record that outcome and
   do not spend validation time on a selection claim.
2. If F switches but makes exactly the choices of choose fastest, S1 can separate F from the fixed rules but
   cannot show an advantage over timing. Record it. A regime where energy and time disagree is needed for
   that comparison, for example a different power mode or a CPU thread count with a different power and time
   trade.
3. Only if F differs from both fixed rules, and preferably from choose fastest, freeze the protocol and go to
   validation.

The check is cheap: the calibration boot takes about an hour and decides whether S1 can answer its question.

## Validation, after the freeze

- At least three fresh boots, six blocks per boot. Each block runs both processors at every Q in a seeded
  random order, after discarded warm up processes.
- Primary endpoint: weighted decision cost of F, its gross energy above that of the better processor at each
  Q summed with the frozen weights, minus that of each comparator, per block. Nominal 95% intervals over
  blocks and over boot means, as in X1. F beats a comparator if the interval of F minus comparator lies below
  zero.
- Reported with it: the calibration energy and time, the break even number of deployments, quality per
  processor and boot, and every rejected attempt.

## Open items to close before freezing

1. Checkpoint, Ultralytics and PyTorch versions on the Jetson, and whether CUDA eager or TensorRT is the GPU
   candidate. TensorRT changes the startup cost and therefore the crossover.
2. COCO val2017 availability on the board, and the calibration and validation lists.
3. CPU thread count, and whether a third candidate is needed to make energy and time disagree.
4. Q set and weights after the design check.
5. Box tolerance of the per process quality gate.
