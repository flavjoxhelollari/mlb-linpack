# PROTOCOL T1: energy of the complete EXP006 task at its recovered quality

Frozen 2026-11-18, before any T1 data. Files covered by the freeze, checked by SHA256 at every launch:
`t1_worker.py`, `analyze_t1.py`, `t1_frozen_predictions.json`, this file, and `inputs/`.

## Question

The paper measures one layer of EXP006. T1 measures the whole task: the classifier the layer came from,
trained and used on its real data, with its quality checked. It asks

1. how far the complete task sits above the reference floor (F1),
2. whether the N1 full model rows, measured on synthetic operands, predict the real task (F2),
3. whether the Jetson processor ranking of the paper holds for the complete task (F3).

## Task and quality

EXP006 is an 18-32-3 classifier of operating condition family (framerate_sweep, isolation,
temperature_sweep) on Raspberry Pi 5 compute telemetry from EXP-2026-006. Provenance:
`v37/data/exp006_provenance/PROVENANCE.md`.

- Inputs: `inputs/features.npz` (7,140 training and 2,040 held-out windows, 18 features), built by
  `inputs/make_t1_inputs.py` from the recovered logs with the data section of the original script.
  Feature extraction is outside the task.
- Training process: the original training exactly (seeds 42, DataLoader shuffle with its generator, Adam
  1e-3, batch 256, 100 epochs, 2,800 updates, per batch `loss.item()` and accuracy), then evaluation
  on the held-out conditions.
- Inference process: the frozen checkpoint `inputs/tiny_mlp.pt` classifies the 2,040 held-out windows
  one at a time, P passes in a row.
- Quality gate. A training process counts only if its held-out accuracy is within 0.005 of 0.91127
  (the frozen checkpoint, 1,859 of 2,040). An inference process counts only if its predictions agree
  with the frozen predictions on every window (CPU) or on at least 99.9% (CUDA). A process that fails
  invalidates its block attempt.
- Deviation from the original script, declared: PyTorch uses one intra-op and one inter-op thread and
  runs pinned to core 0, as the N1 framework rows did, so that F2 compares like with like.

## Acquisition

Reuses the N1 machinery of `run.py` unchanged: the board checks, telemetry (Jetson `VDD_IN` at 100 ms,
Pi PMIC rail sum), idle anchors (Jetson 90 s idle, 60 s tail; Pi 60 s, 45 s), recovery between processes
(Jetson 8 s, Pi 3 s), maximum telemetry gap (0.30 s, 1 s), idle drift at most 0.10 W per block,
junction temperature at most 60 C, and net energy against the idle reference interpolated between the
two anchors. Jetson in the 10 W mode, mode 1. Pi at 1.5 GHz through the clock helper. The CPU0 clock
rule of `run.py` applies to the measured loops of CPU rows and is recorded for process windows.

Rows per block, one process each, in a seeded random order (seed 261118000 + block):

| Board | Rows |
|---|---|
| Jetson | train CPU, train CUDA, infer CPU at P = 1, 40, 80, infer CUDA at P = 1, 40, 80 |
| Pi 5 | train CPU, infer CPU at P = 1, 100, 200 |

Eight scored blocks per board. Every launch first runs one discarded process of each processor and
operation (warm up). A smoke block with 20 s idle and a 15 s tail runs first and is not scored. A block
that fails a check is repeated once, as in N1.

## Endpoints

Per block and processor, net (above idle), gross and time:

- `train_task`: training process, launch to exit
- `train_loop`: the 2,800 updates, between device synchronized markers
- `infer_once`: the inference process at P = 1, launch to exit
- `infer_pass`: one pass of 2,040 batch 1 inferences, (E(P_hi) - E(P_lo)) / (P_hi - P_lo) on loop energy

Blocks are the units: means and nominal 95% t intervals over eight blocks. Ratios use geometric means of
block ratios with t intervals on the log scale.

## Forecasts and decisions (values in `t1_frozen_predictions.json`)

- F1 floor. Task gap = measured net over floor, floor = 2,800 x the reference update of the processor
  (N1 reference rows) for training, 2,040 x the device CPU reference inference per pass. Reported, with
  whether every block lies above the floor.
- F2 scale. Forecast = 2,800 x the N1 full model update and 2,040 x the N1 full model inference of the
  same processor. Consistent if the 95% interval of measured over forecast lies in [0.5, 2], inconsistent
  if it lies wholly outside, unresolved otherwise. The real loop adds the DataLoader, Adam, biases and two
  host synchronizations per update, which the synthetic rows lack, so a ratio above 1 is expected; the
  test is whether it stays within a factor of two.
- F3 ranking, Jetson. The paper finds the CPU lower than the GPU in net energy for EXP006. For each of
  the four endpoints the paired contrast CPU minus CUDA over the eight blocks decides: confirmed if its
  95% interval lies below 0, refuted if above 0, unresolved otherwise. Gross energy and time contrasts are
  reported alongside, not decided.

No amendment is made after data without a dated entry below that states what changed, why, and when.

## Amendments

**Amendment 1, 2026-11-18, before any scored data.** Reviewed by Astra.

1. Launcher invocation. The first launches on both boards (warm up only, nothing scored) started the
   worker as `python3 -I t1_worker.py`. On both boards PyTorch is installed in the user site
   (`~/.local`), which `-I` hides, so the worker failed with `ModuleNotFoundError: No module named
   'torch'` in its first, discarded warm up process. The launcher now runs `python3 t1_worker.py`.
   Launcher sha256 before: d08e5397d4d95df597e157e949e30565363e253a7bb72f0c4cdd23a59064cd05. The new
   hash is recorded in each run's `inputs.json`. The failed result directories and archives are kept
   on each board as `MLB_T1_*_failed_python_I*`. Each corrected run starts in a fresh directory.
2. Worker record, no change to the computation, the gate or any endpoint. Each process now also records
   correct predictions per held-out condition (the confusion matrix cannot separate the two framerate
   conditions), the Python executable, the PyTorch version and path, both thread pool sizes, the CPU
   affinity and, for CUDA rows, CUDA availability. Worker sha256 before: 8c87edeba341a8956efaf9b59a0ede16a5e37bfee41763a3f1505f2a44fcbf68.
3. Declared interpretation, before data:
   - F1 compares the task with a multiple of the measured layer reference. It is a reference multiple,
     not a physical lower bound. The inference denominator is the board's CPU layer reference, also for
     CUDA rows.
   - `infer_once` is one newly launched process, after the warm up, classifying 2,040 windows once. It
     includes imports, loading the prepared features and the checkpoint, the prediction check and
     writing the result. `train_task` includes evaluation and the comparison with the frozen
     checkpoint. For repeated passes the inference gate checks the final pass.
   - F3 compares the CPU with eager CUDA. It says nothing about CUDA Graph, whose training contrast with
     the CPU was unresolved in the paper. A claim that the CPU wins on all four endpoints requires all
     four intervals to lie below zero. Mixed outcomes are reported per endpoint.
   - Selection. On the Jetson the method's choice for every endpoint is the CPU, which coincides with
     the rule "always CPU". T1 can confirm or refute that forecast but cannot show a selection
     advantage over always CPU. A selection test needs a task where the forecast choices differ from
     every fixed rule.
   - Quality rests on four held-out conditions (459, 473, 510 and 417 of 510 correct for cond-03, -07,
     -13 and -17). Eight blocks add evidence on energy repeatability, not on quality.
4. Declared secondary analysis, reported separately from the frozen scoring: F2 recomputed with the
   uncertainty of the N1 full model coefficients from their archived block estimates. This matters most
   for Pi training, whose N1 row is 495.1 uJ [127.3, 862.9] per update.
