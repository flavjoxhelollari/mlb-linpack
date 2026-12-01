# PROTOCOL L1: classifier loop ladder

Written 2026-11-30, before any L1 data. `run_l1.py` records the SHA256 of this file, the worker, the runner
and the analysis in `inputs.json` at the first launch on each board, and refuses to continue if any of them
changes afterwards.

## Question

In T1 the real classifier loops, starting from prepared features, used 2.1 to 13.7 times the energy above
idle forecast from the synthetic N1 full model rows, and ran 2.1 to 11.0 times longer. Effective power stayed
within 2% of calibration, so the gap is time. PROTOCOL_T1.md listed the differences between the two loops
before acquisition but did not measure them. L1 measures how much of the gap each difference contributes.

## Ladder

Each rung adds one difference to the rung before it. The last rung is the T1 loop: its training rungs
reproduce the frozen T1 checkpoint (weights within 1e-6, accuracy 0.9113 on the test windows, checked on an
x86 machine before freezing), and its inference rung is the T1 inference loop line for line.

| Rung | Training: what it adds | Rung | Inference: what it adds |
|---|---|---|---|
| s0_synthetic | N1 full model step: tensors without biases, SGD lr 0.05, one resident batch of the canonical operands | i0_synthetic | N1 full model inference: no biases, bank of 16 resident inputs |
| s1_dataloader | batches from the T1 DataLoader over the real standardized features (shuffle, seed 42), copied to the device each batch | i1_module | the frozen T1 nn.Module with biases under no_grad, on the 2,040 real rows |
| s2_module | the T1 nn.Module with biases, model.train() per epoch, still SGD lr 0.05 | i2_argmax | argmax of each output |
| s3_adam | Adam, lr 0.001, as T1 | i3_indexed | out_pred[i] = output.argmax(dim=1)[0], the T1 loop |
| s4_item | loss.item() and accuracy .item() after every batch, the T1 loop | | |

The order follows the list in the reviewer's comment: data path, model, optimizer, host reads. A step's
increment is conditional on the steps before it. A different order could split the gap differently where
steps interact (for example, `.item()` waits for queued CUDA work, so on CUDA it can absorb time that an
earlier step queued). The order is fixed now and not changed after data.

## Design

| Item | Value |
|---|---|
| Boards | Jetson Orin NX at 10 W (mode 1), CPU and CUDA. Raspberry Pi 5 at 1.5 GHz, CPU |
| Process | one rung per newly launched process, pinned to core 0, PyTorch 1 intra-op and 1 inter-op thread, TF32 off |
| Work per process | training: REPEATS x 2,800 updates (100 epochs of 28 batches), model and optimizer state and the shuffle seed reset at the start of every repeat, inside the timed loop for every rung. Inference: PASSES x 2,040 inferences |
| Counts | frozen by the smoke pilot: one count per device and mode, chosen so that the fastest rung's loop lasts at least 6 s (60 samples). Every rung of that device and mode uses the same count, so rungs are compared at identical work |
| Blocks | 8 per board. Each block runs every row once in a seeded random order (seed 261201100 + block) |
| Rows per block | Jetson 18 (9 rungs x 2 devices), Pi 9 |
| Acquisition | as T1: Jetson `VDD_IN` at 100 ms, 90 s idle and 60 s tail, 8 s recovery, gap 0.30 s. Pi PMIC rail sum, 60 s idle and 45 s tail, 3 s recovery, gap 1 s. Idle drift at most 0.10 W, 60 C, CPU0 clock rule on CPU loop windows, T1 external load rule (amendments 2 and 4) |
| Warm up | one discarded process of every row at every launch |
| Smoke | pilot plus one unscored block with 20 s idle windows, at the frozen counts |

A block that fails a check is repeated once, as in T1.

## Quality

- s0: weights finite and the training loss falls. s1 and s2: the same. s3 and s4: test accuracy within 0.005
  of 0.9113 (the T1 gate).
- i0: output against a float64 evaluation, relative error at most 1e-5. i1 to i3: predictions agree with the
  frozen predictions, all on CPU and at least 0.999 on CUDA (the T1 gate).

## Endpoints (`analyze_l1.py`)

Primary, per board, device and mode: loop energy above idle per update or per inference for every rung, and
the paired increment of each step over the rung before it, mean over blocks with a t interval. An increment
is resolved if its 95% interval excludes zero. Each step's share of the total gap (top rung minus rung 0) is
reported from the means.

Secondary: the same for total energy and time per unit, effective power per rung, and the ratio of each rung
to rung 0 (geometric mean of block ratios, t interval on the log scale).

Anchors, reported: rung 0 over the frozen N1 full model row that T1 scaled (`t1_frozen_predictions.json`),
and the top rung over the T1 loop measurement. Rung 0 differs from N1 in how its runs are counted (one loop of
fixed length per process here, slopes over four counts in N1), so the anchor checks that the ladder starts
near the calibration rather than testing it.

## Profile (descriptive)

After the campaign, a separate phase runs each row once under `torch.profiler` (CPU, plus CUDA on the
Jetson), with no energy measurement. Training rows cover 10 of the 100 epochs. The analysis reports time per
unit inside the DataLoader, the optimizer step, zero_grad, `.item()`, argmax and tensor copies, and on CUDA the
host waits and copies. Profiler overhead inflates these times, so they attribute the measured increments
rather than replacing them.

## Expectation stated before data

The paper attributes the gap to time. If the steps account for it, the top rung over rung 0 should match the
T1 ratios (Jetson training 4.32 on CUDA and 5.78 on CPU, Pi inference about 11). A profile of the s4 rung on an
x86 test machine, not a board, spent 70% of the loop time inside the DataLoader, which builds every batch by
indexing 256 single rows and stacking them. That suggests the data path as the largest step, but it is not
evidence about the boards.

## Planning numbers

About 15 minutes per Jetson block and 8 minutes per Pi block, so about 2.5 hours on the Jetson and 1.3 hours on
the Pi including smoke and warm up. The profile phase takes about 15 minutes per board. The two boards are
independent and can run at the same time, one operator each.

No amendment is made after data without a dated entry below that states what changed, why, and when.

## Amendments
