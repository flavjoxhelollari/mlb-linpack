# PROTOCOL D1: replacing the DataLoader in classifier training

Written 2026-12-09, before any D1 data. `run_d1.py` records the SHA256 of this file, the worker, the runner and
the analysis in `inputs.json` at the first launch on each board, and refuses to continue if any of them changes
afterwards. `FREEZE_D1.sha256` holds the same hashes for the record.

## Question

L1 attributed 69 to 76% of the gap between the synthetic and the real classifier training loops to the PyTorch
DataLoader, which builds every batch of 256 by indexing single rows and stacking them. The paper states that
the energy saved by replacing it remains to be measured. D1 measures that saving at identical output.

## Arms

| Arm | Data path | Everything else |
|---|---|---|
| loader | the T1 loop: `DataLoader(TensorDataset(x, y), batch_size=256, shuffle=True, generator)`, generator seeded 42, each batch copied to the device | T1 TinyMLP with bias terms, `model.train()` per epoch, Adam lr 0.001, cross entropy, `loss.item()` and accuracy `.item()` after every batch |
| sliced | standardized features and labels resident on the device. Each epoch draws one shuffled index tensor from the same generator, in the same way as the DataLoader's RandomSampler, and each batch is a slice of it | identical |

Both arms see the same batches in the same order, so they must end with the same weights. The loader arm is
line for line the T1 training loop and the top training rung of L1 (`s4_item`).

## Design

| Item | Value |
|---|---|
| Boards and paths | Raspberry Pi 5 at 1.5 GHz, CPU. Jetson Orin NX at 10 W (mode 1), CPU and CUDA. The three paths of L1 |
| Process | one arm per newly launched process, pinned to core 0, PyTorch 1 intra-op and 1 inter-op thread, TF32 off |
| Work per process | REPEATS x 2,800 updates (100 epochs of 28 batches), model, optimizer and generator reset at the start of every repeat, inside the timed loop |
| Counts | frozen by the smoke pilot: one REPEATS per device, chosen so that the faster arm's loop lasts at least 6 s (60 samples). Both arms of a device use the same count |
| Blocks | 8 per board. Each block runs every row once in a seeded random order (seed 261209400 + block) |
| Rows per block | Pi 2, Jetson 4 |
| Acquisition | as T1 and L1: Jetson `VDD_IN` at 100 ms, 90 s idle and 60 s tail, 8 s recovery, gap 0.30 s. Pi PMIC rail sum, 60 s idle and 45 s tail, 3 s recovery, gap 1 s. Idle drift at most 0.10 W, 60 C, CPU0 clock rule on CPU loop windows, T1 external load rule (amendments 2 and 4) |
| Warm up | one discarded process of every row at every launch |
| Order check | once per board before the pilot, outside any energy window: the sliced arm's batch order must equal the DataLoader's over 100 epochs on the board's PyTorch. If it does not, D1 stops |
| Smoke | pilot plus one unscored block with 20 s idle windows, at the frozen counts |

A block that fails a check is repeated once, as in T1 and L1.

## Quality

- Both arms: weights finite, 2,800 x REPEATS updates, test accuracy within 0.005 of 0.9113 (the T1 gate).
- In every block, the two arms of a device end with weights at most 1e-6 apart. This is the identical output
  condition. A failure fails the block.

## Endpoints (`analyze_d1.py`)

Primary, per path: the saving in loop energy above idle per update, loader minus sliced, mean over the paired
blocks with a t interval. The saving is resolved if its 95% interval excludes zero.

Secondary: the same for total loop energy and time per update, effective power, the sliced over loader ratio
(geometric mean of block ratios), the paired difference in process energy, and the saving translated to one T1
training process of 2,800 updates, with its share of the T1 training process energy above idle (Table V: Pi
7.90 J, Jetson CPU 14.8 J, Jetson CUDA 21.0 J).

## Predictions stated before data

1. On every path, the sliced arm uses less loop energy above idle per update, with the interval excluding zero.
2. Forecast of the size: the saving per update equals the L1 DataLoader increment (Supplementary Table S3):
   Pi CPU 1296 uJ, Jetson CPU 2111 uJ, Jetson CUDA 2970 uJ. The forecast transfers if the 95% interval of
   measured over forecast lies within [1/2, 2], the criterion of the paper's task tests. L1 measured the
   increment against the synthetic rung, which has no bias terms and uses SGD, while D1 swaps the data path
   inside the complete T1 loop, and the sliced arm still indexes and gathers each batch. A saving somewhat below
   the increment is expected, and every ratio is reported whatever it shows.
3. Total loop energy falls by more than energy above idle, because the loop also gets shorter.

## Planning numbers

L1 loops at REPEATS 2 lasted about 24 s for the T1 loop and about 5 to 8 s for the synthetic rung. An x86 test
of this worker ran the sliced arm 5.6 times faster than the loader arm with identical weights. About 4 minutes
per Pi block and 6 minutes per Jetson block, so under an hour per board including smoke and warm up. The two
boards are independent and can run at the same time.

No amendment is made after data without a dated entry below that states what changed, why, and when.

## Amendments
