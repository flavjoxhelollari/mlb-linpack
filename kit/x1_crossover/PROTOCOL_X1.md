# X1: SQ192 process energy near the CPU/GPU crossover

Declared on 17 November 2026, before any X1 data.

## Why

The archived SQ192 forecast scored whole process energy at 96k to 384k inferences, where the GPU won at
every count. The forecasting rules disagree only below that range. The frozen Eq. 11 model (M1) predicts
a crossover at 42,253 inferences, the loop intercept model (M2) at 58,866, the median boundary model
(M3) at 30,809, the affine energy fit at 59,989, and the fastest processor rule at 54,448. The archived
grid could not separate these rules. X1 measures the counts where they disagree.

The archived calibration also contains one outlier: the first GPU process of the boot took 0.80 s to
start (median 0.19 s) and used 5.95 J outside the loop (median 1.64 J). M1 uses the mean boundary
energy, which includes it. X1 fixes the state as a warm driver and a fresh process, and records first
processes of each boot separately.

## Frozen inputs

`x1_frozen_predictions.json` (sha256 `242aacd13d1096275bdc9b3599543da54d48a256f7afda0b29bd3794ac007b0b`)
holds every model, predicted energy, predicted crossover and per count choice. It was computed from the
archived calibration (`archived_calibration.csv`, sha256 `9fb2052c...`) and the archived reference
slopes (`reference_slopes.csv`, sha256 `ca91bb31...`). The runner refuses to start if any of these
files, the archived binaries or the telemetry logger differ.

| Count | M1 | M2 | M3 | Affine | Fastest | Always GPU | Always CPU |
|---:|---|---|---|---|---|---|---|
| 32,000 | CPU | CPU | GPU | CPU | CPU | GPU | CPU |
| 40,000 | CPU | CPU | GPU | CPU | CPU | GPU | CPU |
| 48,000 | GPU | CPU | GPU | CPU | CPU | GPU | CPU |
| 56,000 | GPU | CPU | GPU | CPU | GPU | GPU | CPU |
| 64,000 | GPU | GPU | GPU | GPU | GPU | GPU | CPU |
| 80,000 | GPU | GPU | GPU | GPU | GPU | GPU | CPU |
| 96,000 | GPU | GPU | GPU | GPU | GPU | GPU | CPU |

## Design

* Jetson Orin NX, 15 W mode (`nvpmodel` mode 2), VDD_IN through the archived telemetry logger at 100 ms.
* Workload, binaries, arguments, environment, task window (process launch to process return), energy
  integration (trapezoids, at least 3 samples, gaps at most 250 ms) and 8 s recovery are those of the
  archived SQ192 forecast.
* Counts: 32k, 40k, 48k, 56k, 64k, 80k, 96k. The 96k count overlaps the archived validation grid.
* Four sessions, one per boot, six blocks per session, 24 blocks in total. A block runs every count once
  on each processor, each run a new process. Count order and the processor order within each count
  are drawn from a fixed seed per session and block.
* Each boot starts with one discarded GPU process and one discarded CPU process at 96k. They are recorded
  in `warmup.csv` and never scored. A session resumed after a reboot repeats them.
* Each session waits until the board has been up for 180 s.
* CPU and GPU checksums must agree at every count. A failed block is repeated once.

## Primary endpoint and decision rule

The measured better processor at each count is the one with the lower mean task energy over all 24
blocks. The regret of a rule in a block is the task energy of its choices minus that of the measured
better processor, summed over the seven counts.

Primary endpoint: regret of M1 minus regret of always GPU, paired over the 24 blocks, with a Student 95%
interval. Because both rules choose the GPU from 48k up, the contrast equals the CPU minus GPU energy at
32k and 40k.

1. **M1 helps**: the interval lies below zero. The frozen model beats the simplest rule at small counts.
2. **M1 hurts**: the interval lies above zero. The paper reports that M1 moved the crossover too high.
3. **Unresolved**: anything else, reported with the interval.

## Secondary endpoints

* The same contrast for M2, M3, the affine fit, the fastest rule and always CPU.
* Measured crossover: the root of the least squares line of CPU minus GPU task energy against count,
  with a 95% block bootstrap interval (10,000 resamples, seed 20261117). Compared with each predicted
  crossover.
* Prediction accuracy per model against the pooled means: bias, mean absolute error, mean absolute
  percentage error, and the number of counts where the model chose the measured better processor.
* Session level sensitivity: the primary contrast on the four session means.
* First process of each boot against the scored 96k runs: startup time and energy outside the loop.

`analyze_x1.py` implements all of the above and is frozen with this protocol. No block, count or
session is dropped after the data are seen. Changes after acquisition starts are amendments and are
reported with date and reason.
