# K1: reference layer on the Kria KV260 CPU

Declared on 2 December 2026, after three read-only or light probes of the board and before any K1 data.

## Why

The paper measures the reference layer on two boards. A third board with a different processor
(four Cortex-A53 cores), a different sensor (INA260, 10 mW steps, 8.8 ms conversions) and a different
measurement boundary (a 5 V rail, probably the SOM supply) tests whether the estimator works there and
whether the ranking of two operating points again depends on the energy convention.

## What the probes established (before K1)

* Board `ZynqMP KV260 revB`, Ubuntu 22.04.4, kernel 5.15.0-1027-xilinx-zynqmp, 4 x Cortex-A53,
  cpufreq steps 333, 444, 667 and 1333 MHz, governor `userspace`.
* INA260 `ina260-u14` on `i2c@ff030000` address 0x40, Linux IIO driver: integration time 1.1 ms for
  voltage and for current, 4 averages, reported sampling frequency 114 Hz, power step 10 mW,
  integrated shunt. Measured conversion period 8.85 to 8.98 ms, register read 0.19 ms.
* Idle 4.91 W (standard deviation 0.027 W at a 10 ms poll, one second means within 0.005 W, no change
  over 70 s). Brief spikes to 5.55 W, about 0.7% of samples above 5.0 W.
* Active FPGA app `kv260-benchmark-b4096` (DPU design), FPGA manager state `operating`.
* A `ubuntu` desktop session is logged in on `:1`. It stays as found and is recorded.

## Design

* Code: the archived EXP006 benchmark source `e4_cpu_bench_pi5.cpp`, campaign driver `campaign_pi5.py`
  and validator `validate_outputs.py`, unchanged (SHA256 checked), with the canonical operands
  (SHA256 checked). The benchmark is compiled on the board with `g++ -O3 -std=c++17 -mcpu=native`
  against the system OpenBLAS. Strict FP32, OpenBLAS, one thread pinned to CPU 0, as the Pi rows.
* Operations: dependent training update (B 256, D 18, H 32) and single sample inference.
* Frequencies: 666,666 and 1,333,333 kHz, pinned by a root helper (governor `userspace`,
  minimum = maximum = set speed), restored on exit.
* 8 blocks. Odd blocks run 666 MHz first, even blocks 1333 MHz first. Within each block and
  frequency, `campaign_pi5.py` runs train then inference, each as: 30 s settle, 60 s idle window,
  four runs of 4, 8, 12 and 20 s in a seeded random order (seed 261202100 + block), 20 s warm up per
  run, 3 s gaps, 30 s settle, 60 s idle window. About 21 minutes per block, 3 hours in total.
* Power: `ina260_logger.py` polls the INA260 power register every 5 ms (every conversion is seen at
  least once), with current, voltage, CPU frequency, AMS temperatures and fan PWM every 100 ms.
  Timestamps on `CLOCK_MONOTONIC`, the clock of the benchmark markers.
* Estimator: as the Pi confirmation. Total energy of a run is the trapezoid integral of power over
  its marker window. Energy above idle subtracts the idle power interpolated in time between the
  pre and post idle windows of that block, frequency and operation. Energy per operation is the
  slope of energy against N over the four runs of one block. The interval is the mean of the 8 block
  slopes plus or minus t(0.975, 7) times their standard deviation over the square root of 8.
* Sensitivity: idle power as the mean of the four idle windows of a block and operation.

## Acceptance (per block and frequency)

* Every run passes the FP64 check of `validate_outputs.py`.
* Telemetry covers every window with no gap above 50 ms.
* CPU frequency within 2% of the request in at least 95% of the samples of every run.
* Every AMS temperature below 80 C in every window.
* Active FPGA app is `kv260-benchmark-b4096` before and after.
* A failed block and frequency is repeated once, and the failure is kept in the archive. A second
  failure stops the experiment. No run, block or count is dropped after the data are seen.

## Endpoints

Reported whatever the outcome, per operation and for the sum of one update and one inference:

1. Energy above idle per operation at each frequency, with 95% intervals.
2. Total energy per operation at each frequency, with 95% intervals.
3. Paired difference 666 minus 1333 MHz, above idle and total.
4. Time per operation at each frequency.
5. Idle power at each frequency (mean of the idle windows).

## Expectations stated before data

* Idle is about 90% of total power at one busy core, so total energy per operation should be lower
  at 1333 MHz, roughly in proportion to time per operation.
* No direction is predicted for energy above idle. If the A53 supply voltage does not change with
  frequency, energy above idle per operation may be similar at the two frequencies.
* **Ranking reversal** is reported if the paired above idle difference has a 95% interval entirely
  below zero and the paired total difference has a 95% interval entirely above zero, or the opposite.
  **Same ranking** if both intervals exclude zero on the same side. Otherwise the convention that
  does not resolve is stated as unresolved.

## Scope and limits

* The INA260 boundary is a 5 V rail. Which loads it includes must be confirmed from the KV260
  schematic before the paper names it. The 12 V input, the fan and the carrier loads may lie outside.
* PyTorch 2.14.1 (the newest build for Python 3.10) is installed for later work but is not used by K1.
* The board is shared. K1 runs only when nobody else is logged in over SSH, and `who` is recorded
  before and after every block.

Any change to this file after acquisition starts is an amendment and is reported with its date and reason.
