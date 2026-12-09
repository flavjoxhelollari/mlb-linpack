# K4: Kria clock pair with requests at a fixed period

Written 2026-12-04, before any K4 data exist.

## Question

K1 and K3 found that 1.33 GHz uses 48% less total rail energy than 0.67 GHz for the same work, counted over
the time the work runs. Does that saving persist when requests arrive at a fixed period and the board stays
powered between them?

## Design

- Board, rail, sensor, FPGA app, operands and acceptance rules as in K1 (runner `run_kria.py` imported unchanged
  for the clock helper, logger, FPGA check and integration).
- A request is 9,000 OpenBLAS training updates continuing one trajectory, then one inference, with the K1 kernels
  copied unchanged (`src/k4_periodic.cpp`). Requests start every 10 s on an absolute CLOCK_MONOTONIC schedule and
  the process sleeps between them. The clock stays pinned between requests.
- Each unit: 30 s settle, 60 s idle window, 3 warm-up requests (not scored), 24 scored requests, 60 s idle window.
- 8 blocks, both clocks per block, order alternating as in K1. One repeat per unit.
- Acceptance: telemetry gaps of at most 50 ms over every scored period and both idle windows, clock within 2% in at
  least 95% of samples during each request, temperature below 80 C, no request overruns its period, training and
  inference outputs pass the FP64 checks, FPGA app unchanged.
- cpuidle state counts and residency are recorded before and after each unit.

## Quantities

Per block and clock, mean over the 24 scored requests: energy per period, energy in the active window, active
duration, energy above idle in the active window, and mean power between requests. Paired differences
0.67 minus 1.33 GHz with 95% intervals, t with 7 df.

## Predictions

From the K1 and K3 idle powers and per-update costs: energy per period about 49.5 J at 0.67 GHz and 49.7 J at
1.33 GHz, a difference of about -0.2 J (-0.4%). Active window about 15.2 J against 7.9 J.

1. Active window: total energy lower at 1.33 GHz, with the paired interval excluding zero (the K1 result).
2. Full period: the 95% interval of the difference per period, divided by the mean at 1.33 GHz, lies within
   plus or minus 2%. That is, the 48% saving does not persist at this period with the board powered.

Both are reported whatever they show, with the power between requests compared against the idle windows.
If K4 stops early it is reported as incomplete and analysed descriptively.
