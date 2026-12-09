# D1 run record

Written 2026-12-09 after acquisition. Not part of the frozen protocol.

- Pi: smoke passed on attempt 1 (order check passed on PyTorch 2.15.0, pilot froze 2 repeats). Campaign: 8 blocks,
  each on its first attempt, in the same boot as the smoke.
- Jetson: a first launch stopped at the power mode check, which found 40 W (mode 4) set by another user. The
  board was returned to 10 W (mode 1) with a reboot. A second launch started the campaign before the smoke and
  stopped at the smoke requirement after the order check (passed on PyTorch 2.11.0) and the discarded warm up,
  with no scored data. Smoke then passed on attempt 1 (pilot froze 1 repeat on each device), and the campaign
  completed 8 blocks, each on its first attempt, in the same boot.
- Every block on both boards: identical weights between the two arms (difference 0), accuracy within the T1
  gate, maximum temperature 42.4 C, CPU0 clock in tolerance on every CPU loop window.
- Analysis: analyze_d1.py byte identical to FREEZE_D1.sha256 and to the copies in both results folders.
