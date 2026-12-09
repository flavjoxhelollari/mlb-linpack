# K1B: Kria clock pair on a new boot

Written 2026-12-04, before any K1B data exist.

Purpose: repeat K1 on a different boot, so the comparison is no longer limited to one boot, and complete the
repeat that K1R could not finish.

Unchanged from K1: runner `run_kria.py` 37d347ab..., logger, operands, FPGA app kv260-benchmark-b4096, clocks
0.67 and 1.33 GHz, 8 blocks in alternating order, run lengths 4, 8, 12 and 20 s, acceptance rules (gaps of at
most 50 ms, clock within 2% in at least 95% of samples, temperature below 80 C, FP64 checks, FPGA app
unchanged), one repeat per unit, analysis and intervals (t with 7 df).

Changed conditions only: the board is rebooted first, and the package and maintenance timers
(apt-daily, apt-daily-upgrade, unattended-upgrades, motd-news, man-db, fwupd-refresh, snapd refresh) are stopped
for this boot only. The load average must be below 0.3 before the run starts.

Predictions, as in K1: total energy for one update plus one inference lower at 1.33 GHz, with the paired
interval excluding zero. No direction above idle. The above-idle contrast and its interval are reported
whatever they show.

If K1B stops early it is reported as incomplete and analysed descriptively, as K1R was.
