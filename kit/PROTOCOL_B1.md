# B1: Pi build comparison

Declared on 17 November 2026, before any B1 data.

## Why

The N1 Pi reference row is a fixed count build of the OpenBLAS update (`common/layer.cpp`). It matched
the confirmed time per operation within 0.6% but used 10.5% (training, p = 0.07) and 5.6% (inference,
p = 0.12) less energy above idle than the archived executable of the 1.5 GHz confirmation. The sessions
also differed in idle power by 0.03 to 0.04 W. Build and session were confounded. B1 measures both
executables in the same blocks, so the session cancels.

## Design

* Raspberry Pi 5, CPU at 1.5 GHz (performance governor, min = max = 1500000 kHz), PMIC rail sum, the
  canonical EXP006 operands, one core (`taskset -c 0`), one OpenBLAS thread.
* Rows, both measured in every block in a seeded random order:
  * `ref_cpu`: the fixed count build, compiled by the kit with the recipe and hashes recorded in
    `inputs.json`, four counts in the ratio 1:2:3:4 frozen by the pilot (shortest run about 6 s), 2,048
    warm up updates, exactly as in N1.
  * `ref_archived`: the archived executable `pi/e4_cpu_bench_pi5` (hash checked against the archive),
    run exactly as in the confirmation: timed targets of 4, 8, 12 and 20 s, a 20 s warm up before
    each run, achieved counts read from its marker.
* Training and inference are separate campaigns (`b1 pi train`, `b1 pi infer`), 8 blocks each.
* Idle windows of 60 s with a 45 s tail, 3 s recovery, acceptance on state as in N1 (drift at most
  0.10 W, gaps at most 1 s, temperature at most 60 C, CPU0 within 2% of 1.5 GHz in 95% of samples).
  Every output passes the FP64 checks. A failed block is repeated once.

## Primary endpoint and decision rule

`ref_archived - ref_cpu`, net energy per operation, paired over 8 blocks, per operation.

The tolerance is fixed now from the archived confirmation, not from B1 data: 5% of the 1.5 GHz
confirmation mean, 1.780 uJ for training (mean 35.608 uJ) and 0.0106 uJ for inference (mean 0.2116 uJ).

1. **Build effect**: the 95% interval excludes zero. Report its sign and size. The N1 Pi ratios remain
   valid because they use the reference row of the same blocks. The paper attributes the N1 offset to the
   build to the extent of this effect.
2. **Equivalent builds**: otherwise, and the 90% interval lies inside the fixed tolerance. The N1 offset
   is then a session shift, and the paper says so.
3. **Unresolved**: anything else.

## Secondary endpoints

* Gross energy and time per operation, same contrast.
* Session shift: `ref_archived` in B1 against the archived confirmation (Welch), and idle power.

No row, block or count is dropped after the data are seen. Changes after acquisition starts are
amendments and are reported with date and reason.

## Amendment 1 (17 November 2026)

The first launch of both campaigns stopped in the pilot, before any energy was integrated. The trial
file writer took its columns from the first row, and only `ref_archived` rows carry `target_s`.
`common/campaign_io.py` now takes columns from every row. No design, endpoint, tolerance or decision
rule changed. The failed launches are kept on the Pi as `MLB_B1_pi_train_failed_pilot` and
`MLB_B1_pi_infer_failed_pilot`, and the campaigns restart in new folders. The only values seen from
them are pilot durations: 43.3 us per training update for both rows.

## Amendment 2 (18 November 2026)

Results of the first complete campaigns, reported unchanged: both operations unresolved under the rule
above. Training blocks 2 and 4 (23:12 to 23:18 and 23:24 to 23:29 on 17 November) carried CPU load
from outside the test. The PMIC core rail read 1.22 W at idle in block 2 against 0.43 W in the other
blocks. During runs in blocks 2 and 4 it read 1.58 to 2.22 W against 1.16 to 1.21 W. No scheduled job,
login or logged service explains it. Both blocks passed the original acceptance rule because it only
compares the two idle windows of a block.

Training is repeated in a new folder with one added acceptance rule, applied to every B1 block before
its slopes are computed:

* The mean core rail in each idle window must be at most 0.60 W.
* The mean core rail of every trial must lie within 0.15 W of the block median.

A block that fails is repeated once, as before. The thresholds were set after seeing the first
campaigns: they reject training blocks 2 and 4 and pass the other 6 training and all 8 inference
blocks. The inference campaign passes the new rule and is not repeated. The design, endpoint,
tolerance and decision rule are unchanged. The repeated training campaign is the primary training
result, and the first campaign is reported with it.
