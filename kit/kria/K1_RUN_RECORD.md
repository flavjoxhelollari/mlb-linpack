# K1 run record

Protocol `PROTOCOL_K1.md` (SHA256 3e5a675b...), runner 37d347ab..., logger ac5cfaf0...

## Smoke tests

* 2026-12-02 23:14 UTC, runner 74ee9154... (first freeze): 666 MHz block passed. The switch to
  1333 MHz failed because cpufreq applies new minimum and maximum limits from a work queue and the
  helper read them back immediately. The retry hit the exited helper and the runner stopped without
  writing `restored_policy.json`. Fixed before any experiment data: the helper now reads back after
  every write until the value holds (up to 5 s), and an exited helper stops the run. Refrozen as
  37d347ab.... Archive kept as `k1_kria_smoke_20261202T231440Z_failed_helper.tar.gz`.
* 2026-12-02 23:30 UTC, runner 37d347ab...: both frequencies passed, policy restored.

## Experiment

* `k1_kria_campaign_20261202T233731Z`, boot 85d26da2..., OpenBLAS 0.3.20 (pthread build), 8 blocks,
  128 accepted runs, status `complete_campaign`, original cpufreq policy restored.
* Two block and frequency units were repeated once, as the protocol requires, after an idle window
  had a telemetry gap above the 50 ms limit (60.6, 73.1 and 65.9 ms in block 2 at 666 MHz; 70.5 ms in
  block 4 at 1333 MHz). Both repeats passed. The failed attempts are in the archive. The largest gap
  in accepted data is 49.9 ms. Maximum temperature 38.5 C. Active FPGA app `kv260-benchmark-b4096`
  throughout.
* No amendments to the protocol.

## K1R (replication, PROTOCOL_K1R.md)

* `k1_kria_campaign_20261203T034139Z`, same boot as K1 (85d26da2...), runner 37d347ab..., status
  `incomplete`. Blocks 1 to 7 at both clocks and block 8 at 1333 MHz were accepted. Block 8 at
  666 MHz failed the 50 ms gap rule twice (first attempt in the 4 s training run, repeat in the
  pre idle window), so the runner stopped as the protocol requires. Original cpufreq policy restored.
* From about 06:15 UTC the load average rose from 0.2 to 2 with extra running processes, the logger
  was starved for 0.95 to 3.2 s at a time, and power rose to 5.4 to 5.6 W during the stalls. The
  cause was outside the experiment (no other user logged in). Identified on 2026-12-04 from
  /var/log/unattended-upgrades and /var/log/apt/history.log: unattended-upgrades started at 06:18:25 UTC and
  installed 17 packages (openssl, libssl3, rsyslog, gstreamer, libasound2 and others) until 06:42:42 UTC.
  Kernel and OpenBLAS were not changed.
* Not a protocol replication. Descriptive analysis of the seven complete paired blocks (t with 6 df):
  total, 666 minus 1333 MHz, +828.4 uJ [822.3, 834.5] (K1 +826.7); above idle -0.44 uJ [-1.99, 1.11]
  (K1 [-2.21, 1.23]); above idle per update 55.36 and 55.80 uJ (K1 56.07 and 56.56). All three
  criteria hold descriptively.

## K1B, new boot (2026-12-04, archive k1b_kria_campaign_20261204T205910Z.tar.gz)

Protocol PROTOCOL_K1B.md. Boot 575c0af6 (K1 and K1R: 85d26da2). Runner, logger, protocol, binary, kernel
5.15.0-1027 and OpenBLAS 0.3.20 identical to K1. Maintenance timers stopped for this boot, load below 0.3 at start.
Status complete_campaign, 128 runs. One repeat: block 6 at 0.67 GHz, 57.2 ms gap in an idle window
(limit 50 ms). Max 37.7 C. Clock policy restored. replay_k1.py reproduces summary.json.

Update plus inference, 0.67 minus 1.33 GHz, t with 7 df:
- total +823.8 uJ [817.6, 829.9] (1708.8 against 885.0 uJ, 48.2% lower at 1.33 GHz). Prediction held.
- above idle -1.29 uJ [-2.57, -0.010]: the interval excludes zero by 0.01 uJ, favoring the lower clock.
  The protocol predicted no direction. 7 of 8 blocks negative.
- common idle reference -6.92 uJ [-8.19, -5.64] (K1: -5.34).
- idle power 4.882 W at 0.67 GHz, 4.903 W at 1.33 GHz.

Across sessions, above idle: K1 -0.49 [-2.21, 1.23], K1R -0.44 [-1.99, 1.11], K1B -1.29 [-2.57, -0.01].
All three point estimates favor the lower clock by 1 to 2% of the 56 uJ above-idle cost. Pooling the 23
paired blocks descriptively gives -0.75 [-1.50, -0.00], at the edge of resolution.

## K4, fixed period (2026-12-05 UTC, archive k4_kria_experiment_incomplete.tar.gz)

Protocol PROTOCOL_K4.md, boot 575c0af6 (same boot as K3). Stopped in block 2 at 0.67 GHz: three units failed
the 50 ms gap rule with one isolated gap each (56, 65 and 66 ms), the last after its repeat. Logger otherwise
sampled every 5.0 ms (99.9th percentile 5.1 ms). Cause: the rule is applied to about 6 minutes of windows per
unit, against under 3 minutes in K1, so a rare scheduler gap per unit is likely. Design error, not the board.
Descriptive only, block 1 (the one complete pair): energy per 10 s period 49.239 J at 0.67 GHz and 49.444 J
at 1.33 GHz (-0.205 J, -0.41%); active window 15.115 against 7.851 J (48.1% lower at 1.33 GHz); power between
requests 4.874 and 4.894 W. Cores used WFI and cpu-sleep-0 between requests. Repeated as K5 (PROTOCOL_K5.md).

## K5, fixed period with prioritized logger (archive k5_kria_experiment.tar.gz)

Protocol PROTOCOL_K5.md, boot 575c0af6. File hashes match FREEZE_K5.sha256. Logger SCHED_FIFO 50 in every unit.
Status complete_experiment, 16 units, no repeats. Gaps over 50 ms: 2 in 16 units (69.2 and 56.3 ms, both at
1.33 GHz, both within the K5 rule and both outside the K4 rule). Independent integration of the raw telemetry
reproduces the unit means to machine precision.

Paired, 0.67 minus 1.33 GHz, 8 blocks, t with 7 df:
- energy per 10 s period: 49.232 against 49.432 J, -0.200 J [-0.243, -0.157], -0.41% [-0.49, -0.32] of the
  1.33 GHz mean; lower at 0.67 GHz in 8 of 8 blocks. Prediction 2 (within +-2%) held. K1 numbers predicted -0.20 J.
- active window: 15.338 against 7.894 J, +7.44 J [7.04, 7.84], 48.5% lower at 1.33 GHz. Prediction 1 held.
- active above idle: -0.008 J [-0.015, -0.001]; active time 3.045 against 1.510 s.
- power between requests 4.874 and 4.893 W (-19.4 mW [-24.1, -14.6]), equal to the idle windows.
