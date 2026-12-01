# T1 amendment 2 (18 November 2026, after the first campaigns)

Companion to `PROTOCOL_T1.md`, which stays unchanged so its frozen hash remains verifiable. Endpoints,
forecasts, decision rules, quality gate and analysis are unchanged.

## What happened

Both boards carried CPU load from outside the test between about 14:16 and 14:30 local time on
18 November, while both campaigns were running.

- **Pi 5, blocks 7 and 8.** These blocks passed every T1 check, because T1 inherited only the
  idle drift rule. The PMIC core rail during the processes of block 8 read 1.75 to 2.30 W, against
  0.82 to 0.93 W in blocks 1 to 6. Block 7 read 1.15 W in one process. Both idle windows of both blocks
  stayed at 0.42 to 0.43 W, so the extra load appeared only while the test processes ran. This
  failure mode is the one found in B1 (`PROTOCOL_B1.md`, amendment 2).
- **Jetson, block 5.** Rejected twice by existing rules: idle drift 0.64 W in attempt 1, a 0.55 s
  telemetry gap in attempt 2. In both attempts tegrastats shows 25 to 35% mean utilization on CPU
  cores 1 to 3. All T1 work is pinned to core 0, and cores 1 to 3 read at most 4.9% in blocks 1 to 4 and
  the smoke block. Blocks 6 to 8 never ran.
- Jetson block 3 and Pi block 4 each lost one attempt to a dropped SSH session (SIGHUP). Their second
  attempts completed.

No source has been identified yet. Results are reported with that stated.

## Added acceptance rule (external load), applied to every T1 block, first folder and reruns

- **Pi 5.** The core rail rule of `PROTOCOL_B1.md` amendment 2, unchanged and frozen before T1 began:
  mean core rail in each idle tail at most 0.60 W, and the core rail mean of every process within
  0.15 W of the block median.
- **Jetson.** Mean utilization of cores 1 to 3 from tegrastats at most 10% in each idle tail and in
  every process window. The threshold was chosen after seeing blocks 1 to 5: clean blocks read at most
  4.9%, and the rejected block read 25 to 35%.

Implementation: `t1_guard.py`, called by `run_t1.py` on every new block and by `merge_t1.py` on the
first-folder blocks.

## Retroactive result on the first folders

| Board | Scored from the first folder | Rejected |
|---|---|---|
| Pi 5 | blocks 1 to 6 (worst deviation 0.070 W) | 7 (0.214 W), 8 (0.290 W) |
| Jetson | blocks 1 to 4 (worst 4.9%) | 5, both attempts (34.9%, 34.7%) |

## Reruns

The missing blocks rerun in a new folder per board, `~/MLB_T1_<board>_a2`, with the same block
numbers and therefore the same seeded orders, the same inputs, worker and machinery, and the external
load rule live: Pi blocks 7 and 8, Jetson blocks 5 to 8. Each new folder starts with an unscored smoke
block. `merge_t1.py` assembles the eight scored blocks per board and runs the frozen analysis.
Every attempt that is not scored is listed with its reason in `merge_report.json`, and reported.
