# T1 amendment 4 (18 November 2026, after the amendment 3 campaign stopped)

Companion to `PROTOCOL_T1.md` and amendments 2 and 3, all unchanged. Endpoints, forecasts, decision rules,
quality gate and analysis are unchanged.

## What happened in `~/MLB_T1_jetson_a3`

- The smoke block and blocks 1 to 4 passed every rule, but cores 1 to 3 read 5.3 to 7.2% in both idle
  tails of every one of those blocks, against at most 2.8% in the clean blocks before the upgrade, and idle
  power read 5.06 to 5.10 W against 4.97 to 5.03 W. The background ran from the upgrade until about 16:26
  local time and then stopped. Its source is not identified.
- It biased the measurements while passing the 10% rule. Block 5, attempt 2, the first block without it
  (idle 4.965 W, cores 1 to 3 at 0.9%), matches the blocks before the upgrade: CPU training loop 16.5 s,
  10.4 J above idle and 92.4 J gross, against 16.3 to 16.9 s, 9.5 to 10.3 J and 91 to 94 J. Blocks 1 to 4 of
  a3 read 17.6 to 18.8 s, 11.8 to 12.2 J and 101 to 108 J. The slowdown first read as an effect of the
  upgrade was this background load.
- Block 5, attempt 1, failed on idle drift (0.115 W) as the background stopped. Block 6 failed twice on
  process load of 12.1% and 35.0% on cores 1 to 3, between 16:42 and 16:52, while diagnostic commands
  (`find`, `zgrep`) ran on the board from a second session. The runner stopped there.

## Added rule, frozen before the new folder

On the Jetson, at least one of the two idle tails of a block must show cores 1 to 3 at or below 3%. A
steady background raises both tails, while the end of the previous block can raise only the first. The
10% limit on every idle tail and process window stays. Applied to every Jetson block so far, the rule
passes old blocks 1 to 4 and a3 block 5 and rejects a3 blocks 1 to 4 (both tails 5.3 to 7.2%). The
threshold was chosen after seeing these blocks and is declared as such.

## Decision

All eight Jetson blocks run again in `~/MLB_T1_jetson_a4` under the added rule, after a smoke block, with
no other session on the board. The a3 folder is kept and reported, and none of its blocks is scored.
`merge_t1.py` lists every attempt of the first, a2 and a3 folders with its reason.

## Correction to the software record (amendment 3)

`/var/log/dpkg.log` shows the NVIDIA L4T packages upgraded from 36.4.3 to 36.4.7 on 2 July 2026, before
every campaign of the paper. `/etc/nv_tegra_release` still reads R36.4.3. The running kernel on 6 November
was the 36.4.7 build (5.15.148-tegra, built 18 September 2025). The 18 November upgrade configured
`nvidia-l4t-kernel` again at the same version 36.4.7, at 14:56. The NVIDIA stack is therefore 36.4.7
throughout, and the release file is stale.
