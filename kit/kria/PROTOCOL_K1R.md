# K1R: replication of K1 in a second session

Declared on 2 December 2026, after K1 and before any K1R data.

* Identical kit: runner 37d347ab..., logger ac5cfaf0..., PROTOCOL_K1.md 3e5a675b..., same archived
  source, operands, seeds, order, counts, acceptance rules and estimator. Run on a different day from K1.
* K1 remains the primary estimate. K1R is reported beside it, never pooled into it.
* Replication criteria, stated before data:
  1. Total energy, update plus inference: the paired 666 minus 1333 MHz difference has a 95% interval
     above zero (K1: +826.7 uJ [816.7, 836.6]).
  2. Energy above idle, update plus inference: the K1R interval for the paired difference overlaps
     the K1 interval [-2.21, 1.23] uJ.
  3. Energy above idle per update at each clock: the K1R mean lies within 10% of K1 (56.07 and 56.56 uJ).
* Any failure of a criterion is reported as such. No block is dropped after the data are seen.

## Note added before K1R data (2 December 2026, 23:00 ET)

K1R started at 03:41 UTC on 3 December 2026, about one hour after K1 ended, on the same boot
(uptime 16 days) and without a restart in between. Runner hash checked (37d347ab...), no other user
logged in over SSH. K1R is therefore a second session on the same boot. It tests repeatability across
sessions, not across restarts, and is reported that way.
