# G2: grouping contrast across fresh boots (frozen protocol)

Frozen 2026-11-23, before any G2 data. `run_g2.py` copies this file, the runner and
`analyze_g2.py` into every session folder and records their SHA256 in `manifest.json`.

## Question

The EXP006 grouping contrast (q=2 against q=64, eight paired blocks) came from one boot.
It measured a gross saving of 12.68 uJ per update against a frozen forecast of 12.95 uJ.
G2 asks whether that saving holds across independent boots of the same board, and whether the
same frozen forecast still describes it.

## Fixed design

| Item | Value |
|---|---|
| Board and state | Jetson Orin NX, `nvpmodel` 10 W (mode 1), boundary native `VDD_IN` |
| Binary and operands | Frozen E3 cuBLAS training binary and canonical EXP006 operands, hash checked |
| Contrast | updates per graph submission q=2 against q=64 |
| Counts per run | 524288, 1048576, 1572864, 2097152 updates, warmup 200000 updates |
| Block | both q at all four counts, order randomized with seed 20261123 + 10 x session + block |
| Session | one fresh boot, uptime at least 300 s before the first run, smoke check then 3 blocks |
| Planned sessions | 4, each in a boot no earlier attempt used |
| Telemetry | 100 ms, 90 s idle before and after each block, 8 s recovery before each run |
| Numerical gate | W1 and final weights against the canonical reference (1e-5 and 1e-4), and byte identity across q in the smoke check |

## Estimand and analysis

For each block, fit the slope of gross energy, energy above idle and duration against N for each q.
The block contrast is slope(q=2) minus slope(q=64). The session value is the mean over its included
blocks. The primary estimate is the mean of the session values, with a t interval on sessions
(3 degrees of freedom with four sessions). Blocks are not treated as independent across sessions.

Frozen forecasts (computed before the EXP006 contrast and unchanged): time 2.115 us, gross 12.95 uJ,
above idle 2.44 uJ per update.

## Decisions

* D1, primary: the gross saving replicates if the lower bound of the session level 95% interval is
  above zero and every valid session has a positive mean.
* D2: the gross forecast of 12.95 uJ lies inside that interval.
* D3: the time saving is within 5% of the forecast of 2.115 us.
* The saving above idle is claimed only if its interval excludes zero. Otherwise it is reported as
  unresolved, with the sensitivity to one reporting step of 0.155 W.

## Quality rules (fixed before data)

* A block is excluded if its idle reference drifts by more than 0.10 W between the windows before
  and after. Exclusions are listed in the output.
* A session is valid if it completed and kept at least 2 blocks. With fewer than 3 valid sessions the
  analysis reports no decisions. A failed or invalid session is repeated after a reboot. Every attempt
  is logged in `~/MLB_G2/attempts.csv` and reported.
* Any power gap above 0.30 s, a weight mismatch or a mode other than 10 W stops the run.

## Secondary

* The EXP006 boot is added as a fifth session value and the interval is reported again. It is
  secondary because its result was known when G2 was planned.
* Variance components: pooled within session block SD and the between session component.

## Planning numbers

The EXP006 block SD of the gross contrast was 3.02 uJ. With 3 blocks per boot and no boot effect the
session interval half width is about 2.8 uJ. D1 fails at a true saving of 12.7 uJ only if the boot to
boot SD exceeds about 7.8 uJ, more than half the effect. Expected bench time is about 40 minutes per
session plus reboots, about 3 hours in total.

## Not in scope

A second layer size needs a rebuilt binary and is a separate experiment.
