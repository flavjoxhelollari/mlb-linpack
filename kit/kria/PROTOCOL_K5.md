# K5: K4 repeated with a prioritized logger and a gap rule for long windows

Written 2026-12-04, after K4 stopped and before any K5 data exist.

## Why K5

K4 (PROTOCOL_K4.md) stopped in block 2. Three units failed the 50 ms gap rule, each with one isolated gap of
56 to 66 ms in about 6 minutes of logging, while the logger otherwise sampled every 5.0 ms (99.9th percentile
5.1 ms). K1 and K3 saw the same kind of gap once or twice. K4 applies the rule to about 6 minutes of windows per
unit against under 3 minutes in K1, so one such gap per unit is likely and the 16 units cannot be expected to
complete. The outcomes of K4 block 1 were seen before this protocol was written. They are reported descriptively
and do not enter K5. The predictions below are those of PROTOCOL_K4.md, unchanged.

## Changes from K4, and only these

1. The INA260 logger runs at SCHED_FIFO priority 50, set by a root helper started once at the beginning of the
   experiment, as the K1 clock helper is.
2. Gap rule for every scored period and both idle windows: no single gap above 100 ms, and the summed duration
   of gaps longer than two poll intervals (10 ms) at most 1.5% of the window. Over a 10 s period, 150 ms of gaps
   at the largest power step observed between request and idle (about 0.4 W) change the integral by at most about
   0.03 J, 0.06% of the energy per period, against a predicted effect of about 0.2 J. The limits were set from
   the K4 telemetry, where single gaps of 56 to 66 ms occupied up to 0.66% of a period.
3. Each unit records its number of gaps above 50 ms and its largest gap.

Everything else follows PROTOCOL_K4.md: request program `src/k4_periodic.cpp`, 9,000 updates and one inference
per request, 10 s period, 3 warm-up and 24 scored requests per unit, 8 blocks in alternating order, one repeat
per unit, and the other acceptance rules.

## Predictions (from PROTOCOL_K4.md)

1. Active window: total energy lower at 1.33 GHz, with the paired interval excluding zero.
2. Full period: the 95% interval of the difference per period, divided by the mean at 1.33 GHz, lies within
   plus or minus 2%.

Both are reported whatever they show. If K5 stops early it is reported as incomplete and analysed descriptively.
