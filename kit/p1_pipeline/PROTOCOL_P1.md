# PROTOCOL P1: energy of the classifier pipeline from raw logs (Raspberry Pi 5)

Frozen 2026-11-23, before any P1 data. Covered by SHA256 in `inputs.json` at every launch:
`p1_worker.py`, `analyze_p1.py`, this file, `inputs/all_windows.npz`, `inputs/all_predictions.npy`,
and the inputs checked by `run_p1.py` (log archive, checkpoint, original script, frozen predictions).

## Question

T1 measured the classifier from prepared features and states that log decoding and feature extraction
are outside the task. P1 measures the boundary a deployment would actually charge: raw compute log in,
predictions out. It asks

1. whether the measured T1 inference cost, scaled to the windows produced, predicts the pipeline cost
   within a factor of two (PF1, primary, decided),
2. whether the model step measured inside the pipeline agrees with the T1 inference cost (PF2, decided),
3. what shares of the pipeline go to reading, to windowing and features, and to the model (reported).

PF1 is expected to fail by a large factor. It is prespecified because its size is the result: it is the
error of a forecast drawn at the model boundary when energy is charged at the application boundary.

## Inputs

- The 54 raw compute logs of EXP-2026-006 (18 conditions x 3 repeats, 972,054 data rows), archive
  SHA256 `dc7a2c06...`, extracted once on the Pi to `~/MLB_P1_logs`.
- The functions of `build_exp006_classifier.py` unchanged (`parse_header`, `make_windows`: 5 s trim,
  1 s windows, 18 features), executed from its data section.
- The frozen checkpoint `tiny_mlp.pt` with its stored standardization.
- Derived, frozen here: `all_windows.npz` (9,180 windows, features, condition and family in the order of
  the original script) and `all_predictions.npy` (the checkpoint's prediction for every window; on the
  2,040 held out windows it equals T1's frozen predictions).

## Rungs (one newly launched process each, pinned to core 0, one PyTorch thread)

| Rung | Work per pass over the 54 logs |
|---|---|
| parse | `parse_header` and `pd.read_csv(path, comment="#")` per log |
| features | `make_windows` per log (its own read, trim, windows, features) |
| pipeline | features, standardization, then the checkpoint one window at a time (batch 1, as the T1 inference process) |

Each rung runs at 1 and 3 passes. Files are read from the page cache after the warm up, so storage
energy is outside the measurement.

## Quality (last pass of each process)

- parse: total rows equal 972,054.
- features: 9,180 windows in the frozen order of conditions and families, every feature within 1e-5
  relative of `all_windows.npz`. The tolerance allows last bit differences between pandas versions.
- pipeline: as features, and every one of the 9,180 predictions equal to `all_predictions.npy`.
- A failed gate fails the block attempt.

## Acquisition

The T1 Pi machinery of `../run.py` unchanged: PMIC rail sum at 10 Hz, 60 s idle and 45 s tail before and
after each block, 3 s recovery, 1 s maximum gap, idle drift at most 0.10 W, temperature at most 60 C, CPU at
1.5 GHz through the clock helper, CPU0 clock recorded for process windows, and the core rail external load
rule (PROTOCOL_B1.md amendment 2). Every launch runs one discarded process of each rung. A smoke block with
20 s idle and a 15 s tail runs first and is not scored. Then eight blocks of six processes in a seeded
random order (seed 261123300 + block). A block that fails a check is repeated once.

## Endpoints and decisions (`analyze_p1.py`)

Per block and rung, the marginal cost of one pass is (E(3 passes) - E(1 pass)) / 2 over process windows,
for net energy, gross energy and time. Blocks are the units, eight of them.

- PF1 (primary, net): forecast per pass = T1 Pi inference pass net energy, 0.28902 J per 2,040 windows,
  times 9,180 / 2,040 = 1.3006 J. Consistent if the 95% interval of the geometric mean of block ratios
  (measured pipeline over forecast) lies in [0.5, 2], inconsistent if wholly outside, unresolved otherwise.
  Gross (forecast 5.8972 J) is decided with the same rule and reported as secondary.
- PF2: the model step, pipeline minus features, against the same forecast and rule. This is a difference
  of two large measurements and may be unresolved.
- Shares of the pipeline pass, with intervals: parse, windowing and features (features minus parse),
  model step (pipeline minus features).
- Also reported: energy of one complete process at one pass, the deployment cost of classifying all logs
  once from a cold start.

## Planning numbers

A local test of the worker on x86 took 1.0 s per parse pass, 12.3 s per features pass and 11.4 s per
pipeline pass, with 2 s of setup. The Pi is expected to be about twice as slow, giving about 7 minutes per
block and about one hour in total. The T1 inference pass predicts about 1.3 J net per pipeline pass.

No amendment is made after data without a dated entry below that states what changed, why, and when.

## Amendments
