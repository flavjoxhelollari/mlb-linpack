# Measuring and Predicting Energy Consumption in Edge AI Systems

See the [results](RESULTS.md) and [experiment index](EXPERIMENTS.md). This offline analysis covers all 21 completed Nano studies and the main comparisons in the paper. It does not connect to a board, fetch a model or execute anything embedded in a measurement archive. The data cover the measured platforms and workloads. Reproducing a numerical result does not establish the absolute accuracy of the monitors.

## Run from the directory containing this file

Use Python 3.12, or a compatible environment with the packages in requirements.txt. For a fresh environment on macOS or Linux, run

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt

With the packages available, the complete offline command is

    bash reproduce.sh

The script verifies the input files and two protocols, recomputes the estimates and stops on a failed numerical check. It writes the tables and three vector plots to output/. Figures use a portable font in this distribution.

## Where to find the results

| Output | Evidence and interpretation |
| --- | --- |
| nano_inventory.csv, nano_blocks.csv, nano_summary.csv | Accepted blocks, every block metric and arithmetic means with nominal 95% Student intervals across blocks. These intervals describe repeatability within a session. |
| nano_grouping.csv, nano_transfer.csv, nano_s1_forecasts.csv | Time at held out grouping settings, classifier ratios conditional on calibration and the detector design check. |
| bounds.csv | Savings ceiling from resident FP32 idle power and margin decisions under both 97 ms shifts. |
| Jetson_Energy_Comparison.pdf and jetson_comparison.csv | Five paired framework blocks per Jetson. Comparisons use the CPU on the same board. |
| sessions.csv and thresholds.csv | Fig. 1c, Table 5 and Table S10. Integrate all 160 module windows over the full 256 periods. Calculate precision means within each session. Use four separate session estimates per experiment and rate. Report T5 and T6 separately. |
| forecast_only.csv | Supplement S11. Six consecutive image blocks per board predict periodic savings. The Nano entries are forecasts. |
| scope.csv | Fig. 9. Differences in saved energy and percentage savings between the complete detector and model alone. Units are mJ and percentage points. |
| batch_savings.csv and Batch_savings_Nano.pdf | Fig. 8 and Table S4. Each pair has the same batch order. Per update savings use geometric mean ratios above idle. Total process savings compare means, with 5,600 updates on Pi and 2,800 on each Jetson. |
| Nano_ablation.pdf | Fig. S12. Each configuration adds one component. Increments depend on that order. The same Nano session supplied the arithmetic measurements in Table S1. |
| decisions.csv | Table 9. Four forecast rules scored retrospectively. Error uses 14 processor and size means. Joules sum one request of each size. The printed interval for the cost difference uses four session means. |

Inputs retain only operational fields needed for analysis. module.csv.gz uses a separate clock origin per block. Match its study, session and block to periods.csv. Values are module power in mW and time in ns. Box counts and deadline misses are recorded outcomes. consecutive.csv contains image slopes, not individual detections. batches.csv contains paired trial values, the forecast fixed for each path and archived final weight differences. components.csv records block metrics from the Nano. For the arithmetic comparison a graph contains eight kernels, while the reference already counts updates. x1_trials.csv contains 336 process measurements. The final choices and alternate estimates are in x1_frozen_predictions.json. Only the primary rule was evaluated prospectively.

The margin is 0.95 times the FP32 cost minus the FP16 cost. The two power columns in thresholds.csv represent different hypothetical loads that would drive the mean margin to zero. A negative threshold indicates a deficit. No external measurements are present.

## Trace format and verification

Each Nano NPZ contains unsigned integer time increments in ns and power in mW.
Load it with pickle disabled. The first sample time and end of the second idle
window are relative to the end of the first idle window in nano_windows.json.
Use cumulative time increments to recover the remaining times. For each block,
integrate each of the two 60 second idle tails. Interpolate idle power between
their midpoints at the midpoint of the measured interval. Subtract idle power
times duration to obtain energy above idle. Fit a free intercept for operations
measured at four counts. Use launch to exit for processes and a to b for loops.

The analysis compares regenerated metrics with nano_expected.json only after
integration. The tables in expected/ are regression checks. The replay tolerates
relative differences of 2e-8 and absolute differences of 2e-12. An optional
author utility, export_nano.py, takes the original cumulative ZIP and a new
directory as arguments. It checks the source digest and each accepted raw
manifest before exporting selected fields. The public replay never needs the ZIP.

For the periodic detector, periods.csv distinguishes baseline idle_W from
pre_resident_W and post_resident_W with the model loaded. The latter two
supply the ceiling. Detection agreement is recomputed from match and box
counts. Saved outcomes and power traces cannot independently verify detections
or model weights. See the original T5 and T6 protocols for acquisition details.

## Scope and provenance

This package supports selected figures and claims. It does not include model weights, COCO images, device identities, the site photo, full machine logs or launch scripts. Rechecking tensors, rerunning inference and resampling every instrument require the original research records. Earlier platform measurements and code are available in the [historical repository](https://github.com/flavjoxhelollari/mlb-linpack/tree/54e716f2a10019e8fba531c3082d2f8f0e65f39b).

This is a release candidate. The authors have not selected a license or assigned an archival identifier.
