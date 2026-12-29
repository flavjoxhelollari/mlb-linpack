# Reproducing the v22 analysis

Follow the [installation and replay instructions](../../README.md#reproduce-v22). The [results](RESULTS.md) report the observations and their limits. All additional analyses are retrospective. They reuse archived measurements without adding board sessions.

## How the replay works

1. The root script recomputes the base and v19 tables in their original folders. The v22 scripts consume those regenerated results.
2. [extract.py](extract.py) checks the [input hashes](INPUTS.sha256) and reads only the specified CSV members of five compressed archives. Two archives supply 48 loop observations from 24 pairs on the Pi and Orin NX. Three supply 108 Orin NX detector processes. The earlier forecast comes from [the frozen calibration](../../kit/t3_detector/FORECAST_T3.json). The Nano observations come from the [Nano loop archive](../edge_ai_v16/data/nano_l1.npz) through the base replay.
3. [sensitivity.py](sensitivity.py) checks the two extracted files against the SHA256 digests of the v22 analysis inputs. It recomputes the four [result tables](expected/) and checks their values with relative tolerance 1e-7 and absolute tolerance 1e-10.
4. [check_tables.py](check_tables.py) compares the ten classifier ratios and their confidence limits with [Table 7](table7.csv). It checks both deviations around each geometric mean and the paired errors against [Table 8](table8.csv). The two CSVs record the precision printed in the manuscript. They are used only for verification.
5. [figures.py](figures.py) generates the periodic detection and batch construction plots. [verify.py](verify.py) checks the Figure 1 SVG labels and the PDF headers and footers. The classifier plot comes from [the loop analysis](../edge_ai_v19/plots.py).

Generated files go to the ignored `output/` directories. The scripts leave tracked data and source files untouched. Reproduction requires no access to the manuscript, LaTeX source or laboratory network.

## Interpreting the outputs

| File in output/ | Interpretation |
| --- | --- |
| training_uncertainty.csv | Mean savings per update divided by the calibration estimate. The fixed analysis retains the original forecast. The sensitivity analysis uses unrounded calibration means and independent sets of eight blocks. |
| detector_errors.csv | Geometric mean ratios and log scale intervals. The paired change in absolute log error uses earlier calibration minus calibration in the same block. The last column uses session means. |
| common_load.csv | Margin for a 5% saving in mJ per frame. The hypothetical load applies for the full frame period. A negative threshold means that a nonnegative common load cannot make the mean margin positive. |
| paired_rules.csv | Intercept rule minus primary rule over four paired sessions. MAPE changes are in percentage points. The other two changes are in joules. |
| figure6_table7.csv | Geometric mean classifier ratios and interval endpoints before display rounding. Both numerator and denominator use the loop boundary. |

Columns ending in `hw`, along with `hw_both` and `half_width`, are nominal 95% confidence interval half widths. The original ratio limits remain in the CSVs when intervals are asymmetric. The measurements describe repeatability on the tested units. They do not include systematic sensor error.
