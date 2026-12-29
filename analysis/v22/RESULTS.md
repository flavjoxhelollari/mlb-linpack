# Results for v22

All ± values below are nominal 95% confidence interval half widths. Decisions use unrounded estimates. These analyses reuse the [archived observations](README.md).

## Energy per frame on the Orin NX

The margin is 0.95 times FP32 energy minus FP16 energy over a full frame period. It is positive when FP16 saves more than 5%. Each experiment used four sessions. The forecast used six calibration blocks.

| Experiment | Frames/s | Forecast saving (%) | Measured saving (%) | Margin (mJ/frame) |
| --- | ---: | ---: | ---: | ---: |
| First | 1 | 1.09 ± 0.03 | 1.14 ± 0.13 | −191.39 ± 6.34 |
| **First primary test** | **5** | **5.06 ± 0.14** | **5.37 ± 0.16** | **3.92 ± 1.76** |
| First | 10 | 9.27 ± 0.25 | 9.80 ± 0.11 | 28.20 ± 0.65 |
| **Second primary test** | **4** | **4.12 ± 0.11** | **4.49 ± 0.11** | **−6.68 ± 1.45** |
| Second replication | 5 | 5.06 ± 0.14 | 5.44 ± 0.24 | 4.73 ± 2.60 |

The upper bound at fixed idle power was 2.09 ± 0.37% at one frame per second. At four frames per second the bound permitted a 5% saving, but FP16 fell short. Across both experiments all 40,960 requests met their deadlines. Omitting one session at a time left three of four intervals above zero in the second experiment at five frames per second.

At five frames per second, a hypothetical 0.25 W common load adds 50 mJ per frame to both engines. The required saving increases by 2.5 mJ. The two margins fall to 1.42 ± 1.76 and 2.23 ± 2.60 mJ. Both intervals include zero. This calculation illustrates sensitivity to the measurement boundary. The experiment measured module input power only.

[Forecasts](../edge_ai_v16/expected/forecast_only.csv) · [Measurements](../edge_ai_v16/expected/thresholds.csv) · [Bounds](../edge_ai_v16/expected/bounds.csv) · [Session omissions](../edge_ai_v19/expected/omissions.csv) · [Common load](expected/common_load.csv)

## Training with indexed batches

Each row compares eight pairs of training runs. All 40 pairs saved energy and produced identical final weights within the pair. The ratio compares measured savings above idle per update with the predicted cost of constructing a batch. A value of one represents exact agreement. The percentage column measures total energy from process launch to exit.

| Configuration | Ratio with fixed calibration | Ratio including calibration uncertainty | Total energy saved |
| --- | ---: | ---: | ---: |
| Pi CPU | 0.898 ± 0.048 | 0.898 ± 0.107 | 52.1% |
| Orin NX CPU | 0.942 ± 0.047 | 0.942 ± 0.047 | 38.1% |
| Orin NX GPU | 1.017 ± 0.101 | 1.017 ± 0.102 | 37.6% |
| Orin Nano CPU | 0.942 ± 0.023 | 0.942 ± 0.025 | 35.1% |
| Orin Nano GPU | 0.927 ± 0.035 | 0.927 ± 0.035 | 33.6% |

The Pi ratio interval includes one after accounting for calibration uncertainty. The measured saving remains positive. The sensitivity calculation propagates uncertainty in two independent means using the delta method and Welch degrees of freedom. It preserves pairing within each experiment.

[Training comparisons](../edge_ai_v19/expected/training.csv) · [Calibration uncertainty](expected/training_uncertainty.csv)

## Calibration across restarts

On the Orin NX, paired differences in absolute log error between earlier calibration and calibration in the same block had intervals including zero on all three paths. This held with nine blocks and with three session means. The experiment did not establish equivalence.

[Detector estimates](expected/detector_errors.csv) · [Printed Table 8 values](table8.csv)

## Processor choice

Over seven request sizes, the primary rule used 35.41 J and the loop intercept rule used 37.14 J. Their pooled mean absolute percentage errors were 11.46% and 11.07%. The median rule had both the lowest average percentage error and the lowest total cost among the tested rules.

| Intercept rule minus primary rule | Paired change over four sessions |
| --- | ---: |
| Mean absolute percentage error | −0.457 ± 0.208 percentage points |
| Mean absolute error in the CPU and GPU energy difference | +0.746 ± 0.025 J |
| Cost of one request at each size | +1.731 ± 0.280 J |

Averaging errors across sessions and computing errors after pooling energy measurements give different answers because the absolute values and denominators depend on the session. The paired analysis is retrospective and applies to the measured request mix.

[All five rules](../edge_ai_v19/expected/processor_rules.csv) · [Session scores](../edge_ai_v19/expected/processors.csv) · [Paired changes](expected/paired_rules.csv)
