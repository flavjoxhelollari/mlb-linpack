# Results for manuscript v19

Run [the review replay](../../README.md#reproduce-v24) from the repository root. These analyses reuse the original trials. The sensitivity calculations add no experimental sessions. The links below open checked snapshots. Generated files with the same names appear in the corresponding `output/` directory.

## 1. A target for periodic detection

Figure 1 and Table 5 use total module energy for a full frame period, including the wait. A positive margin means that FP16 saves more than 5% of FP32 energy. The margin in joules per frame is `0.95 × FP32 − FP16`. The ceiling assumes unchanged FP32 idle power and nonnegative energy above idle.

| Orin NX test | Frames/s | Forecast | Measured saving [95% interval] | Ceiling | Margin [95% interval], mJ/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 1 | 1.09% | 1.14% [1.01, 1.28] | 2.09% | −191.39 [−197.73, −185.05] |
| First, primary | 5 | 5.06% | 5.37% [5.20, 5.53] | 9.70% | +3.92 [2.16, 5.69] |
| First | 10 | 9.27% | 9.80% [9.69, 9.91] | 17.60% | +28.20 [27.56, 28.85] |
| Second, primary | 4 | 4.12% | 4.49% [4.38, 4.60] | 7.55% | −6.68 [−8.13, −5.23] |
| Second, replication | 5 | 5.06% | 5.44% [5.20, 5.68] | 9.36% | +4.73 [2.13, 7.33] |

Each test used four sessions. Nominal 95% Student intervals use session means. All 160 windows passed the agreement check and all 40,960 frame periods met their deadlines. Agreement measures consistency with reference predictions. At five frames per second in the second test, three of four intervals stayed above zero when one session was omitted. Omitting session four gave [−0.08, 9.77] mJ per frame.

The projection of **29.24 [27.87, 30.61] J saved per kilometer** assumes 10 m/s and one frame every two meters, or 500 frames per kilometer. It covers the module only. Camera and propulsion energy were outside the measurement boundary.

* [Savings](../edge_ai_v16/expected/thresholds.csv), [ceiling and timing checks](../edge_ai_v16/expected/bounds.csv) and [margins](expected/margins.csv). H is the margin if work above idle could be eliminated. M is the measured FP16 margin.
* [Forecast comparison](expected/forecast_comparison.csv). The task forecast used consecutive real images. Synthetic forecasts and substitutions of measured test idle power are retrospective checks.
* [Session sensitivity](expected/omissions.csv). Zero denotes all four sessions. Values 1 through 4 identify the omitted session. These rows also cover processor choice.

## 2. Work outside the model call

[Table 7 and Figure 6](classifier.py) compare the classifier with a simplified model. Pi and Orin NX training uses the measured loop. Inference uses differences between 200 and 100 passes on the Pi and between 80 and 40 on the Orin NX, divided by the difference in pass count. The [Nano ratios](../edge_ai_v16/expected/nano_transfer.csv) come from the base replay.

**Boundary check.** The v19 [Figure 6 input](expected/classifier.csv) uses the process slope for inference on the Pi and Orin NX. [Table 7](expected/classifier_loop.csv) uses the loop slope. For Orin NX CPU inference the geometric ratios are 3.596 and 3.601, respectively. Both definitions give the same classification against the factor of two criterion. The replay writes the manuscript rendering as `Classifier_transfer.pdf` and the rendering aligned to Table 7 as `Classifier_transfer_loop.pdf`.

Figure 7 compares batch construction at identical update counts and final weights. Each configuration contributed eight pairs. The Pi ran 5,600 updates per process and the Jetsons ran 2,800. Process savings compare mean total energies. Loop savings use energy above idle.

| Configuration | Pairs with lower total energy | Process saving |
| --- | ---: | ---: |
| Raspberry Pi 5 CPU | 8/8 | 52.1% |
| Orin NX CPU | 8/8 | 38.1% |
| Orin NX GPU | 8/8 | 37.6% |
| Orin Nano CPU | 8/8 | 35.1% |
| Orin Nano GPU | 8/8 | 33.6% |

See [paired energy checks](expected/training.csv) and [batch estimates](../edge_ai_v16/expected/batch_savings.csv). The measured savings per update were 90% to 102% of the fixed forecasts.

## 3. Processor selection

[Table 9](expected/processor_rules.csv) uses 336 Orin NX trials across four sessions, six blocks per session, seven request sizes and two processors. A policy handles one request at each size. The primary rule was tested prospectively. The other four comparisons were retrospective.

| Rule | Mean absolute percentage error | Mean absolute error in CPU minus GPU energy | Total over seven requests |
| --- | ---: | ---: | ---: |
| Mean overhead, primary | 11.46% | 0.382 J | 35.41 J |
| Loop intercept | 11.07% | 1.136 J | 37.14 J |
| Median overhead | 6.62% | 0.138 J | 35.12 J |
| Direct affine fit | 11.90% | 1.187 J | 37.14 J |
| Shortest runtime | n/a | n/a | 36.07 J |

The intercept rule reduced percentage error but increased total cost by **1.73 [1.45, 2.01] J** relative to the primary rule. That contrast stayed positive in all four omission checks. For the primary rule versus always using the GPU, only one of four reduced intervals excluded zero. The median rule achieved the lowest error and cost among the tested rules for this request mix.

[Session estimates](expected/processors.csv) support the comparisons in Sections S8 and S16. [review_checks.py](../../review_checks.py) reads the frozen crossover counts, verifies the choice at each size and recomputes the errors, excess energy and regret. The runtime rule has no energy prediction.

## Replay boundaries

[Base inputs](../edge_ai_v16/INPUTS.sha256) and [additional inputs](INPUTS.sha256) are verified before use. Checks compare regenerated tables with stored values, allowing floating point differences. The intervals describe repeated measurements on the tested devices. They exclude systematic sensor error. See the [base results](../edge_ai_v16/RESULTS.md) for recorded Nano workloads and the limits of the data.
