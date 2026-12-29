# Results from the public replay

## When does half precision meet a 5% target?

The Orin NX processed the same images at a fixed rate with FP32 and FP16.
Each rate has four paired session means. The margin is 95% of the FP32
period energy minus the FP16 period energy. A positive margin meets the
target. The ceiling assumes the original FP32 idle power throughout the
period and nonnegative energy above idle. It is a limit on possible savings
under those assumptions.

| Test | Frames/s | Forecast | Measured saving, nominal 95% interval | Ceiling | Margin, mJ/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| T5 | 1 | 1.09% | 1.14% [1.01, 1.28] | 2.09% | −191.39 |
| T5 primary | 5 | 5.06% | 5.37% [5.20, 5.53] | 9.70% | +3.92 |
| T5 | 10 | 9.27% | 9.80% [9.69, 9.91] | 17.60% | +28.20 |
| T6 primary | 4 | 4.12% | 4.49% [4.38, 4.60] | 7.55% | −6.68 |
| T6 repeat | 5 | 5.06% | 5.44% [5.20, 5.68] | 9.36% | +4.73 |

At four frames per second the ceiling leaves room for a 5% saving, but
FP16 falls short. The T6 margin intervals are [−8.13, −5.23] and
[2.13, 7.33] mJ per frame. Both point forecasts classify the target
correctly while underestimating savings. The 5 FPS forecast interval
includes 5%. These observations do not identify the exact crossing rate.
No recorded window failed the deadline or detection agreement criteria.
Shifting both integration endpoints together by 97 ms in either direction
preserved all five decisions.

[Forecasts](expected/forecast_only.csv) · [Session means](expected/sessions.csv) · [Intervals](expected/thresholds.csv) · [Timing checks](expected/bounds.csv)

## What work does the model forecast omit?

On the Nano, the geometric mean ratio of measured classifier energy above idle
to the synthetic model forecast was 5.47 for CPU training, 4.28 for GPU
training, 8.32 for CPU inference and 1.85 for GPU inference. The
[intervals](expected/nano_transfer.csv) condition on the five calibration
blocks. The [batch comparison](expected/batch_savings.csv) measured 35.1%
and 33.6% lower total training process energy on the Nano CPU and GPU when
indexed batches replaced the standard loader.

On consecutive images, changing precision saved 14.77 mJ more per image
on the Nano for the whole detector than for the model alone. The relative
saving was 5.94 percentage points smaller. The [corresponding NX differences](expected/scope.csv)
were +22.82 mJ and −10.96 points. Periodic savings on the Nano remain predictions.

## Does lower prediction error imply a cheaper choice?

Across seven Orin NX requests the loop intercept rule averaged 11.07% error
and the primary rule 11.46%. The former cost 1.73 J more [1.45, 2.01].
This is a retrospective pairwise comparison. Among [all four rules](expected/decisions.csv),
the median overhead rule achieved both the lowest error and lowest cost.
The [Nano detector calibration](expected/nano_s1_forecasts.csv) chose the GPU
at all seven proposed counts. It supplies no evidence of a gain over always
using that processor.
