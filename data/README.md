# Raw measurements

One folder per experiment, holding the final archive or archives of that experiment as retrieved from the
boards. Retried and interrupted launches are not included as separate files, but every repeated block is
recorded inside its archive. [`../docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md) lists what each folder
supports in the paper and describes the archive contents.

| Folder | Archives | Board |
|---|---|---|
| `b1_build_agreement` | training, inference | Pi 5 |
| `c1_graph_comparison` | training | Jetson |
| `e2_inference_repeatability` | inference | Jetson |
| `g2_grouping_replication` | sessions 1 to 4 | Jetson |
| `l1_loop_ladder` | Pi, Jetson (campaign and profiles) | both |
| `n1_framework` | Pi and Jetson, training and inference | both |
| `n3_arithmetic_probe` | Pi, Jetson | both |
| `p1_log_pipeline` | campaign | Pi 5 |
| `s1_detector_calibration` | calibration | Jetson |
| `t1_classifier_task` | Pi (first folder and amendment 2), Jetson (amendment 4) | both |
| `t2_detector_transfer` | campaign | Jetson |
| `t3_detector_restarts` | sessions 1 to 3 | Jetson |
| `t4_fp16_detector` | build, smoke and session | Jetson |
| `x1_processor_selection` | sessions 1 to 4 | Jetson |

Paths inside the archives are those of the measurement accounts on the boards.
