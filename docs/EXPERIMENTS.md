# Experiment index

Each experiment has a frozen protocol, a runner in `kit/`, a final raw archive in `data/raw/` and a place in
the paper. Commands are run from `kit/` on the workstation, with `JETSON_HOST` and `PI_HOST` set (Kria commands are in
`kit/kria/README.md`). Every
command retrieves its archive to `~/Downloads` (override with `MLB_RETURN_DIR`).

## Software changes at fixed work (Section 5.1)

| ID | Experiment | Protocol and runner | Raw archive | Paper |
|---|---|---|---|---|
| C1 | Jetson processor confirmation against the full GPU search: CPU, cuBLAS graph and PyTorch CUDA Graph, 16 blocks | `kit/PROTOCOL_C1.md`, `kit/run.py` | `data/raw/c1_graph_comparison` | Table 3, lower rows |
| G2 | Replication of the grouping contrast, $q=2$ against $q=64$, four sessions after restarts | `kit/g2_grouping/` | `data/raw/g2_grouping_replication` | Table 4 |
| N1 | Framework comparison on the reference layer: PyTorch eager, CUDA Graph, NumPy, ONNX Runtime | `kit/run.py` | `data/raw/n1_framework` | Supplementary Fig. S5 |
| N3 | Register arithmetic probe against the reference update | `kit/run.py` | `data/raw/n3_arithmetic_probe` | Supplementary Table S1 |
| E2 | Repeatability of the Jetson CPU reference inference, eight fresh blocks | `kit/run.py` | `data/raw/e2_inference_repeatability` | Supplementary Table S1 |
| B1 | Agreement between the archived and fixed count Pi builds | `kit/PROTOCOL_B1.md`, `kit/run.py` | `data/raw/b1_build_agreement` | Supplementary Tables S1 and S8 |
| K1 | Kria reference operation at 0.67 and 1.33 GHz, eight blocks | `kit/kria/PROTOCOL_K1.md`, `kit/kria/run_kria.py` | `data/raw/k1_kria/k1_kria_campaign_*` | Table 3, Supplementary Table S2, Fig. S2 |
| K2 | Repeat of K1 on the same boot, stopped after seven complete blocks by an automatic package update | `kit/kria/PROTOCOL_K1R.md`, `kit/kria/run_kria.py`, replay `kit/kria/replay_k2.py` | `data/raw/k1_kria/k1r_kria_campaign_*_incomplete` | Supplementary Table S2, descriptive |
| K3 | Repeat of K1 on a new boot with the update timers stopped | `kit/kria/PROTOCOL_K1B.md`, `kit/kria/run_kria.py` | `data/raw/k1_kria/k1b_kria_campaign_*` | Supplementary Table S2 |
| K4 | One request every 10 s at both clocks, stopped in block two on the 50 ms gap rule | `kit/kria/PROTOCOL_K4.md`, `kit/kria/run_k4.py` | `data/raw/k1_kria/k4_kria_experiment_incomplete` | Supplementary Section S4, descriptive |
| K5 | K4 repeated with the logger at real time priority and a gap rule for long windows | `kit/kria/PROTOCOL_K5.md`, `kit/kria/run_k5.py` | `data/raw/k1_kria/k5_kria_experiment` | Fig. 3, Supplementary Section S4 |

```bash
bash run_from_mac.sh jetson campaign c1
bash run_from_mac.sh jetson g2 session 1        # sessions 1 to 4, one per restart
bash run_from_mac.sh pi pilot n1 train           # then: campaign n1 train, and the same for infer
bash run_from_mac.sh pi campaign b1 train
```

## Transfer to complete tasks (Section 5.2)

| ID | Experiment | Protocol and runner | Raw archive | Paper |
|---|---|---|---|---|
| T1 | Telemetry classifier, training and inference from prepared features, eight blocks per board | `kit/t1_complete_task/` | `data/raw/t1_classifier_task` | Table 5, Fig. 6a |
| P1 | Pi inference pipeline from cached raw logs, three stages | `kit/p1_pipeline/` | `data/raw/p1_log_pipeline` | Fig. 6b |
| L1 | Classifier loop ladder from the synthetic loop to the task loop, eight blocks per board | `kit/l1_loop_ladder/` | `data/raw/l1_loop_ladder` | Fig. 5, Supplementary Table S3 |
| D1 | DataLoader replaced by indexed slices that yield the same batches, eight blocks per board | `kit/d1_dataloader/` | `data/raw/d1_dataloader` | Supplementary Table S4 |
| S1 | YOLO11n calibration of three execution paths | `kit/s1_selection/` | `data/raw/s1_detector_calibration` | Supplementary Table S9 |
| T2 | YOLO11n layer, synthetic model call and task in the same blocks | `kit/t2_detector/` | `data/raw/t2_detector_transfer` | Section 5.2, Fig. 6a |
| T3 | YOLO11n forecast frozen from an earlier boot, three sessions after restarts | `kit/t3_detector/` | `data/raw/t3_detector_restarts` | Table 6, Fig. 6a |
| T4 | YOLO11n on TensorRT at FP16 against FP32 in the same blocks | `kit/t4_fp16/` | `data/raw/t4_fp16_detector` | Table 7 |

T1 on the Pi merges two archives: blocks 1 to 6 come from `MLB_T1_pi_results` and blocks 7 and 8 from
`MLB_T1_pi_a2_results`, as `kit/t1_complete_task/merge_t1.py` and amendment 2 describe. The Jetson blocks
all come from `MLB_T1_jetson_a4_results` (amendments 3 and 4).

```bash
bash run_from_mac.sh pi t1 campaign
bash run_from_mac.sh pi l1 smoke                 # then: campaign, profile; the same for jetson
bash run_from_mac.sh pi d1 smoke                 # then: campaign; the same for jetson
bash run_from_mac.sh jetson t3 session 1         # sessions 1 to 3, after: bash run_from_mac.sh jetson t3 reboot
bash run_from_mac.sh jetson t4 build             # then: smoke, reboot, session
```

## Processor selection (Section 5.3)

| ID | Experiment | Protocol and runner | Raw archive | Paper |
|---|---|---|---|---|
| X1 | CPU against GPU for a layer of width 192 at seven request sizes, 24 blocks over four restarts at 15 W | `kit/x1_crossover/` | `data/raw/x1_processor_selection` | Table 8, Fig. 7, Supplementary Section S7 |

```bash
bash run_from_mac.sh jetson x1 mode15
bash run_from_mac.sh jetson x1 session 1         # sessions 1 to 4, the launcher reboots between them
bash run_from_mac.sh jetson x1 restore
```

## Archive contents

An archive unpacks to the experiment's output folder. It contains:

- `inputs.json`: the frozen inputs, hashes of every protocol and script, software versions and limits;
- one folder per block, with each attempt that ran and `complete.json` naming the accepted one;
- `telemetry.csv`: power and state samples on the same monotonic clock as the run markers;
- `trials.csv`: one row per run or process, with gross and net energy and every quality result;
- a copy of the source that ran, under `source/`.

On the Jetson, `telemetry.csv` stores raw `tegrastats` lines. In the X1 session 1 files that field contains
unquoted commas, so readers should split each line on its first two commas, as
`analysis/x1_timing_shift_check.py` does.
