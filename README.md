# Measuring and Predicting Energy Consumption in Edge AI Systems

How much energy does a software change save when the device waits between requests?
On the Orin NX, half precision saved 4.49% at four frames per second and 5.44% at five.
Both estimates count the full frame period. The [results](analysis/edge_ai_v16/RESULTS.md)
give the intervals, forecast errors and limits of this comparison.

## Reproduce the new measurements

The [v16 analysis](analysis/edge_ai_v16/) adds the Orin NX periodic detector studies
and all 21 completed Orin Nano studies. It also checks the paired batch construction
and processor selection results. See the [experiment index](analysis/edge_ai_v16/EXPERIMENTS.md)
for the inputs, experimental units and pending work.

Run these commands from the repository root with Python 3.12 on macOS or Linux.

```bash
python3.12 -m venv .venv-v16
source .venv-v16/bin/activate
python3 -m pip install -r analysis/edge_ai_v16/requirements.txt
bash analysis/edge_ai_v16/reproduce.sh
```

After installation the replay runs offline on a CPU. It verifies input checksums,
integrates the recorded power samples and checks regenerated results against
the [reference tables](analysis/edge_ai_v16/expected/). Generated files stay in
`analysis/edge_ai_v16/output/`. No hardware or model download is required.

## Earlier study

The remainder of this README describes the [original three device version](https://github.com/flavjoxhelollari/mlb-linpack/tree/54e716f2a10019e8fba531c3082d2f8f0e65f39b).
Its paper, figure numbers, citation and root `bash reproduce.sh` command apply to that version.
The original scripts and records are unchanged.

**Testing energy forecasts for edge AI workloads on a Jetson Orin NX, a Raspberry Pi 5 and a Kria KV260.**

This repository holds the code, frozen protocols, raw measurements and paper source for
*MLB Linpack: Testing Energy Forecasts for Edge AI Workloads* (F. Xhelollari and J. Chen, Fordham University).

## The problem

A developer deploying machine learning on a battery powered or thermally limited device makes many choices
that change energy without changing predictions: the framework, the number of threads, how work is submitted
to an accelerator, the clock frequency and which processor serves a request. Each choice needs an energy
estimate before deployment, and that estimate usually comes from a measurement at a different scale than the
decision: one layer instead of the whole task, a running loop instead of a fresh process, prepared tensors
instead of raw input. How far such a measurement can be trusted, and how a forecast should be judged when it
is used to make a choice, are open questions.

This study tests energy forecasts prospectively. MLB Linpack, named after the LINPACK benchmark, derives a
reference operation from the model architecture and estimates its marginal energy as the slope of measured
energy against repetition count, so that costs paid once per run fall into the intercept. Each forecast rule
was fixed before its test data existed. Forecasts that choose among alternatives are scored by the measured
energy of their choices, not only by their prediction error. Every comparison names its energy convention,
total energy or energy above idle, because the two can rank the same options differently.

<p align="center">
  <img src="docs/figures/method_overview.png" alt="Method overview: operation definition, energy measurement, energy prediction and validation" width="100%">
</p>
<p align="center"><sub><b>Figure 1.</b> (a) A reference operation is derived from the model architecture.
(b) Marginal energy is the slope of energy against operation count. (c) Each forecast has its own calibration
and is fixed before its test. (d) Forecasts are tested on held out runs, and a rule that selects among
alternatives is scored by the energy of its choices.</sub></p>

## Findings

The results follow the three uses of a forecast studied in the paper.

**Energy saved at fixed work (Section 5.1)**
- Grouping dependent training updates into fewer CUDA Graph submissions cut total Jetson module energy by
  **4.9%** at identical weights, across four replication sessions. A forecast of the cost per submission,
  fitted on the running loop, predicted the time saved within 1%.
- On the Jetson and the Pi, the preferred implementation or clock reversed between total energy and energy
  above idle.
- On the Kria, doubling the CPU clock cut energy during execution by **48%**. With one request every 10 s and
  the board powered between requests, the saving disappeared: energy per period agreed within the
  prespecified 2% (0.41% higher at the higher clock), set almost entirely by a 19 mW difference in idle power.

**Energy a forecast omits (Section 5.2)**
- For the YOLO11n detector at FP32, a model call on synthetic input predicted task energy above idle within
  **9%** on three execution paths, also when calibrated before a system restart. At FP16 the work outside the
  model call grew from 7% to 19% of task energy above idle.
- For a small telemetry classifier, a synthetic implementation underestimated the real loops by factors of
  2 to 14. A loop ladder attributed **69 to 76%** of the training gap to the PyTorch DataLoader.
- Replacing the DataLoader with indexed slices that yield the same batches cut training loop energy above idle
  by **46 to 56%** at identical weights, as the ladder forecast (measured over forecast 0.90 to 1.02).

**Energy cost of acting on a forecast (Section 5.3)**
- Two processor rules with nearly equal prediction error (11.07% and 11.46%) chose processors whose energy
  differed by **1.73 J** per seven requests: 35.41 J for the primary rule, 37.14 J for the loop intercept rule
  and 35.12 J for always using the GPU. The difference keeps its
  sign when every process window is shifted by ±100 ms.

## Reproduce the headline results

No hardware is needed. With Python 3.10 or newer (numpy for the Kria replay):

```bash
git clone https://github.com/flavjoxhelollari/mlb-linpack.git
cd mlb-linpack
bash reproduce.sh
```

The script extracts the archived raw measurements under `build/reproduce`, recomputes each result below and
ends with `headlines.txt`, which prints the four headline results and checks each against the paper: the 4.9%
grouping saving, the 0.200 J Kria period difference, the detector forecast ratios, and the energy of the
processor rules with their 1.731 J difference. It exits with a nonzero status if any value differs. It takes
under a minute.

| Output | Paper | Script |
|---|---|---|
| `grouping.txt`, `g2/` | Table 4: CUDA Graph grouping over four sessions, saving in time, total energy and energy above idle | `kit/g2_grouping/analyze_g2.py` |
| `kria_clock.txt` | Supplementary Table S2: Kria clock pair K1, total and above idle, rerun with the archived runner and checked against the board's own summary | `kit/kria/replay_k1.py` |
| `kria_clock_k2.txt` | Supplementary Table S2: Kria K2, the seven block differences and their intervals on six degrees of freedom, checked against the board's block slopes | `kit/kria/replay_k2.py` |
| `kria_periodic.txt` | Fig. 3 and Supplementary Section S4: Kria K5, energy per 10 s period, during the request and above idle | `analysis/kria_k5_summary.py` |
| `loop_ladder.txt` | Fig. 5 and Supplementary Table S3: increment and share of each step in the classifier loop ladder | `kit/l1_loop_ladder/analyze_l1.py` |
| `dataloader.txt` | Supplementary Table S4: saving from replacing the DataLoader, measured over forecast | `kit/d1_dataloader/analyze_d1.py` |
| `detector.txt`, `t2/` | Section 5.2: YOLO11n at FP32 on three execution paths, task over synthetic forecast and over the scaled largest convolution | `kit/t2_detector/analyze_t2.py` |
| `detector_restarts.txt` | Table 6: the same forecasts frozen and tested after three restarts | `kit/t3_detector/analyze_t3.py` |
| `fp16.txt` | Table 7: YOLO11n at FP32 and FP16, forecast ratios and the share outside the model call | `kit/t4_fp16/analyze_t4.py` |
| `processor_table.txt` | Table 8: crossover, correct choices, prediction error, decision cost and energy of each rule | `analysis/reproduce_processor_table.py` |
| `timing_shift.txt` | Supplementary Section S7: both decision costs with all 336 process windows shifted by ±100 ms | `analysis/x1_timing_shift_check.py` |
| `headlines.txt` | The four headline results, each checked against the paper | `analysis/headlines.py` |

Every value printed matches the paper. The processor table and the timing check integrate energy again from
the raw `VDD_IN` power traces, and at the recorded timestamps they reproduce every archived process energy to
within 4e-15 J.

## Experiments

Each experiment has a short name, a frozen protocol, a runner in `kit/`, a final raw archive in `data/raw/`
and a place in the paper. [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) gives the full index with commands.

| Theme | Experiments |
|---|---|
| Software changes at fixed work (Section 5.1) | C1 graph comparison, G2 grouping replication, K1 to K5 on the Kria, N1 framework comparison, N3 arithmetic probe, E2 inference repeatability, B1 agreement between builds |
| Transfer to complete tasks (Section 5.2) | T1 classifier task, P1 pipeline from raw logs, L1 loop ladder, D1 DataLoader replacement, S1 detector calibration, T2 to T4 detector transfer, restarts and FP16 |
| Processor selection (Section 5.3) | X1 CPU against GPU at seven request sizes |

## Measurement design

| | Jetson Orin NX | Raspberry Pi 5 | Kria KV260 |
|---|---|---|---|
| Operating state | 10 W mode (15 W for processor selection) | CPU fixed at 1.5 or 2.4 GHz | CPU fixed at 0.67 or 1.33 GHz |
| Electrical boundary | Module input rail `VDD_IN`, onboard monitor | Sum of the 12 PMIC rails | 5 V rail, INA260 monitor |
| Sampling | 10 Hz (100 ms), steps of 0.155 W | 10 Hz (100 ms) per rail | Polled every 5 ms, steps of 10 mW |
| Idle reference | 90 s windows with a 60 s tail before and after each block | 60 s windows with a 45 s tail | Idle windows before and after each block |

Every experiment ran in randomized blocks with idle windows before and after, and with fixed limits on idle
drift (0.10 W), telemetry gaps, temperature, CPU clock and load from outside the test. A block that failed a
check was repeated once. Every protocol was written and hashed before its data, and the runners refuse to
continue if a frozen file changes. Rules added after data had been inspected are listed with their
sensitivity analyses in the protocols and in Supplementary Table S8.

## Running the experiments on hardware

The kit drives the boards over SSH from a workstation. See [`kit/README.md`](kit/README.md) for board
preparation, [`kit/kria/README.md`](kit/kria/README.md) for the Kria and
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the command of each experiment. In short:

```bash
cd kit
export JETSON_HOST=user@jetson-host PI_HOST=user@pi-host
bash run_from_mac.sh jetson deploy
bash run_from_mac.sh pi deploy
bash run_from_mac.sh pi d1 smoke       # then: bash run_from_mac.sh pi d1 campaign
```

`MLB_SSH_KEY` selects the SSH key and `MLB_RETURN_DIR` the folder that receives the archives (default
`~/Downloads`). Requirements on the boards: Python 3.10 or newer, PyTorch (with CUDA on the Jetson), NumPy and
OpenBLAS. The detector experiments also need TensorRT 10 on the Jetson and the YOLO11n ONNX model with the
COCO val2017 images used by the S1 calibration. The Pi runs `vcgencmd pmic_read_adc` for its power telemetry.
Run one experiment per board at a time. The runners take a device lock to enforce this.

## Reference table

[`registry/`](registry/README.md) holds a versioned table of the measured energy of the reference operations
on the Jetson and the Pi: one update, one inference and their sum, above idle and in total, at each board's
onboard monitor. Every value is regenerated from the archives by `python3 -I registry/build_registry.py`, and
`python3 -I registry/validity/residual_check.py` checks all 292 stored outputs behind it against FP64. The
table records attainable costs of specific implementations, with their convention and boundary.

## Building the paper

```bash
cd paper
bash build_submission.sh
```

This compiles `main.tex` once, so that every cross reference resolves, and splits the result into
`submission_main.pdf` (the paper through its references) and `submission_supplement.pdf`. The figure scripts
in `paper/scripts` read `paper/data` and write `paper/figures`. The loop ladder values in
`make_convention_ladder.py` are the output of `reproduce.sh`.

## Repository layout

```
.
├── README.md
├── reproduce.sh              recompute the headline results from data/raw
├── analysis/                 standalone scripts for the Kria periodic result, the processor table and the timing check
├── kit/                      experiment kit that ran on the boards (runners, workers, frozen protocols)
├── data/raw/                 final raw archive of every experiment, one folder per experiment
├── paper/                    LaTeX source, bibliography, figures and the scripts that draw them
├── registry/                 versioned reference table of the operation energies, with validity checks
└── docs/                     method figure and the experiment index
```

## Frozen files

The protocols, runners and workers under `kit/` are kept byte for byte as they were when their SHA256 values
were recorded in each experiment's `inputs.json` and freeze file, so the repository can be checked against
the archives. A few of these files keep internal names and paths from the lab setup in which the
measurements were taken. Renaming them would break the recorded hashes. Each archive also carries a copy of
the source that produced it, under `source/`.

## What this release does not include

- The archived confirmation runs behind the upper rows of Table 3 and the initial grouping experiment. The
  paper reports their values, and the kit contains the archived executables and hashes used to verify them.
- Model weights and images for the detector experiments, which come from YOLO11n and COCO val2017.
- Retried and interrupted runs, except where the paper reports them (the Kria K2 and K4 archives). Each
  folder in `data/raw` holds the final archive of its experiment, and every repeated block is recorded inside
  that archive.
- An external power meter. All energies are read by each board's own monitor, at the boundary named above.

## Citation

```bibtex
@misc{xhelollari2026mlblinpack,
  author = {Flavjo Xhelollari and Juntao Chen},
  title  = {{MLB Linpack}: Testing Energy Forecasts for Edge {AI} Workloads},
  year   = {2026},
  note   = {Manuscript and reproducibility package, https://github.com/flavjoxhelollari/mlb-linpack}
}
```

## License

No license has been chosen yet. Until one is added, all rights are reserved by the authors.
