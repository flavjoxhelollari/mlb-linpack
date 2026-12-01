# MLB Linpack

**Testing energy forecasts for edge AI workloads on a Jetson Orin NX and a Raspberry Pi 5.**

This repository holds the code, frozen protocols, raw measurements and paper source for
*MLB Linpack: Testing Energy Forecasts for Edge AI Workloads* (F. Xhelollari and J. Chen, Fordham University).

Energy measurements of individual operations often guide software choices on edge devices. This work
tests prospectively how well such measurements predict energy savings, task energy and processor choice.
MLB Linpack estimates the energy of one additional operation from the slope of measured energy against
repetition count. Every forecast rule was fixed before its test data were collected, and processor rules
are scored by the measured energy of the choices they make.

<p align="center">
  <img src="docs/figures/method_overview.png" alt="Method overview: operation definition, energy measurement, energy prediction and validation" width="100%">
</p>
<p align="center"><sub><b>Figure 1.</b> (a) A reference operation is derived from the model architecture.
(b) Marginal energy is the slope of energy against operation count, measured with the onboard power monitor.
(c) Forecasts are frozen for three decisions. (d) They are validated on held out runs and scored by the
energy of their choices.</sub></p>

## Key results

| Question | Result | Paper |
|---|---|---|
| Does a loop forecast predict a software change at fixed work? | Grouping dependent updates into fewer CUDA Graph submissions cut total Jetson module energy by **4.9%** [3.3, 6.6] at identical output, across four replication sessions. | V-A, Table V |
| Does a synthetic model call predict a complete detector task? | For YOLO11n at FP32 the task used **1.00 to 1.09** times the synthetic forecast above idle on three execution paths, even with calibration from an earlier boot. | V-B, Table VII |
| What changes at reduced precision? | TensorRT FP16 cut task energy above idle by **55%** per image, while the share outside the model call grew from **7% to 19%**. | V-B, Table VIII |
| Why did the classifier forecast miss by 2.1 to 13.7 times? | Adding the task's software one component at a time, the PyTorch DataLoader accounts for **69 to 76%** of the training energy difference, and the module call for **93%** of the Pi inference difference. | V-B, Table IX |
| Does lower prediction error mean better processor choices? | Two rules with nearly equal error (11.07% and 11.46%) chose processors whose energy differed by **1.73 J** per seven requests, averaged over four sessions. The difference keeps its sign under a ±100 ms timing shift. | V-C, Table X |

## Reproduce the headline results

No hardware is needed. With Python 3.10 or newer:

```bash
git clone https://github.com/flavjoxhelollari/mlb-linpack.git
cd mlb-linpack
bash reproduce.sh
```

The script extracts the archived raw measurements under `build/reproduce` and recomputes:

| Output | Paper | Script |
|---|---|---|
| `processor_table.txt` | Table X: crossover, correct choices, prediction error and decision cost of each rule | `analysis/reproduce_processor_table.py` |
| `timing_shift.txt` | Supplement S5: both decision costs with all 336 process windows shifted by ±100 ms | `analysis/x1_timing_shift_check.py` |
| `loop_ladder.txt` | Table IX: energy increment and share of each step in the classifier loop ladder | `kit/l1_loop_ladder/analyze_l1.py` |
| `fp16.txt` | Table VIII: FP32 and FP16 costs, forecast ratios and the share outside the model call | `kit/t4_fp16/analyze_t4.py` |

Every value printed matches the paper. The processor table and the timing check re-integrate energy from
the raw `VDD_IN` power traces, and at the recorded timestamps they reproduce every archived process energy
to within 4e-15 J.

## Reference table

[`registry/`](registry/README.md) holds a versioned table of the measured energy of the reference
operations on both boards: one update, one inference and their sum, above idle and in total, at each
board's onboard monitor. Every value is regenerated from the archives by
`python3 -I registry/build_registry.py`, and `python3 -I registry/validity/residual_check.py` checks all
292 stored outputs behind it against FP64. The table records attainable costs of specific implementations.
Which entry becomes a program lower bound depends on decisions listed in the registry README.

## Repository layout

```
.
├── README.md
├── reproduce.sh              recompute the headline tables from data/raw
├── analysis/                 standalone scripts for the processor table and timing check
├── kit/                      experiment kit that ran on the boards (runners, workers, protocols)
├── data/raw/                 final raw archive of every experiment, one folder per experiment
├── paper/                    LaTeX source, bibliography, figures and the scripts that draw them
├── registry/                 versioned reference table of the operation energies, with validity checks
└── docs/                     method figure and the experiment index
```

[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) maps every experiment to its protocol, its runner in `kit/`,
its raw archive and the tables and figures it supports.

## Measurement design

| | Jetson Orin NX | Raspberry Pi 5 |
|---|---|---|
| Operating state | 10 W mode (15 W for processor selection) | CPU fixed at 1.5 or 2.4 GHz |
| Electrical boundary | Module input rail `VDD_IN`, onboard monitor | Sum of the 12 PMIC rails |
| Sampling | 10 Hz (100 ms), steps of 0.155 W | 10 Hz (100 ms) per rail |
| Idle reference | 90 s idle windows with a 60 s tail before and after each block | 60 s windows with a 45 s tail |

Each experiment ran in randomized blocks with idle windows before and after, and with fixed limits on
idle drift (0.10 W), telemetry gaps, junction temperature (60 °C), CPU clock and load from outside the
test. A block that failed a check was repeated once. Every protocol was written and hashed before its data,
and the runners refuse to continue if a frozen file changes. Rules added after data had been inspected are
listed with their sensitivity analyses in the protocols and in Supplementary Table S5.

## Running the experiments on hardware

The kit drives both boards over SSH from a workstation. See [`kit/README.md`](kit/README.md) for board
preparation and [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the command of each experiment. In short:

```bash
cd kit
export JETSON_HOST=user@jetson-host PI_HOST=user@pi-host
bash run_from_mac.sh jetson deploy
bash run_from_mac.sh pi deploy
bash run_from_mac.sh pi l1 smoke       # then: campaign, profile
```

Requirements on the boards: Python 3.10 or newer, PyTorch (with CUDA on the Jetson), NumPy and OpenBLAS.
The detector experiments also need TensorRT 10 on the Jetson and the YOLO11n ONNX model with the COCO
val2017 images used by the S1 calibration. The Pi runs `vcgencmd pmic_read_adc` for its power telemetry.
Run one experiment per board at a time. The runners take a device lock to enforce this.

## Building the paper

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The figure scripts in `paper/scripts` read `paper/data` and write `paper/figures`. The supplement is
appended to `main.tex` after the references.

## What this release does not include

- The archived confirmation runs behind the upper rows of Table III and the initial grouping experiment.
  The paper reports their values, and the kit contains the archived executables and hashes used to verify
  them.
- Model weights and images for the detector experiments, which come from YOLO11n and COCO val2017.
- Retried and interrupted runs. Each folder in `data/raw` holds the final archive of its experiment, and
  every repeated block is recorded inside that archive.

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
