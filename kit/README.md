# MLB Linpack experiment kit

Start with the N1 training pilot on each board. It exercises the original
Jetson training reference, the new fixed count Pi runner and the framework
rows before committing to an overnight run. Jetson inference starts with the
broken ONNX Runtime wheel disabled.

## 1. Deploy from your Mac

Unzip into Downloads, then open Terminal.

```bash
cd ~/Downloads/MLB_Linpack_Experiments
bash run_from_mac.sh jetson deploy
bash run_from_mac.sh pi deploy
```

Set `JETSON_HOST` and `PI_HOST` to the SSH targets of the two boards (for example
`export JETSON_HOST=user@jetson.local`). `MLB_SSH_KEY` selects the SSH key.
The launcher starts jobs in the terminal and retrieves an archive on exit.
Keep that terminal open. A second terminal can run a separate board.
The Pi prompts for sudo to set its CPU policy and restores the policy when
the clock helper exits.

If the Pi already completed the N1 training pilot using the first release
of the kit, keep that version deployed on the Pi through the training
campaign. The saved pilot checks source hashes. Use this Mac launcher to
collect the existing archive and start the Pi campaign. Deploy the updated
kit to the Jetson before retrying its pilot.

## 2. Check the boards

Use the archived projects already on the devices.

| Board | Expected location and state |
|---|---|
| Jetson | `~/MLB/task13_jetson_v1_final`, with its frozen E3 GPU binary, E4 source, telemetry logger and canonical files. Expect `NV Power Mode: 10W` and mode index `1` from `nvpmodel -q`. If it is at 15 W, run `sudo nvpmodel -m 1` on the Jetson and follow any reboot prompt. |
| Pi | `~/MLB_EXP006_CPU`, with `operands/canonical`. N5 also uses the original `src` folder. The archived AArch64 Pi executable is already in `pi/e4_cpu_bench_pi5` inside this kit and its SHA256 is checked. |

The device commands are intentionally read-only apart from result files and
the Pi clock helper. If you used other directory names, locate the project
with `find "$HOME" -type f -name 'X.f32le.bin'` and use the direct commands
with `--project /absolute/project/path`. Use `--operands /absolute/canonical/path`
on Pi if the canonical folder is elsewhere. The kit carries the historical
hashes. Keep the original canonical operands on each board.

The device runners require Python 3.10 or newer. N1 needs working NumPy,
PyTorch and OpenBLAS development files on Pi.
Jetson N1 and E5 need the existing Jetson build of PyTorch with CUDA enabled.
N3 needs the GNU compiler and binutils, and Jetson N3 also needs `nvcc` for
SM 8.7. N5 on Pi and the N5 analysis need SciPy. These quick checks can run
inside the same Python environment you will use for the job.

```bash
python3 -c 'import numpy; print(numpy.__version__)'
python3 -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
pkg-config --modversion openblas
```

On Pi, if the archived executable or fixed count build reports missing
OpenBLAS libraries or headers, the required system packages are available
with `sudo apt install g++ pkg-config libopenblas-dev` on Raspberry Pi OS.
For N5 analysis you can use the build of SciPy already on Pi, or use
`sudo apt install python3-scipy`. Keep the original benchmark environment
for the N5 sessions. If your working PyTorch is in a virtual environment,
use the direct device commands after activating it. The Mac helper invokes
the board's default `python3`.

## 3. Run N1

From the Mac kit directory, start the pilots. A pilot runs the smoke checks
first, validates a measured run per condition and freezes the four counts.
You can start either board in a separate Mac Terminal window.

```bash
bash run_from_mac.sh pi pilot n1 train
bash run_from_mac.sh jetson pilot n1 train
```

Once each pilot reports completion, run that campaign.

```bash
bash run_from_mac.sh pi campaign n1 train
bash run_from_mac.sh jetson campaign n1 train
```

Then run inference. Each campaign completes smoke and pilot first if needed.

```bash
bash run_from_mac.sh pi campaign n1 infer
MLB_ONNX=off bash run_from_mac.sh jetson campaign n1 infer
```

Pi probes optional ONNX Runtime in a separate process before freezing the
condition list. The report logs exactly why it was included or skipped.
If you want to inspect any phase separately, use `smoke` or `pilot` in
place of `campaign` and keep the same ONNX setting on subsequent commands.
The shortest nominal marked loops are 12 s on Jetson and 6 s on Pi.
Allow about two hours per Jetson N1 operation and 30–50 minutes per Pi
operation, with additional time for retries. These are schedule estimates.

The training CPU and GPU references on Jetson use the archived binaries and
known hashes. The Pi N1 runs and Jetson N1 inference use the fixed count
OpenBLAS build in `common/layer.cpp`. The historic Pi executable targets
duration. N5 uses that exact executable. Full model rows replay a synthetic
18→32→3 classifier with SGD and cross entropy. The script derives and freezes
its labels and initial weights from the canonical arrays, checks the first
step against an FP64 gradient and checks that the final FP64 loss decreases.
The classifier and the layer compute different operations. The classifier
rows are excluded from the layer reference search. Inference runs one item
at a time through the canonical 16 input bank.

The primary N1 comparison is paired PyTorch eager CUDA on Jetson and
PyTorch eager CPU on Pi. For Jetson training the declared CPU row supplies the
reference for energy above idle and the frozen GPU row supplies the gross
reference. Pi N1 budgets apply within the fixed 1.5 GHz state. The summary
contains signed differences, paired geometric ratios where both slopes are
positive, and intervals for the three budget targets. A same-layer framework
row with a negative paired interval is flagged as a search gap. A new search
and an independent confirmation would be required before changing the
paper's reference.

## 4. Run N3, E2, and E5

These use the same checkpointed smoke, pilot and campaign phases.

```bash
bash run_from_mac.sh pi campaign n3
bash run_from_mac.sh jetson campaign n3
bash run_from_mac.sh jetson campaign e2
bash run_from_mac.sh jetson campaign e5
```

- **N3** runs four blocks on each board. CPU rows cover varying and fixed
  multiplicand FMA, spin, and L1, L2 and DRAM size copies. Jetson adds the
  GPU arithmetic, empty kernel and copy conditions. The runner records the
  CPU disassembly and requires vector FMLA before acquisition. Copy slopes
  use bytes read plus bytes written. L1/L2/DRAM describe working set targets.
  The GPU composite uses the stipulated four graph node proxy. A positive
  interval for A supports a resolved increment above active spin. Report B
  as the arithmetic proxy when A spans zero. The terms are empirical energy
  proxies measured in separate kernels. Overlap, different power states and
  recurring overhead make their sum unsuitable as a mathematical lower bound
  or a causal attribution.
- **E2** runs eight fresh blocks with four thread OpenBLAS inference on
  Jetson. The output includes the 0.155 W step, its ratio to the observed
  net signal and the nominal interval. Onboard results can characterize
  repeatability and show whether the signal exceeds zero under this estimator.
  A calibrated input comparison requires an external instrument.
- **E5** screens square widths 32, 64, 96, 128 and 192 with batch size 256,
  strict FP32 sequential SGD and five paired blocks. It compares PyTorch
  eager CPU at one thread with PyTorch CUDA Graph at q=8. A resolved crossover
  bracket requires opposite resolved signs at adjacent tested widths.
  For a follow-up on fresh blocks, use the direct command with
  `--widths 48 56 64 --output "$HOME/MLB_E5_refinement"`, replacing the example
  widths with the predeclared grid inside the observed bracket. This is a
  layer-width comparison at 10 W. The manuscript's 15 W SQ192 short-process
  crossover varies invocation count and has its own experiment.

E1 requires a meter, its calibrated readout and aligned onboard timestamps.
Wall input includes the supply. Use matching DC input boundaries to compare
board energy directly. No external meter is needed for the commands above.

## 5. Run N5 on the devices

Use the same Unix login for both operators so the per-device results are
gathered in one place. Give operator B only these instructions and the kit.
Keep the boards and software fixed. Complete A1, B2, A3, B4 on Jetson and
A1, B2, …, A11, B12 on Pi. Reboot each board between every session and finish
each board's sequence within seven calendar days. The runner rejects reuse
of a boot, a changed software fingerprint or skipped session.

On Jetson, after each fresh boot:

```bash
cd ~/MLB_Linpack_Experiments
printf '%s\n' 'No questions or deviations so far.' > ~/n5-jetson-session-01.txt
python3 -u run.py n5 jetson --operator A --session 1 \
  --operator-log ~/n5-jetson-session-01.txt
```

On Pi, after each fresh boot:

```bash
cd ~/MLB_Linpack_Experiments
printf '%s\n' 'No questions or deviations so far.' > ~/n5-pi-session-01.txt
sudo -v
python3 -u run.py n5 pi --operator A --session 1 \
  --operator-log ~/n5-pi-session-01.txt
```

Each new session uses its own log file. Record any questions and departures
from the written procedure in that file. Change the number and operator
on both the log and the command each session. If you add a note after a
successful session, rerun the exact session command from the same boot
to refresh its archive from the saved slopes.

N5 replays the original Jetson paired schedule for eight blocks per boot and
the original Pi matched frequency acquisition for three blocks per boot.
It uses the original acceptance and measurement protocols, including the
duration targets on Pi. Each session archives separately. After the final
session on each board, use a Python environment with SciPy to analyze the
session means.

```bash
python3 ~/MLB_Linpack_Experiments/reproduction.py "$HOME/MLB_N5_jetson_train" jetson
python3 ~/MLB_Linpack_Experiments/reproduction.py "$HOME/MLB_N5_pi_both" pi
```

Run each line on its respective board. The 90% Welch equivalence interval
uses independent boot means, with two boots per Jetson operator and six per
Pi operator. Many repeated blocks from one boot do not create new boots.
The summary includes reversal intervals by operator, within and between
boot variance, and shifts relative to the archived confirmation. It applies
to the two available boards.

## Return results and diagnose failures

The Mac launcher saves a `MLB_<EXPERIMENT>_<board>_<operation>_results.tar.gz`
in Downloads. Upload the archive after a finished campaign. If SSH
disconnects, reattach to the device and rerun the phase from the same boot.
Completed checkpoints are reused. The device permits one replacement attempt
per failed block. A changed run plan or a new boot for N1/N3/E2/E5 uses a
new directory via `--output`; keep the prior archive with the failure record.
To fetch an existing archive, for example:

```bash
bash run_from_mac.sh jetson collect n1 train
```

For an earlier Jetson pilot failure, run this on the Jetson to print the
available failure logs. New runs write equivalent files below their own output
directory. Upload the partial archive when a gate fails twice.

```bash
find ~/MLB_N1_jetson/pilot -name error.txt -print -exec tail -n 20 {} \;
```

N5 writes `~/MLB_N5_<board>_<operation>_session_*_results.tar.gz`.
From a Mac, retrieve the per-session archives or transfer the complete
N5 directory after analysis. For example, after Jetson N5:

```bash
ssh -i ~/.ssh/id_ed25519 <user>@<jetson-host> \
  'tar -czf - -C "$HOME" MLB_N5_jetson_train' \
  > ~/Downloads/MLB_N5_jetson_all.tar.gz
```

For Pi, use `<user>@<pi-host>` and `MLB_N5_pi_both`. If you are on a
device directly, use the same script via
`cd ~/MLB_Linpack_Experiments && python3 -u run.py n1 jetson train --phase pilot`
with the matching device, operation and phase.

The archives retain the phase plan, raw traces, monotonic markers, FP64
checks, state, locally built binaries and binary hashes. The new Pi campaigns also keep the
raw `vcgencmd pmic_read_adc` text. With Matplotlib, run
`python3 render.py /path/to/summary.json` on the extracted N1 or N3 run to
produce the figure and, for N1, the comparison table. Keep the net table
entries where a logarithmic axis cannot display the estimates or intervals.

## Manuscript

`paper/MLB_Linpack_Experiments_Planned.tex` is the attached manuscript with a
short planned evaluation paragraph added to the discussion. It uses the
figures and bibliography from your existing LaTeX project. Its reported
results are from the existing audited campaigns. Replace the planned text
with the measured gaps, proxy estimates, and independent boot results once
the corresponding campaigns are complete.

## Protocol amendment: CPU clock rule (declared before any Jetson campaign block)

The first Jetson N1 pilots rejected only the PyTorch CUDA Graph row: CPU0 load was 8% during graph
replay, and the default governor lowered the idle launching core from 1190 to 729.6 MHz for about 40%
of samples. Every CPU row held 1190 MHz in every sample. The CPU0 clock rule (within 2% of nominal for
at least 95% of active samples) now applies to rows whose work runs on the CPU. GPU rows (`ref_gpu`,
`torch_cuda`, `torch_graph`, `full_torch_cuda`, `gpu_*`, `e5_graph_*`) record the fraction in
`cpu0_in_tolerance` and report it. Temperature, drift, gap and numerical checks are unchanged for every
row. Each trial records `cpu0_clock_rule_applied`, and `inputs.json` records the rule.

## C1: Jetson processor confirmation with the full GPU search

Protocol, endpoints and decision rules: `PROTOCOL_C1.md` (declared before acquisition). Three rows
(`ref_cpu`, `ref_gpu`, `torch_graph`), 16 blocks, Jetson training. From the Mac:

```
bash run_from_mac.sh jetson deploy
caffeinate -i bash run_from_mac.sh jetson campaign c1
```

The archive is `MLB_C1_jetson_train_results.tar.gz`. The summary holds the three paired contrasts.
`common/campaign_io.py` now carries t quantiles up to 32 blocks (the table stopped at 8, so any
summary of more than 8 blocks failed).

## B1: Pi build comparison

Protocol, endpoint, fixed tolerances and decision rules: `PROTOCOL_B1.md` (declared before
acquisition). Two rows (`ref_cpu`, the fixed count build, and `ref_archived`, the archived
executable run exactly as in the 1.5 GHz confirmation), 8 blocks each for training and inference. From
the Mac:

```
bash run_from_mac.sh pi deploy
caffeinate -i bash run_from_mac.sh pi campaign b1 train
caffeinate -i bash run_from_mac.sh pi campaign b1 infer
```

The archives are `MLB_B1_pi_train_results.tar.gz` and `MLB_B1_pi_infer_results.tar.gz`.

## X1: SQ192 crossover counts

Protocol: `x1_crossover/PROTOCOL_X1.md`. Frozen predictions: `x1_crossover/x1_frozen_predictions.json`.
Four sessions on the Jetson at 15 W, one per boot, six blocks per session, about 15 minutes per
session. It uses the archived SQ192 binaries (`~/MLB/MLB_Edge_Experiment_Suite_v1_2/bin`) and the
archived telemetry logger, checked by hash. From the Mac:

```
bash run_from_mac.sh jetson deploy
bash run_from_mac.sh jetson x1 mode15
caffeinate -i bash run_from_mac.sh jetson x1 session 1
caffeinate -i bash run_from_mac.sh jetson x1 session 2
caffeinate -i bash run_from_mac.sh jetson x1 session 3
caffeinate -i bash run_from_mac.sh jetson x1 session 4
bash run_from_mac.sh jetson x1 restore
```

Each session command waits for the Jetson to come back, runs, downloads
`MLB_X1_SQ192_Crossover_session_N.tar.gz` to `~/Downloads`, then reboots the Jetson. A failed session
resumes at its first incomplete block when the same command is rerun. Analysis on the Mac:

```
python3 x1_crossover/analyze_x1.py ~/Downloads/MLB_X1_SQ192_Crossover_session_1.tar.gz ~/Downloads/MLB_X1_SQ192_Crossover_session_2.tar.gz ~/Downloads/MLB_X1_SQ192_Crossover_session_3.tar.gz ~/Downloads/MLB_X1_SQ192_Crossover_session_4.tar.gz
```

## T1: complete classifier task (PROTOCOL_T1.md)

Trains and runs the real 18-32-3 telemetry classifier on its stored features, with its held-out
accuracy (0.9113) checked in every process. Run the smoke block first, then the campaign. The Pi asks
for sudo once per command for its clock helper.

```bash
cd ~/Downloads/MLB_Linpack_Experiments
bash run_from_mac.sh jetson deploy
bash run_from_mac.sh jetson t1 smoke
bash run_from_mac.sh jetson t1 campaign
bash run_from_mac.sh pi deploy
bash run_from_mac.sh pi t1 smoke
bash run_from_mac.sh pi t1 campaign
```

Since amendment 2 (`t1_complete_task/AMENDMENT_T1_2.md`) the runner writes to `~/MLB_T1_<board>_a2` and reruns only the
missing blocks (Pi 7 and 8, Jetson 5 to 8). Results arrive as `~/Downloads/MLB_T1_jetson_a2_results.tar.gz` and
`~/Downloads/MLB_T1_pi_a2_results.tar.gz`.
A failed command can be rerun as is: completed blocks are kept. `bash run_from_mac.sh {jetson|pi} t1 collect`
fetches the archive again.

## S1 calibration: does an energy forecast choose differently? (s1_selection/PROTOCOL_S1_CALIBRATION.md)

YOLO11n on COCO val images from the lab bench (`~/bench`), three candidates on the Jetson: ONNX Runtime CPU on
1 and on 4 threads, and the TensorRT FP32 engine. Four calibration blocks, then the frozen design check prints
which candidate each rule picks at each queue size and a verdict (validate, timing_only or fixed_only).
No other session may use the board while it runs (about 35 minutes in total).

```bash
cd ~/Downloads/MLB_Linpack_Experiments
bash run_from_mac.sh jetson deploy
caffeinate -i bash run_from_mac.sh jetson s1 smoke
caffeinate -i bash run_from_mac.sh jetson s1 calibrate
```

Results arrive as `~/Downloads/MLB_S1_jetson_calibration_results.tar.gz`, with `design_check.json` inside.

## New experiments, November 2026 (G2, T2, P1)

Frozen protocols: `g2_grouping/PROTOCOL_G2.md`, `t2_detector/PROTOCOL_T2.md`, `p1_pipeline/PROTOCOL_P1.md`.
Deploy once to both boards first (`bash run_from_mac.sh jetson deploy` and `bash run_from_mac.sh pi deploy`).
The Jetson runs T2 and then G2, one at a time. The Pi runs P1 at the same time in a second terminal.

| Experiment | Board | Question | Bench time |
|---|---|---|---|
| T2 | Jetson 10 W | Do the largest layer and the model call alone predict the YOLO11n task per image? | about 1.5 h |
| G2 | Jetson 10 W | Does the q=2 against q=64 gross saving hold across four fresh boots? | about 3 h with reboots |
| P1 | Pi 5 | Energy of the classifier from raw logs to predictions, and the error of a model boundary forecast | about 1 h |

T2 needs the S1 assets and `~/MLB_S1_jetson_calibration/reference_detections.json` from the S1 run.
P1 needs pandas on the Pi. The runner stops with the install command if it is missing.
G2 refuses a session in a boot that already ran a G2 attempt, and waits until uptime reaches 300 s.
Analyze G2 on the Mac with `python3 g2_grouping/analyze_g2.py OUTDIR ARCHIVES...` (standard library only).

## T3 (November 2026): YOLO11n with a forecast from an earlier boot

Protocol `t3_detector/PROTOCOL_T3.md`, frozen forecasts `t3_detector/FORECAST_T3.json` (the T2 synthetic means).
Needs the S1 assets and `~/MLB_T2_detector/setup` from the T2 run. One smoke, then three sessions in fresh boots:
`bash run_from_mac.sh jetson t3 smoke`, `bash run_from_mac.sh jetson t3 reboot`, then
`bash run_from_mac.sh jetson t3 session 1` (2, 3). Each session reboots the Jetson when it finishes.
Analyze with `python3 t3_detector/analyze_t3.py OUTDIR ARCHIVES...` (standard library only).

## L1 loop ladder and T4 FP16 detector (2026-11-30)

Protocols: `l1_loop_ladder/PROTOCOL_L1.md` and `t4_fp16/PROTOCOL_T4.md`. Deploy the kit to both boards
first. L1 runs on each board independently, one operator per board. T4 runs on the Jetson after Jetson L1.

```bash
bash run_from_mac.sh jetson deploy
bash run_from_mac.sh pi deploy
bash run_from_mac.sh pi l1 smoke
bash run_from_mac.sh pi l1 campaign
bash run_from_mac.sh pi l1 profile
bash run_from_mac.sh jetson l1 smoke
bash run_from_mac.sh jetson l1 campaign
bash run_from_mac.sh jetson l1 profile
bash run_from_mac.sh jetson t4 build
bash run_from_mac.sh jetson t4 smoke
bash run_from_mac.sh jetson t4 reboot
bash run_from_mac.sh jetson t4 session
```

Every command retrieves its archive into `~/Downloads`. A command that stops can be rerun: completed
blocks are kept, and a block that fails a check is repeated once. Analysis, on the Mac after extracting the
archives: `python3 l1_loop_ladder/analyze_l1.py MLB_L1_pi MLB_L1_jetson --out l1_results` and
`python3 t4_fp16/analyze_t4.py MLB_T4_fp16/trials.csv t4_result.json`.

## D1 DataLoader replacement (2026-12-09)

Protocol: `d1_dataloader/PROTOCOL_D1.md`. D1 replaces the DataLoader in the T1 training loop with slices of a
resident, shuffled index tensor that yields the same batches, and measures the saving at identical weights. It
runs on each board independently, one operator per board. Redeploy first, so the boards have the D1 folder.

```bash
bash run_from_mac.sh pi deploy
bash run_from_mac.sh jetson deploy
bash run_from_mac.sh pi d1 smoke
bash run_from_mac.sh pi d1 campaign
bash run_from_mac.sh jetson d1 smoke
bash run_from_mac.sh jetson d1 campaign
```

Every command retrieves its archive into `~/Downloads`. A command that stops can be rerun: completed blocks are
kept, and a block that fails a check is repeated once. Analysis, on the Mac after extracting the archives:
`python3 d1_dataloader/analyze_d1.py MLB_D1_pi MLB_D1_jetson --out d1_results`.
