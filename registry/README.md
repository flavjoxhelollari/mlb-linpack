# Internal-sensor reference table, version 1.0

**Status: registered, not accepted.** These are the measured energies of the reference operations on each
board, at each board's onboard power monitor. They are attainable costs of specific implementations. They
become a program lower bound only after the program has agreed on the workload, the energy convention, the
electrical boundary, the precision policy, the validity rule and the uncertainty convention (see
[Open decisions](#open-decisions)). Until then, use them with their convention and boundary stated.

Registered 2026-12-01. Regenerate from the repository root:

```bash
python3 -I registry/build_registry.py                 # reference_table_v1.0.csv, standard library only
python3 -I registry/validity/residual_check.py        # validity_v1.0.csv, needs NumPy
```

## Reference operations

The operations come from the reference classifier (18 → 32 → 3, training batch 256) by a rule fixed before
any energy measurement: the linear layer with the largest forward FLOP count per sample.

| Operation | Definition | Logical FLOPs |
|---|---|---|
| Update | one gradient step on the least squares objective, $W_1 = W_0 - \eta X^\top (X W_0 - Y)$, $X \in \mathbb{R}^{256\times 18}$, $W \in \mathbb{R}^{18\times 32}$ | 599,168 |
| Inference | one vector–matrix product $y = xW$, $x \in \mathbb{R}^{18}$, from a resident bank of 16 inputs | 1,152 |
| Update + inference | the sum of the two, as in the solicitation's $J_{LB} = J_{LB,\mathrm{train}} + J_{LB,\mathrm{infer}}$ | |

All arithmetic is strict IEEE FP32. Operands are seeded, stored as FP32 files and checked against frozen
SHA256 values in every run.

## Table

Energy per operation in µJ, with two sided 95% t intervals over blocks. *Above idle* subtracts the idle power
interpolated between the idle windows before and after each block, multiplied by the run duration. *Total* is
the energy integrated at the boundary without subtraction.

| Entry | Operation | Implementation | Operating state | Above idle (µJ) | Total (µJ) | µs per op | Blocks |
|---|---|---|---|---|---|---|---|
| J-U-CPU | update | CPU, OpenBLAS, 1 thread (archived E4 executable) | 10 W mode | **28.40** [26.06, 30.74] | 279.2 [275.4, 283.0] | 50.41 | 8 |
| J-U-GPU-CUBLAS | update | GPU, cuBLAS, 8 updates per CUDA Graph (archived E3 executable) | 10 W mode | 38.04 [35.88, 40.19] | 200.1 [197.9, 202.3] | 32.56 | 8 |
| J-I-CPU | inference | CPU, OpenBLAS, 4 threads pinned to cores 0 to 3 | 10 W mode | **0.1549** [0.1472, 0.1627] | 1.801 [1.786, 1.815] | 0.3314 | 8 |
| J-P-CPU | update + inference | J-U-CPU + J-I-CPU | 10 W mode | **28.56** [26.22, 30.89] | 281.0 [277.2, 284.8] | 50.74 | 8 + 8 |
| J-U-CPU-C1 | update | CPU, OpenBLAS, 1 thread, C1 comparison | 10 W mode | 28.47 [26.63, 30.31] | 277.2 [272.4, 282.0] | 50.09 | 16 |
| J-U-GPU-CUBLAS-C1 | update | GPU, cuBLAS graph, C1 comparison | 10 W mode | 38.24 [36.55, 39.93] | 199.9 [198.2, 201.6] | 32.56 | 16 |
| J-U-GPU-TORCHGRAPH-C1 | update | GPU, PyTorch CUDA Graph, 8 updates per graph | 10 W mode | 29.41 [28.68, 30.14] | **182.4** [181.6, 183.1] | 30.80 | 16 |
| P-U-1.5 | update | CPU, OpenBLAS, 1 pinned thread (archived Pi executable) | CPU at 1.5 GHz | **35.61** [31.62, 39.60] | 113.8 [109.7, 117.9] | 43.61 | 8 |
| P-I-1.5 | inference | same executable | CPU at 1.5 GHz | **0.2116** [0.1959, 0.2274] | 0.8378 [0.8161, 0.8595] | 0.3514 | 8 |
| P-P-1.5 | update + inference | P-U-1.5 + P-I-1.5 | CPU at 1.5 GHz | **35.82** [31.82, 39.82] | 114.7 [110.5, 118.8] | 43.96 | 8 |
| P-U-2.4 | update | same executable | CPU at 2.4 GHz | 48.09 [47.49, 48.68] | 105.3 [103.8, 106.8] | 27.24 | 8 |
| P-I-2.4 | inference | same executable | CPU at 2.4 GHz | 0.3031 [0.2989, 0.3073] | 0.7668 [0.7606, 0.7730] | 0.2195 | 8 |
| P-P-2.4 | update + inference | P-U-2.4 + P-I-2.4 | CPU at 2.4 GHz | 48.39 [47.80, 48.99] | **106.1** [104.6, 107.6] | 27.45 | 8 |

Bold marks the lowest value of each operation on each board under each convention.

Boundaries:

- **Jetson Orin NX**: module input rail `VDD_IN`, read by the onboard monitor at 100 ms. The monitor reports
  current in 8 mA steps, about 0.155 W at the measured 19.4 V. The carrier board and conversion losses at
  the board input lie outside it.
- **Raspberry Pi 5**: sum of the 12 rails reported by the power management IC, polled with
  `vcgencmd pmic_read_adc` every 100 ms and stamped at the midpoint of each call.

Intervals:

- The Pi update and inference were measured in the same eight blocks, so P-P intervals are paired.
- The Jetson update and inference come from separate experiments, so J-P-CPU uses a Welch interval.
- Intervals describe block to block repeatability under the recorded conditions. They do not include
  systematic sensor error, which needs an external reference on the same rail.

## Why the convention matters here

The lowest entry changes with the convention on both boards:

- **Jetson update**: lowest above idle is the CPU at 28.40 µJ. The PyTorch CUDA Graph is within the
  interval (paired difference in C1: CPU minus graph −0.94 µJ [−3.20, 1.32]). Lowest in total energy is
  the PyTorch CUDA Graph at 182.4 µJ, because in C1 the CPU took 19.3 µs longer per update at about 5 W of idle power.
- **Pi**: 1.5 GHz is lowest above idle (35.82 µJ per pair) and 2.4 GHz is lowest in total (106.1 µJ).

So a registered "lower bound" for either board is a pair of (convention, entry), not a single number.

## Validity (`validity_v1.0.csv`)

Every stored result behind the table was checked against an FP64 evaluation of the same operation, using
the canonical operands carried inside each archive (hash checked). Two candidate scalings are reported,
because the mapping of the update and the inference onto the scaled residual of the solicitation's
Figure 8 has not been agreed.

| Entries | Implementation | Outputs | Componentwise (valid ≤ 1) | Normwise, HPL form |
|---|---|---|---|---|
| J-U-CPU, J-U-CPU-C1 | archived Jetson CPU executable | 64 | 0.0084 | 0.0023 |
| J-U-GPU-CUBLAS, J-U-GPU-CUBLAS-C1 | archived cuBLAS graph executable | 64 | 0.0027 | 0.00084 |
| J-U-GPU-TORCHGRAPH-C1 | PyTorch CUDA Graph | 64 | 0.0029 | 0.0011 |
| J-I-CPU | Jetson CPU, 4 threads | 32 | 0.104 | 0.016 |
| P-U-1.5 | archived Pi executable | 36 | 0.0084 | 0.0023 |
| P-I-1.5 | archived Pi executable | 32 | 0.104 | 0.016 |

- *Componentwise* is the acceptance rule the experiments applied: the largest ratio of the error to its a
  priori FP32 rounding bound, entry by entry.
- *Normwise* divides the infinity norm of the error by the normwise rounding budget of the operation, in the
  form of HPL's scaled residual (formulas in `validity/residual_check.py`).
- The largest normwise value is 0.016, two orders of magnitude below "order one" and three below HPL's
  default threshold of 16 (HPL's convention, not part of Figure 8). Whichever threshold of order one the
  program adopts, every checked output passes.

What the check covers and what it doesn't:

- **Training outputs:** the weights after the first update of each run. The final weights after the full
  trajectory were checked against the least squares solution during acquisition (`*_checks.json` in each
  archive).
- **Jetson confirmation entries:** their own outputs are in the confirmation archive, which is not in this
  repository. The check uses the C1 runs of the same executables, identified by SHA256.
- **Pi 2.4 GHz entries:** not checked here. Their outputs are in the Pi confirmation archive. The
  executable is the one checked at 1.5 GHz.
- **Rejected attempts:** included in the B1 count of 36 update outputs. Validity does not depend on why a
  block was rejected.

## Sources

| Source | What it is |
|---|---|
| `sources/jetson_confirmation_block_slopes.csv` | Block slopes of the eight block Jetson confirmation (update, CPU and cuBLAS graph), recomputed from archive SHA256 `1ba874cc75b1d66cd0ea36e0a7f3ba834a306ffc314250206dfaf7403bc4e847` (136 runs) |
| `sources/pi_confirmation_block_slopes.csv` | Block slopes of the eight paired Pi blocks at 1.5 and 2.4 GHz, recomputed from archive SHA256 `551273374918cded10b6cff19fd2b272b92da1bc4f55df01c556dde2feab2fcc` (80 runs) |
| `../data/raw/e2_inference_repeatability/` | Jetson CPU inference. The builder re-fits every block from its runs and checks the archived block slopes |
| `../data/raw/c1_graph_comparison/` | Jetson C1 comparison. Re-fitted from runs the same way |
| `../data/raw/b1_build_agreement/` | Pi outputs and operands for the validity check |

The two confirmation archives are not in this repository. Their block slopes are, so every value can be
regenerated, and the archive hashes identify the evidence behind them.

## Superseded values

| Value | What it was | Replaced by |
|---|---|---|
| 37.0 µJ (Jetson) | GPU cuBLAS update, 36.9 µJ, from a three block confirmation, plus CPU inference 0.178 µJ (methodology document, October 2026) | J-U-GPU-CUBLAS (38.04 µJ, eight blocks) and J-I-CPU (0.155 µJ, eight blocks). The pair is now J-P-CPU, because the CPU update is lower above idle |

## Open decisions

The following decide which entry, if any, becomes the program lower bound. The table changes only by new
versions, never in place.

1. Workload: whether the reference classifier remains a reference, beside the vision workload.
2. Energy convention: above idle or total, matched to the kickoff SOTA.
3. Electrical boundary: onboard monitor, or an externally qualified channel.
4. Precision policy: FP32 only, or per precision.
5. Validity rule: the mapping of update and inference onto Figure 8, and its threshold.
6. Uncertainty convention: how systematic sensor error enters the stated interval.
7. Operating points: whether the bound is a minimum over a declared set of states.

## Change log

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-12-01 | First registration: 13 entries, validity check of 292 stored outputs |
