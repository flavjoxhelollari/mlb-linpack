# C1: Jetson processor confirmation with the full GPU search

Declared on 17 November 2026, after the N1 campaigns and before any C1 data.

## Why

N1 measured PyTorch with eight updates per CUDA Graph (`torch_graph`) on the Jetson in five blocks.
It used 25.1% less energy above idle than the cuBLAS graph (`ref_gpu`) that the original search
selected for the GPU, in five of five blocks, and tied the CPU reference above idle:
+1.14 uJ [-5.71, 7.98]. The confirmed Jetson reversal (CPU lower above idle, higher gross) was
measured against `ref_gpu` only. C1 confirms the reference against the full GPU search.

## Design

* Jetson Orin NX, 10 W mode, `VDD_IN`, EXP006 dependent training, strict FP32.
* Rows: `ref_cpu` (archived executable, hash checked), `ref_gpu` (archived cuBLAS graph, 8 updates per
  graph), `torch_graph` (PyTorch 2.11.0, 8 updates per CUDA Graph). The search selection from N1 is
  `ref_cpu` (lowest N1 net mean, 28.55 against 29.69 uJ).
* 16 blocks. Each block measures all three rows at four counts in the ratio 1:2:3:4, frozen by the pilot,
  shortest run about 12 s, seeded random order, 8 s recovery, idle windows of 90 s.
* Acceptance as in N1, including the clock rule for CPU rows only. A failed block is repeated once.
* Block count: the N1 paired spread of `ref_cpu - torch_graph` was about 5.5 uJ. With 16 blocks the
  95% interval half width is about 2.9 uJ and the 90% half width about 2.4 uJ, so a 10% equivalence
  margin (about 2.85 uJ) is resolvable if the true difference is near zero.

## Primary endpoint and decision rules

`ref_cpu - torch_graph`, net energy per update, paired over 16 blocks.

1. **CPU lower**: 95% interval entirely below zero. The CPU reference is confirmed against the full GPU
   search.
2. **Graph lower**: 95% interval entirely above zero. The search selection is overturned. Report both
   values. `torch_graph` becomes the selected Jetson training implementation, and because it was selected
   on C1 data, a further independent confirmation of at least 8 blocks is required before it is called
   the confirmed reference.
3. **Equivalent**: neither of the above, and the 90% interval lies inside +-10% of the `ref_cpu` mean.
   The reference value stays with `ref_cpu`, and the paper states that the two implementations are
   equivalent above idle within 10%. Gross energy then decides between them for the gross objective.
4. **Unresolved**: anything else. Report the interval and state that the net ranking of CPU and best
   GPU is not resolved by the onboard sensor.

## Secondary endpoints (reported whatever the outcome)

* Reversal against the best GPU: `ref_cpu - torch_graph`, gross energy (N1: -96.2 uJ in favor of the graph).
* Replication of the N1 search gap: `torch_graph - ref_gpu`, net and gross.
* Reproduction of the original confirmation: `ref_cpu - ref_gpu`, net and gross (confirmed:
  net -9.64 [-13.77, -5.51], gross +79.14 [74.01, 84.26] uJ).
* Time per update for all three rows, and the fraction of samples with CPU0 at nominal clock for the
  GPU rows.

No row, block or count is dropped after the data are seen. Any change to this file after acquisition
starts is an amendment and is reported with its date and reason.
