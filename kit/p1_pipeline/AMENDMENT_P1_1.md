# P1 amendment 1, 2026-11-23, before any scored data

**What happened.** The first smoke launch on the Pi stopped in its discarded warm up. The features rung
produced the frozen 9,180 windows in the frozen order, but the gate reported a maximum relative feature
difference of 0.189 against `all_windows.npz` (limit 1e-5). No block ran.

**Cause, reproduced off the board.** The Pi had pandas 3.1.1. pandas 3.1 deprecated `float_precision` in
`read_csv` and always parses floats with correct rounding. The original features, and the frozen copy in
this kit, come from the earlier default parser, which pandas 3.0.5 still uses. The two parsers differ in the
last bit of 119,824 of the 972,054 timestamps. One sample of `cond-16-r3` then falls on the other side of a
1 s window boundary, so windows 8066 and 8067 each gain or lose one sample. Every other window matches to
4e-10. The checkpoint's 9,180 predictions are identical under both parsers. With pandas 3.0.5 and the Pi's
NumPy 2.2.4 the maximum difference is 4.0e-10.

**Change.** The pipeline runs with pandas 3.0.5, the version that reproduces the original features, installed
in the user site with NumPy held at the system 2.2.4. `run_p1.py` refuses any other pandas version. The
worker, the gate (1e-5), the analysis and the protocol are unchanged. The failed folder is kept on the Pi as
`~/MLB_P1_pi_failed_pandas311` and the rerun starts in a fresh `~/MLB_P1_pi`.

**Consequence for interpretation.** The parse rung measures the pandas 3.0.5 parser. A deployment on a newer
pandas would parse with a different algorithm, whose cost P1 does not measure.
