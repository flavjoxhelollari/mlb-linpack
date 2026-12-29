# Measuring and Predicting Energy Savings from Software Optimizations in Edge AI Systems

**Flavjo Xhelollari and Juntao Chen** · Fordham University · v19 review artifact

A benchmark can predict energy accurately and still recommend a costly change. We test three decisions using measurements from a Jetson Orin NX, a Jetson Orin Nano, a Raspberry Pi 5 and a Kria KV260. Each comparison uses the same device and measurement boundary.

| Decision | Main result |
| --- | --- |
| Does FP16 save 5% of module energy between frames? | On the Orin NX, savings reached 4.49% at four frames per second and 5.44% at five in the second experiment. The measurement includes the wait for the next frame. |
| Does changing how training batches are built save energy? | Indexed batches reduced total process energy in all 40 pairs. The five configurations saved 33.6% to 52.1% on average and produced identical final weights within each pair. |
| Which processor should handle a request? | Replacing mean startup overhead with a loop intercept reduced average prediction error from 11.46% to 11.07% but increased the cost of seven requests by 1.73 J. |

See the [results and sensitivity checks](analysis/edge_ai_v19/RESULTS.md) for intervals, measurement boundaries and the mapping to v19. The [experiment index](analysis/edge_ai_v16/EXPERIMENTS.md) describes the underlying studies.

## Reproduce v19

On Linux or macOS with Bash and Python 3.12, start in a directory without an existing checkout. Install Inkscape for the PDF version of Figure 1. Without it the script still creates the SVG and runs all numerical checks. The figures use Liberation Sans where available.

```bash
git clone --depth 1 --single-branch --branch review/edge-ai-v19 https://github.com/flavjoxhelollari/mlb-linpack.git
cd mlb-linpack
python3.12 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r analysis/edge_ai_v16/requirements.txt
bash reproduce_review.sh
```

After installation the replay works offline. It needs no boards, models or GPU. It checks input hashes, recomputes estimates and compares 15 base tables and eight additional tables with the checked CSVs. A mismatch stops the run with a nonzero exit code.

| Command from the repository root | What it checks |
| --- | --- |
| `bash reproduce_review.sh` | Full review replay, including the two checks below, sensitivity analyses and figure generation |
| `python3 review_checks.py` | Quick check with the Python standard library. Recomputes processor comparisons from the trials and uses the checked session means for the distance projection |
| `bash analysis/edge_ai_v16/reproduce.sh` | Base analysis cited at [a259269](https://github.com/flavjoxhelollari/mlb-linpack/tree/a259269969655608ad9a77c297ad80ed48a4db83). The full replay uses freshly computed session means |

Outputs go to `analysis/edge_ai_v16/output/` and `analysis/edge_ai_v19/output/`. Use the latter for Figures 1, 6 and 7. Each directory has its own tracked `expected/` tables. The v16 directory name preserves the original paths and checksums. Earlier figure numbers in its notes refer to that version.

## Scope and citation

The analysis covers 21 completed Orin Nano studies. Periodic detector measurements come from the Orin NX. Nano periodic detector values are projections. Measurements use onboard monitors. Replaying them cannot establish absolute sensor accuracy or energy use in flight.

The [earlier study](README_legacy.md), root `reproduce.sh` and `paper/` describe the original three device work. The v19 package adds analysis and results. It does not distribute the v19 manuscript, lab photos, detector weights or private machine logs.

[CITATION.cff](CITATION.cff) identifies this review version. Include the commit SHA when reporting a replay. The authors have not selected a repository license.
