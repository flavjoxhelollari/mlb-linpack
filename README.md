# Energy Benchmarking for Edge AI Systems: Measurement, Prediction, and Decision Making

**Flavjo Xhelollari and Juntao Chen** · Fordham University · v24 review artifact

Which energy measurements are enough to make a deployment decision? We compare predicted and measured savings on the same device and over the same workload. The experiments use a Jetson Orin NX, a Jetson Orin Nano Super, a Raspberry Pi 5 and a Kria KV260. The monitors cover different components, so the results compare configurations within each device.

| Decision | Evidence |
| --- | --- |
| Can FP16 save 5% of module energy per frame? | At one frame per second on the Orin NX, unchanged idle power limited savings to 2.09%. In the second experiment, FP16 saved **4.49% at four frames per second** and **5.44% at five**. Each measurement includes the wait for the next frame. |
| Can the cost of constructing training batches predict the benefit of replacing the data loader? | Indexed batches reduced total process energy in **all 40 pairs**, with identical final weights within each pair. Mean savings ranged from **33.6% to 52.1%** across five configurations. Including calibration uncertainty changed the interpretation of the Pi result. |
| Does lower average prediction error lead to a cheaper processor choice? | In a retrospective comparison, the loop intercept rule reduced mean absolute percentage error from 11.46% to 11.07%. Its estimate of the energy difference between processors was less accurate. Its choices cost **1.73 ± 0.28 J more** for one request of each of seven sizes. |

**What changed in v24?** We projected module energy per kilometer from the four sessions of the second Orin NX experiment. At 10 m/s, raising the rate from four to five frames per second would capture 100 more images per kilometer and increase FP16 module energy by **4.62 ± 0.41 J/km**. Holding the rate at five and switching from FP32 to FP16 would save **29.24 ± 1.37 J/km**. Both estimates use paired 95% Student intervals. The measurements come from cached images in the laboratory.

[Distance analysis and results](analysis/v24/README.md) · [Results and uncertainty calculations](analysis/v22/RESULTS.md) · [Analysis and data sources](analysis/v22/README.md) · [Experiment index](analysis/edge_ai_v16/EXPERIMENTS.md)

## Reproduce v24

Use Bash and Python 3.12 on Linux or macOS. Install Inkscape for PDF export of Figure 1. Without Inkscape the replay still produces the SVG and checks the numerical results. The plots use Liberation Sans. Start in a directory without an existing checkout.

```bash
git clone --depth 1 --single-branch --branch review/edge-ai-v24 https://github.com/flavjoxhelollari/mlb-linpack.git
cd mlb-linpack
git rev-parse HEAD
python3.12 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r analysis/edge_ai_v16/requirements.txt
bash reproduce_review.sh
```

After installation the replay runs offline on a CPU. It needs no edge device, model weights or private manuscript files. It checks input hashes, compares the 27 earlier numerical tables and two new distance tables against stored results, verifies the printed values in Tables 7 and 8 and generates plots. A successful run ends with `v24 replay passed`. A mismatch stops the script with a nonzero exit code.

| v24 result | Generated path |
| --- | --- |
| Sections 7 and S12, paired distance estimates | `analysis/v24/output/distance_summary.csv` |
| Sections 7 and S12, projections by session | `analysis/v24/output/distance_sessions.csv` |
| Figure 1, periodic detection | `analysis/v22/output/energy_budget.svg` and optional PDF |
| Figure 6, classifier loops | `analysis/edge_ai_v19/output/Classifier_transfer_loop.pdf` |
| Figure 7, indexed batches | `analysis/v22/output/Batch_savings_Nano.pdf` |
| Table 7, ten ratios and twenty confidence limits | `analysis/v22/output/figure6_table7.csv` |
| Table 8, detector calibration across restarts | `analysis/v22/output/detector_errors.csv` |
| Table S4, uncertainty from both experiments | `analysis/v22/output/training_uncertainty.csv` |
| Processor errors and cost by session | `analysis/v22/output/paired_rules.csv` |
| Sensitivity to a hypothetical common load | `analysis/v22/output/common_load.csv` |

For a quick check with the Python standard library, run `python3 review_checks.py`. It checks processor choices, selected periodic results and both distance contrasts using archived session means. The full replay recomputes the means and runs the additional checks.

## Scope and citation

The replay includes 21 completed Nano studies. Periodic detector measurements come from the Orin NX. Nano periodic detector estimates are projections. The onboard monitors establish repeatability at their respective boundaries. These experiments do not measure energy in flight or calibrate the monitors against an external meter.

The [v22 commit](https://github.com/flavjoxhelollari/mlb-linpack/tree/135f6ed212d8ec49203230de7e9c2927b8c4eecb) supplies the measurements and earlier analyses cited in the v24 PDF. This branch adds the projection in Sections 7 and S12 using the same input file. No new board sessions were run. The table above lists the current figure outputs. The [legacy documentation](README_legacy.md), `paper/` and root `reproduce.sh` cover earlier work.

[CITATION.cff](CITATION.cff) identifies the software and data package. Include the commit SHA when reporting results. The authors have not selected a repository license.
