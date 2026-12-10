#!/usr/bin/env bash
# Recompute the headline results of the paper from the archived raw measurements.
#
#   bash reproduce.sh            writes everything under build/reproduce
#
# Needs Python 3.10 or newer. Every step uses the standard library only, except the Kria clock pair replay,
# which needs numpy. Nothing here needs the boards.
set -euo pipefail
cd "$(dirname "$0")"
work=build/reproduce
rm -rf "$work"
mkdir -p "$work"/{x1,l1,t2,t4,k5,d1}

extract() {   # extract DIR ARCHIVE...
    local dir=$1; shift
    for archive in "$@"; do tar -xzf "$archive" -C "$dir"; done
}

for i in 1 2 3 4; do
    mkdir -p "$work/x1/MLB_X1_SQ192_Crossover_session_$i"
    extract "$work/x1/MLB_X1_SQ192_Crossover_session_$i" \
        "data/raw/x1_processor_selection/MLB_X1_SQ192_Crossover_session_$i.tar.gz"
done
extract "$work/l1" data/raw/l1_loop_ladder/MLB_L1_pi_results.tar.gz data/raw/l1_loop_ladder/MLB_L1_jetson_results.tar.gz
extract "$work/t2" data/raw/t2_detector_transfer/MLB_T2_detector_results.tar.gz
extract "$work/t4" data/raw/t4_fp16_detector/MLB_T4_session.tar.gz
extract "$work/k5" data/raw/k1_kria/k5_kria_experiment.tar.gz
extract "$work/d1" data/raw/d1_dataloader/MLB_D1_pi_results.tar.gz data/raw/d1_dataloader/MLB_D1_jetson_results.tar.gz

echo "== Software changes at fixed work (Section 5.1)"
echo "-- CUDA Graph grouping, Jetson, four sessions (Table 4)"
python3 -I kit/g2_grouping/analyze_g2.py "$work/g2" data/raw/g2_grouping_replication/MLB_G2_session_{1,2,3,4}.tar.gz \
    > "$work/grouping.txt"
python3 -I -c '
import json, sys
s = json.load(open(sys.argv[1]))
print("saving per update, q=2 minus q=64, mean of four session means [95% interval], frozen forecast")
for k, name, unit in (("time_us", "time", "us"), ("gross_uJ", "total energy", "uJ"), ("net_uJ", "energy above idle", "uJ")):
    p, f = s["primary_session_level"][k], s["forecast"][k]
    m, lo, hi = p["mean"], p["low"], p["high"]
    print(f"  {name}: {m:.3f} {unit} [{lo:.3f}, {hi:.3f}], forecast {f}")
' "$work/g2/g2_summary.json" | tee -a "$work/grouping.txt"
echo
echo "-- Kria KV260 clock pair, 0.67 against 1.33 GHz, K1 (Supplementary Table S2)"
python3 -I kit/kria/replay_k1.py data/raw/k1_kria/k1_kria_campaign_20261202T233731Z.tar.gz | tee "$work/kria_clock.txt"
echo
echo "-- Kria KV260 clock pair, K2 on the same boot, seven complete blocks (Supplementary Table S2)"
python3 -I kit/kria/replay_k2.py data/raw/k1_kria/k1r_kria_campaign_20261203T034139Z_incomplete.tar.gz \
    | tee "$work/kria_clock_k2.txt"
echo
echo "-- Kria KV260, one request every 10 s, K5 (Fig. 3, Supplementary Section S4)"
python3 -I analysis/kria_k5_summary.py "$work/k5" | tee "$work/kria_periodic.txt"
echo
echo "== Transfer to complete tasks (Section 5.2)"
echo "-- YOLO11n at FP32, three execution paths, forecasts from the same block"
python3 -I kit/t2_detector/analyze_t2.py "$work/t2/MLB_T2_detector/trials.csv" "$work/t2/t2_result.json" \
    > "$work/detector.txt"
echo "   written to $work/t2/t2_result.json, summarized under headline 3 below"
echo
echo "-- YOLO11n at FP32 after three restarts, frozen forecast (Table 6)"
python3 -I kit/t3_detector/analyze_t3.py "$work/t3" data/raw/t3_detector_restarts/MLB_T3_session_{1,2,3}.tar.gz \
    | tee "$work/detector_restarts.txt"
echo
echo "-- Classifier loop ladder (Fig. 5, Supplementary Table S3)"
python3 kit/l1_loop_ladder/analyze_l1.py "$work/l1/MLB_L1_pi" "$work/l1/MLB_L1_jetson" --out "$work/l1/out" \
    | tee "$work/loop_ladder.txt"
echo
echo "-- Replacing the DataLoader (Supplementary Table S4)"
python3 kit/d1_dataloader/analyze_d1.py "$work/d1/MLB_D1_pi" "$work/d1/MLB_D1_jetson" --out "$work/d1/out" \
    | tee "$work/dataloader.txt"
echo
echo "-- YOLO11n at FP32 and FP16 (Table 7)"
python3 kit/t4_fp16/analyze_t4.py "$work/t4/MLB_T4_fp16/trials.csv" "$work/t4/t4_result.json" \
    | tee "$work/fp16.txt"
echo
echo "== Processor selection (Section 5.3)"
echo "-- Rules scored by prediction error and decision cost (Table 8)"
python3 -I analysis/reproduce_processor_table.py "$work/x1" | tee "$work/processor_table.txt"
echo
echo "-- Timing sensitivity of the processor comparison (Supplementary Section S7)"
python3 -I analysis/x1_timing_shift_check.py "$work/x1" | tee "$work/timing_shift.txt"
echo
echo "== Headline results"
python3 -I analysis/headlines.py "$work" | tee "$work/headlines.txt"
echo
echo "Outputs are in $work"
