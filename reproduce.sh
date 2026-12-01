#!/usr/bin/env bash
# Recompute the headline results of the paper from the archived raw measurements.
#
#   bash reproduce.sh            writes everything under build/reproduce
#
# Needs Python 3.10 or newer. The processor table and the timing check use the standard library only.
# The loop ladder analysis also uses only the standard library. Nothing here needs the boards.
set -euo pipefail
cd "$(dirname "$0")"
work=build/reproduce
rm -rf "$work"
mkdir -p "$work"/{x1,l1,t4}

extract() {   # extract ARCHIVE... into DIR
    local dir=$1; shift
    for archive in "$@"; do tar -xzf "$archive" -C "$dir"; done
}

for i in 1 2 3 4; do
    mkdir -p "$work/x1/MLB_X1_SQ192_Crossover_session_$i"
    extract "$work/x1/MLB_X1_SQ192_Crossover_session_$i" \
        "data/raw/x1_processor_selection/MLB_X1_SQ192_Crossover_session_$i.tar.gz"
done
extract "$work/l1" data/raw/l1_loop_ladder/MLB_L1_pi_results.tar.gz data/raw/l1_loop_ladder/MLB_L1_jetson_results.tar.gz
extract "$work/t4" data/raw/t4_fp16_detector/MLB_T4_session.tar.gz

echo "== Processor selection, Table X (Section V-C)"
python3 -I analysis/reproduce_processor_table.py "$work/x1" | tee "$work/processor_table.txt"
echo
echo "== Timing sensitivity of the processor comparison (supplement)"
python3 -I analysis/x1_timing_shift_check.py "$work/x1" | tee "$work/timing_shift.txt"
echo
echo "== Classifier loop ladder, Table IX (Section V-B)"
python3 kit/l1_loop_ladder/analyze_l1.py "$work/l1/MLB_L1_pi" "$work/l1/MLB_L1_jetson" --out "$work/l1/out" \
    | tee "$work/loop_ladder.txt"
echo
echo "== YOLO11n at FP32 and FP16, Table VIII (Section V-B)"
python3 kit/t4_fp16/analyze_t4.py "$work/t4/MLB_T4_fp16/trials.csv" "$work/t4/t4_result.json" \
    | tee "$work/fp16.txt"
echo
echo "Outputs are in $work"
