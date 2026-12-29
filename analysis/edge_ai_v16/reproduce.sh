#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONOPTIMIZE=0 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python3 replay.py
python3 nano.py
python3 extras.py
python3 jetson_plot.py
python3 batches_plot.py
python3 components_plot.py
python3 verify.py
echo "Replay complete. See output/ for the tables and plots."
