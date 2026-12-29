#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONOPTIMIZE=0 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
bash analysis/edge_ai_v16/reproduce.sh
python3 review_checks.py --replayed
cd analysis/edge_ai_v19
python3 audit.py
python3 classifier.py
python3 plots.py
python3 budget.py
python3 verify.py
cd ../v22
python3 extract.py
python3 sensitivity.py
python3 check_tables.py
python3 figures.py
python3 verify.py
cd ../v24
python3 distance.py
python3 verify.py
