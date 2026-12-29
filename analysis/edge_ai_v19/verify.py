"""Fail on missing results, changed statistics or unreadable plot headers."""
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd

base = Path(__file__).resolve().parent
output = base / "output"
names = ("classifier", "classifier_loop", "processor_rules", "forecast_comparison", "margins", "omissions", "processors", "training")
for name in names:
    expected = pd.read_csv(base/"expected"/(name+".csv"), float_precision="round_trip")
    actual = pd.read_csv(output/(name+".csv"), float_precision="round_trip")
    pd.testing.assert_frame_equal(actual, expected, rtol=2e-8, atol=2e-12, check_exact=False, obj=name)
svg = ET.parse(output/"energy_budget.svg")
if not svg.getroot().tag.endswith("}svg"):
    raise ValueError("Invalid SVG for Figure 1")
plots = ["Classifier_transfer", "Classifier_transfer_loop", "Batch_savings_Nano"]
if shutil.which("inkscape"):
    plots.append("energy_budget")
for name in plots:
    data = (output/(name+".pdf")).read_bytes()
    if not data.startswith(b"%PDF") or not data.rstrip().endswith(b"%%EOF"):
        raise ValueError(f"Invalid PDF for {name}")
print(f"v19 replay passed. {len(names)} additional tables matched, {len(plots)} PDFs and one SVG generated.")
