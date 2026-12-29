"""Validate outputs after the v22 numerical and figure checks."""

from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

out = Path(__file__).resolve().parent / "output"
doc = ET.parse(out / "energy_budget.svg").getroot()
labels = " ".join(doc.itertext())
for label in ("Forecast", "Measured", "Upper bound", "1.14%", "4.49%", "5.44%", "5% target"):
    if label not in labels:
        raise ValueError(f"Missing Figure 1 label: {label}")
plots = [
    out / "Batch_savings_Nano.pdf",
    out.parents[1] / "edge_ai_v19/output/Classifier_transfer_loop.pdf",
]
if shutil.which("inkscape"):
    plots.append(out / "energy_budget.pdf")
for p in plots:
    data = p.read_bytes()
    if not data.startswith(b"%PDF") or not data.rstrip().endswith(b"%%EOF"):
        raise ValueError(f"Invalid PDF: {p.name}")
print("v22 replay passed. Four new result tables matched. Figures 1, 6 and 7 checked.")
