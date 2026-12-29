"""Compare regenerated CSVs with the checked snapshots, allowing floating point variation."""
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent
tables = sorted((base/'expected').glob('*.csv'))
if len(tables) != 15:
    raise ValueError('Reference table set incomplete')
for path in tables:
    actual = pd.read_csv(base/'output'/path.name, float_precision='round_trip')
    reference = pd.read_csv(path, float_precision='round_trip')
    pd.testing.assert_frame_equal(actual,reference,check_exact=False,rtol=2e-8,atol=2e-12,
                                  obj=path.name)
for plot in ('Batch_savings_Nano','Nano_ablation','Jetson_Energy_Comparison'):
    if not (base/'output'/(plot+'.pdf')).read_bytes().startswith(b'%PDF'):
        raise ValueError(plot)
print(f"{len(tables)} tables matched. Three PDF plots generated.")
