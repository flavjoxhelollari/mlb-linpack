"""Retrospective module energy projection for Section 7 and Supplement S12.

Only the 4 and 5 FPS runs of the second Orin NX experiment are paired.
The unit of inference is the session. The projection assumes the steady
periodic rate continues for 1 km at 10 m/s. It excludes startup, the
camera, other carrier loads and propulsion.
"""
from pathlib import Path
import csv
import hashlib
from statistics import mean, stdev
from math import sqrt
from scipy.stats import t

here = Path(__file__).resolve().parent
root = here.parents[1]
data = root / 'analysis/edge_ai_v16/data/periods.csv'
expected_hash = 'afb00b7a31baf4fd4bf51f081c314b42bcc06ddaaf01e436cf5a829b8d035cb4'
if hashlib.sha256(data.read_bytes()).hexdigest() != expected_hash:
    raise ValueError('Unexpected periods.csv. See the input checksums.')
with data.open(newline='') as fh:
    rows = [r for r in csv.DictReader(fh) if r['study'] == 'T6']
sessions = [1, 2, 3, 4]
rates = [4, 5]
seconds = 1000 / 10
if len(rows) != 64:
    raise ValueError('Expected four blocks per session at both rates and precisions.')
projected = []
for session in sessions:
    result = dict(session=session)
    for rate in rates:
        for engine in ['fp16', 'fp32']:
            group = [r for r in rows if int(r['session']) == session
                     and int(r['fps']) == rate and r['precision'] == engine]
            if sorted(int(r['block']) for r in group) != [1, 2, 3, 4]:
                raise ValueError('Missing or duplicate block')
            if any(int(r['n']) != 256 or int(r['missed']) for r in group):
                raise ValueError('Frame count or deadline check failed')
            energy = mean(float(r['module_J_frame']) for r in group)
            result[f'{engine}_{rate}fps'] = seconds * rate * energy
    result['fp16_5_minus_4'] = result['fp16_5fps'] - result['fp16_4fps']
    result['fp32_minus_fp16_5'] = result['fp32_5fps'] - result['fp16_5fps']
    projected.append(result)

summary = []
for key in list(projected[0])[1:]:
    values = [r[key] for r in projected]
    n = len(values)
    delta = t.ppf(0.975, n-1) * stdev(values) / sqrt(n)
    summary.append(dict(metric=key, sessions=n, mean_J_km=f'{mean(values):.9f}',
                        half_width_95_J_km=f'{delta:.9f}'))
    print(f'{key:22s} {mean(values):.2f} +/- {delta:.2f} J/km')
with (here/'distance_expected.csv').open(newline='') as f:
    expected = list(csv.DictReader(f))
if len(summary) != len(expected):
    raise ValueError('Missing summary rows')
tex = (root/'main.tex').read_text() if (root/'main.tex').exists() else ''
for actual, ref in zip(summary, expected):
    if actual['metric'] != ref['metric'] or str(actual['sessions']) != ref['sessions']:
        raise ValueError(actual)
    m, h = [float(actual[k]) for k in ['mean_J_km', 'half_width_95_J_km']]
    if (f'{m:.2f}', f'{h:.2f}') != (ref['mean_J_km'], ref['half_width_95_J_km']):
        raise ValueError(actual)
    if tex and not actual['metric'].startswith('fp32_4') and not actual['metric'].startswith('fp32_5'):
        if rf'\conf{{{m:.2f}}}{{{h:.2f}}}' not in tex:
            raise ValueError('Manuscript disagrees with '+actual['metric'])
out = here/'output'
out.mkdir(exist_ok=True)
for name, values in [('distance_sessions', projected), ('distance_summary', summary)]:
    with (out/(name+'.csv')).open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=values[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(values)
print('Distance projection verified from 64 windows in four paired sessions.')
