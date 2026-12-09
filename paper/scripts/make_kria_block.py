"""Supplementary figure: one Kria block at 1.33 GHz, from power trace to joules per update.

python3 scripts/make_kria_block.py <extracted K1 archive folder>
"""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(sys.argv[1]) / 'block_1_1333MHz'
NAVY, ORANGE, IDLE, WARM, GRAY = '#1F4E79', '#C0571B', '#DCE6F0', '#F6E3D6', '#9AA5B1'
tel = np.genfromtxt(root / 'telemetry.csv', delimiter=',', names=True)
marks = [r for r in csv.DictReader(open(root / 'markers.csv')) if r['op'] == 'train']
runs = list(csv.DictReader(open(root / 'integrated_runs.csv')))
runs = [r for r in runs if r['operation'] == 'train']
t0 = int(marks[0]['start_mono_ns'])
sec = lambda ns: (int(ns) - t0) / 1e9
t = (tel['mono_ns'] - t0) / 1e9
end = sec(marks[-1]['end_mono_ns'])
keep = (t >= -2) & (t <= end + 2)
t, p = t[keep], tel['power_W'][keep]
kernel = np.ones(100) / 100  # 0.5 s at 5 ms
smooth = np.convolve(p, kernel, mode='same')

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.45), gridspec_kw={'width_ratios': [2.1, 1]})
highlight = 'T20s'
runs_m = [m for m in marks if m['kind'] == 'run']
for m in marks:
    s, e = sec(m['start_mono_ns']), sec(m['end_mono_ns'])
    if m['kind'] == 'ref':
        a.axvspan(s, e, color=IDLE, lw=0)
        a.text((s + e) / 2, 5.6, 'idle window', ha='center', fontsize=7, color=NAVY)
for i, m in enumerate(runs_m):
    s, e = sec(m['start_mono_ns']), sec(m['end_mono_ns'])
    a.axvspan(s - 20, s, facecolor='none', hatch='////', edgecolor='#D9C3B3', lw=0)
    hl = m['label'] == highlight
    a.axvspan(s, e, color=ORANGE if hl else '#B8C4D0', alpha=0.45 if hl else 0.45, lw=0)
    a.text((s + e) / 2, 5.6 if i % 2 == 0 else 5.5, f"{int(m['N']):,}", ha='center', fontsize=7,
           color=ORANGE if hl else 'black', fontweight='bold' if hl else 'normal')
s0 = sec(runs_m[0]['start_mono_ns'])
a.annotate('warm up', (s0 - 10, 5.33), ha='center', fontsize=7, color='#8A5A3C')
a.plot(t, p, color=GRAY, lw=0.3, alpha=0.6)
a.plot(t, smooth, color=NAVY, lw=1.0)
a.set_xlim(t[0], t[-1]); a.set_ylim(4.85, 5.7)
a.set_xlabel('Time (s)'); a.set_ylabel('Power on the 5 V rail (W)')
a.set_title('(a) Power trace, training update, block 1. Labels give completed updates N', fontsize=8, loc='left')

N = np.array([int(r['N']) for r in runs]); E = np.array([float(r['gross_J']) for r in runs])
slope, icpt = np.polyfit(N, E, 1)
xs = np.linspace(0, N.max() * 1.05, 50)
b.plot(xs / 1e3, icpt + slope * xs, color=NAVY, lw=1)
for r, n, e in zip(runs, N, E):
    hl = highlight in r['run_id']
    b.plot(n / 1e3, e, 'o', ms=5, color=ORANGE if hl else NAVY, zorder=3)
    if hl:
        b.annotate(f'{n:,} updates\n{e:.1f} J', (n / 1e3, e), xytext=(n / 1e3 * 0.86, e * 0.47), ha='center', fontsize=7, color=ORANGE, arrowprops=dict(arrowstyle='-', color=ORANGE, lw=0.6))
b.text(N.max() * 1.05 / 1e3, E.max() * 0.06, f'slope {slope * 1e6:.1f} $\\mu$J per update\nintercept {icpt:.2f} J', fontsize=7, ha='right')
b.set_xlim(0, N.max() * 1.08 / 1e3); b.set_ylim(0, E.max() * 1.08)
b.set_xlabel('Completed updates (thousands)'); b.set_ylabel('Total energy of the run (J)')
b.set_title('(b) Energy against count', fontsize=8, loc='left')
fig.tight_layout(pad=0.4)
fig.savefig('figures/kria_block.pdf'); fig.savefig('figures/kria_block.png', dpi=200)
print(f'slope {slope*1e6:.2f} uJ, intercept {icpt:.3f} J')
