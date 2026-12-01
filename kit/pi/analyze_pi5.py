#!/usr/bin/env python3
"""Analysis of a Pi 5 MLB-Linpack campaign; same estimator as the Jetson confirmation (E9).

net energy E_net = integral of P over the measured window - P_ref x duration,
  P_ref interpolated in time between the block's pre and post reference windows.
energy per operation = slope of E_net against N over all valid runs of a configuration and operation;
95% interval = slope +/- t(k-1) sd(block slopes)/sqrt(k).
"""
import argparse, csv, json, math, warnings
warnings.filterwarnings('ignore', message='All-NaN slice')
from pathlib import Path
import numpy as np
from scipy import stats



def integrate(t, p, s, e):
    """Trapezoid integral of p over [s, e], interpolating at the window edges."""
    if not (t[0] <= s < e <= t[-1]):
        raise ValueError('telemetry does not cover the window')
    inner = (t > s) & (t < e)
    tt = np.concatenate([[s], t[inner], [e]]); pp = np.concatenate([[np.interp(s, t, p)], p[inner], [np.interp(e, t, p)]])
    return float(np.sum(0.5 * (pp[1:] + pp[:-1]) * np.diff(tt))), int(inner.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--name', default='Raspberry Pi 5'); ap.add_argument('--boundary', default='internal PMIC rails')
    a = ap.parse_args(); d = Path(a.dir)
    T = list(csv.DictReader(open(d / 'telemetry.csv')))
    t = np.array([int(x['mono_ns']) for x in T]) * 1e-9; p = np.array([float(x['power_W']) for x in T])
    aux = {k: np.array([float(x[k]) for x in T]) for k in ('temp_C', 'cpu0_freq_MHz', 'fan_rpm')}
    M = list(csv.DictReader(open(d / 'markers.csv')))

    refs = {}
    for r in M:
        if r['kind'] != 'ref':
            continue
        s, e = int(r['start_mono_ns']) * 1e-9, int(r['end_mono_ns']) * 1e-9
        E, n = integrate(t, p, s, e)
        refs[(r['config'], r['op'], r['block'], r['label'])] = dict(P=E / (e - s), mid=0.5 * (s + e), n=n)

    rows = []
    for r in M:
        if r['kind'] != 'run':
            continue
        s, e = int(r['start_mono_ns']) * 1e-9, int(r['end_mono_ns']) * 1e-9
        E, n = integrate(t, p, s, e)
        pre, post = refs[(r['config'], r['op'], r['block'], 'pre')], refs[(r['config'], r['op'], r['block'], 'post')]
        mid = 0.5 * (s + e)
        Pref = pre['P'] + (post['P'] - pre['P']) * (mid - pre['mid']) / (post['mid'] - pre['mid'])
        dur = e - s; N = int(r['N']); Enet = E - Pref * dur
        w = (t >= s) & (t <= e)
        rows.append(dict(run_id=r['run_id'], config=r['config'], operation=r['op'], shape=r.get('shape', 'exp006'), flops_per_op=int(r['flops_per_op']),
                         block=int(r['block']), target_s=float(r['target_s']),
                         operations_N=N, duration_s=round(dur, 6), samples=n, power_run_W=E / dur, power_ref_W=Pref,
                         power_net_W=E / dur - Pref, energy_raw_J=E, energy_net_J=Enet, energy_per_op_uJ=Enet / N * 1e6,
                         valid=int(r['valid']), ref_drift_pct=100 * abs(post['P'] - pre['P']) / max(E / dur - Pref, 1e-12),
                         temp_min_C=np.nanmin(aux['temp_C'][w]), temp_max_C=np.nanmax(aux['temp_C'][w]),
                         freq_min_MHz=np.nanmin(aux['cpu0_freq_MHz'][w]), freq_max_MHz=np.nanmax(aux['cpu0_freq_MHz'][w]),
                         fan_min_rpm=np.nanmin(aux['fan_rpm'][w]) if np.isfinite(aux['fan_rpm'][w]).any() else float('nan'),
                         fan_max_rpm=np.nanmax(aux['fan_rpm'][w]) if np.isfinite(aux['fan_rpm'][w]).any() else float('nan')))
    fmt = lambda v: f"{v:.6g}" if isinstance(v, float) else v
    with open(d / 'runs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow({k: fmt(v) for k, v in r.items()}) for r in rows]

    summ, blk = [], []
    for cfg in sorted({r['config'] for r in rows}):
        for op in ('train', 'infer'):
            rr = [r for r in rows if r['config'] == cfg and r['operation'] == op and r['valid'] == 1]
            if len(rr) < 3:
                continue
            N = np.array([r['operations_N'] for r in rr], float); E = np.array([r['energy_net_J'] for r in rr])
            slope, icpt, rval, _, _ = stats.linregress(N, E)
            bs = []
            for b in sorted({r['block'] for r in rr}):
                m = [r for r in rr if r['block'] == b]
                if len(m) >= 2:
                    bs.append(stats.linregress([r['operations_N'] for r in m], [r['energy_net_J'] for r in m]).slope)
                    blk.append(dict(config=cfg, operation=op, block=b, slope_uJ_per_op=f"{bs[-1]*1e6:.6g}"))
            k = len(bs)
            if k >= 2:
                se = np.std(bs, ddof=1) / math.sqrt(k); tq = stats.t.ppf(0.975, k - 1)
                lo, hi = slope - tq * se, slope + tq * se; cv = 100 * np.std(bs, ddof=1) / np.mean(bs)
            else:
                lo = hi = cv = float('nan')
            F = rr[0]['flops_per_op']
            summ.append(dict(config=cfg, operation=op, shape=rr[0]['shape'], flops_per_op=F, runs=len(rr), blocks=k,
                             energy_per_op_uJ=slope * 1e6, ci95_low_uJ=lo * 1e6, ci95_high_uJ=hi * 1e6,
                             ci95_halfwidth_pct=100 * (hi - lo) / 2 / slope if slope else float('nan'),
                             pJ_per_flop=slope / F * 1e12, block_cv_pct=cv, fit_r2=rval ** 2, intercept_J=icpt,
                             mean_power_net_W=float(np.mean([r['power_net_W'] for r in rr])),
                             max_ref_drift_pct=float(max(r['ref_drift_pct'] for r in rr)),
                             invalid_runs=sum(1 for r in rows if r['config'] == cfg and r['operation'] == op and r['valid'] != 1)))
    with open(d / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader(); [w.writerow({k: fmt(v) for k, v in r.items()}) for r in summ]
    with open(d / 'block_slopes.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['config', 'operation', 'block', 'slope_uJ_per_op']); w.writeheader(); w.writerows(blk)

    best = {}
    for op in ('train', 'infer'):
        c = [s for s in summ if s['operation'] == op]
        if c:
            best[op] = min(c, key=lambda s: s['energy_per_op_uJ'])
    L = [f"MLB-Linpack EXP006, {a.name} (characterization)", "=" * 72,
         f"Boundary : {a.boundary}",
         "Workload : EXP006, canonical Jetson operands (hash-verified)",
         f"Telemetry: {len(t)} samples, median interval {np.median(np.diff(t))*1e3:.0f} ms", ""]
    for s in summ:
        L.append(f"{s['config']:>13s} {s['operation']:5s}  {s['energy_per_op_uJ']:.5g} uJ/op  "
                 f"[{s['ci95_low_uJ']:.5g}, {s['ci95_high_uJ']:.5g}]  (+/-{s['ci95_halfwidth_pct']:.1f}%)  "
                 f"{s['pJ_per_flop']:.4g} pJ/FLOP  R2={s['fit_r2']:.5f}  P_net={s['mean_power_net_W']:.3f} W  "
                 f"block CV={s['block_cv_pct']:.1f}%  invalid={s['invalid_runs']}")
    L.append("")
    if len(best) == 2:
        tot = best['train']['energy_per_op_uJ'] + best['infer']['energy_per_op_uJ']
        L.append(f"Lowest found: training {best['train']['energy_per_op_uJ']:.5g} uJ ({best['train']['config']}), "
                 f"inference {best['infer']['energy_per_op_uJ']:.5g} uJ ({best['infer']['config']})")
        L.append(f"Combined (characterization, not confirmed): {tot:.5g} uJ")
    L.append("Runs: temp %.1f-%.1f C, cpu0 %.0f-%.0f MHz, fan %s rpm" % (
        min(r['temp_min_C'] for r in rows), max(r['temp_max_C'] for r in rows),
        min(r['freq_min_MHz'] for r in rows), max(r['freq_max_MHz'] for r in rows),
        "n/a" if all(math.isnan(r['fan_min_rpm']) for r in rows) else
        f"{min(r['fan_min_rpm'] for r in rows):.0f}-{max(r['fan_max_rpm'] for r in rows):.0f}"))
    (d / 'FINAL_SUMMARY.txt').write_text("\n".join(L) + "\n")
    json.dump(dict(summary=summ, lowest={k: v['config'] for k, v in best.items()}), open(d / 'FINAL_SUMMARY.json', 'w'), indent=1, default=float)
    print("\n".join(L))

    try:  # plain figure: net energy against N, per configuration and operation
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, op in zip(axs, ('train', 'infer')):
            for i, cfg in enumerate(sorted({r['config'] for r in rows})):
                rr = [r for r in rows if r['config'] == cfg and r['operation'] == op and r['valid'] == 1]
                if not rr:
                    continue
                N = np.array([r['operations_N'] for r in rr], float); E = np.array([r['energy_net_J'] for r in rr])
                sl, ic = np.polyfit(N, E, 1); xx = np.array([0, N.max() * 1.05])
                ax.scatter(N / 1e6, E, s=26, facecolor='white' if i else '#111', edgecolor='#111', label=cfg, zorder=3)
                ax.plot(xx / 1e6, ic + sl * xx, color='#111' if i == 0 else '#888', lw=1.1)
            ax.set_title('Training step' if op == 'train' else 'Inference'); ax.set_xlabel('operations per run (millions)')
            ax.set_ylabel('net energy (J)'); ax.spines[['top', 'right']].set_visible(False); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout(); fig.savefig(d / 'energy_vs_N.png', dpi=200)
    except Exception as ex:
        print(f"(figure skipped: {ex})")


if __name__ == '__main__':
    main()
