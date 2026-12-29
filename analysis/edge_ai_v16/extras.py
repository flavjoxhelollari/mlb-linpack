"""Check the bounds, timing shifts and forecasts used in the comparison tables."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from scipy.integrate import trapezoid

base = Path(__file__).resolve().parent
data, out = base/'data', base/'output'


def ci(x):
    x = np.asarray(x)
    return x.mean()+np.array([0,-1,1])*t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=2e-8,atol=2e-12)


def decision(m):
    _, low, high = ci(m)
    return "meets" if low > 0 else "below" if high < 0 else "unresolved"


w = pd.read_csv(data/'periods.csv',float_precision='round_trip')
close(2*w.matched/(w.observed+w.reference),w.agreement)
traces = dict(tuple(pd.read_csv(data/'module.csv.gz').groupby(['study','session','block'])))
w['resident_W'] = (w.pre_resident_W+w.post_resident_W)/2
for r in w.itertuples():
    g = traces[r.study,r.session,r.block]
    ns = g.ns.to_numpy()
    for sign, ref in [(-1,r.shift_early_J),(1,r.shift_late_J)]:
        a,b = r.start_ns+sign*97000000,r.end_ns+sign*97000000
        if not ns[0] <= a < b <= ns[-1]:
            raise ValueError("shift coverage")
        grid = np.r_[a,ns[(ns>a)&(ns<b)],b]
        close(trapezoid(np.interp(grid,ns,g.mW)/1000,(grid-a)*1e-9)/r.n,ref)

rows = []
for (study,f), g in w.groupby(['study','fps']):
    means = g.groupby(['session','precision']).mean(numeric_only=True).unstack()
    c = means.module_J_frame
    power = means.resident_W
    ceiling = ci(100*(1-power.fp32/(f*c.fp32)))
    row = dict(study=study,fps=f,ceiling_pct=ceiling[0],lo=ceiling[1],hi=ceiling[2],
               idle_diff_mW=1000*(power.fp16-power.fp32).mean())
    for key,v in [('primary_window',c),('early',means.shift_early_J),('late',means.shift_late_J)]:
        margin = 1000*(.95*v.fp32-v.fp16)
        row[key+'_mJ'] = margin.mean()
        row[key+'_decision'] = decision(margin)
    rows.append(row)
pd.DataFrame(rows).to_csv(out/'bounds.csv',index=False)
print("Verified 160 agreement ratios and 320 shifted integrations.")

raw = pd.read_csv(out/'nano_blocks.csv',float_precision='round_trip')
blocks = {s:g.pivot(index='block',columns='metric',values='value') for s,g in raw.groupby('study')}
pred = json.loads((data/'nano_forecasts.json').read_text())
rows = []
for dev in ('cpu','cuda'):
    for mode,n in [('train',2800),('infer',2040)]:
        x = blocks['n1'+mode][f'full_torch_{dev}.{mode}/net_J_per_op']*n
        y = (blocks['t1'][dev+'.train/net_J_per_unit']*n if mode=='train'
             else blocks['t1'][dev+'.infer/net_J_pass'])
        close(x.mean(),pred['t1']['predicted_J'][dev+'.'+mode])
        ratio,low,high = np.exp(ci(np.log(y/x.mean())))
        rows.append(dict(processor=dev,operation=mode,forecast_J=x.mean(),mean_J=y.mean(),
                         geometric_ratio=ratio,lo=low,hi=high))
pd.DataFrame(rows).to_csv(out/'nano_transfer.csv',index=False)
rows = []
for q in (4,16,64):
    x = pred['gtest']['time_s'][str(q)]
    y = blocks['gtest'][f'q{q}.train/seconds_per_op']
    rows.append(dict(updates_per_launch=q,forecast_us=x*1e6,measured_us=y.mean()*1e6,
                     MAPE_pct=100*abs(1-x/y).mean()))
pd.DataFrame(rows).to_csv(out/'nano_grouping.csv',index=False)
for r in pd.read_csv(data/'batches.csv').itertuples():
    if r.path.startswith('nano_'):
        name = r.path[5:]+'.'+r.arm
        close(blocks['d1'].loc[r.block,name+'/net_J_per_unit']*r.updates,r.loop_net_J)
        close(blocks['d1'].loc[r.block,name+'/total_J_process'],r.process_J)
for r in pd.read_csv(data/'paired_updates.csv').itertuples():
    if r.device=='Orin Nano Super':
        label = {'ref_cpu':'cpu1','ref_gpu':'q8'}.get(r.implementation,r.implementation)
        for key,value in zip(('net_J','total_J','seconds'),(r.above_idle_uJ,r.total_uJ,r.time_us)):
            close(blocks['n1train'].loc[r.block,label+'.train/'+key+'_per_op']*1e6,value)
print("Checked Nano training pairs, framework comparisons and classifier calibration.")
