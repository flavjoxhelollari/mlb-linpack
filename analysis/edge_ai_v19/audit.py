"""Offline checks for v19. Use Python 3 with numpy, pandas and scipy."""
from pathlib import Path
import json
import hashlib
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import t

base = Path(__file__).resolve().parent
out = base / "output"
out.mkdir(exist_ok=True)
d = base.parent / "edge_ai_v16" / "data"
for line in (d.parent / "INPUTS.sha256").read_text().splitlines():
    digest, name = line.split()
    if hashlib.sha256((d.parent / name).read_bytes()).hexdigest() != digest:
        raise ValueError(name)


def ci(x):
    x = np.array(x)
    return x.mean() + np.array([0, -1, 1]) * t.ppf(.975, len(x)-1) * x.std(ddof=1)/np.sqrt(len(x))


def sign(lo, hi):
    return 'positive' if lo > 0 else 'negative' if hi < 0 else 'unresolved'


def table(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(out / (name+'.csv'), index=False, float_format="%.8f")
    print(name, frame.round(4).to_string(index=False), sep='\n')


omissions = []


def sensitivity(name, values):
    assert list(values.index) == [1, 2, 3, 4]
    for i in range(5):
        y = values.drop(i) if i else values
        m, lo, hi = ci(y)
        omissions.append(dict(endpoint=name, omitted_session=i, mean=m, lo=lo, hi=hi,
                              interval_sign=sign(lo, hi), positive_sessions=sum(y>0)))


w = pd.read_csv(d/'periods.csv')
assert len(w) == 160 and w.n.eq(256).all()
w['resident'] = (w.pre_resident_W+w.post_resident_W)/2
w['service'] = (w.missed == 0) & (w.agreement >= np.where(w.precision=='fp16',.97,.98))
assert w.service.all()
c = pd.read_csv(d/'consecutive.csv').query("board=='NX'")
idle = c.groupby("block").idle_W.mean()
assert len(idle)==6
forecasts, decisions = [], []
for (study, f), g in w.groupby(['study','fps']):
    assert len(g)==32 and g.groupby(['session','precision']).size().eq(4).all()
    sess = g.groupby(['session','precision']).mean(numeric_only=True).unstack()
    observed = sess.module_J_frame
    obs_pct = (100*(1-observed.fp16/observed.fp32)).mean()
    H = 1000*(.95*observed.fp32-sess.resident.fp32/f)
    M = 1000*(.95*observed.fp32-observed.fp16)
    for metric, y in [('H', H), ('M', M)]:
        label = f'{study}_{f}_{metric}_mJ'
        sensitivity(label,y)
        m,lo,hi = ci(y)
        decisions.append(dict(endpoint=label,mean=m,lo=lo,hi=hi,interval_sign=sign(lo,hi)))
    for scope, z in c.groupby("scope"):
        a = z.pivot(index='block',columns='precision',values='net_J_image')
        total = a.add(idle/f,axis=0)
        pred = 100*(1-total.fp16/total.fp32)
        margin,low,high = ci(1000*(.95*total.fp32-total.fp16))
        test_idle = g.loc[g.precision == 'fp32', 'idle_W'].mean()
        sensitivity_pct = 100*(a.fp32-a.fp16)/(a.fp32+test_idle/f)
        forecasts.append(dict(study=study,fps=f,scope=scope,observed_pct=obs_pct,
                              pct_with_test_idle=sensitivity_pct.mean(),
                              predicted_pct=pred.mean(),abs_error_pp=abs(pred.mean()-obs_pct),
                              fp32_bias_mJ=1000*(total.fp32.mean()-observed.fp32.mean()),
                              fp16_bias_mJ=1000*(total.fp16.mean()-observed.fp16.mean()),
                              saving_bias_mJ=1000*((a.fp32-a.fp16).mean()-(observed.fp32-observed.fp16).mean()),
                              predicted_M_mJ=margin,cal_lo=low,cal_hi=high))
table('margins',decisions)
table('forecast_comparison',forecasts)
x = pd.read_csv(d/'x1_trials.csv')
p = pd.DataFrame(json.loads((d/'x1_frozen_predictions.json').read_text())['predictions']).set_index('count')
assert len(x)==336 and x.groupby(['session','block','count','processor']).size().eq(1).all()
session_rows = []
for s,g in x.groupby('session'):
    m = g.groupby(['count','processor']).task_J.mean().unstack().loc[p.index]
    result = {'session':s}
    for key,rule in [('primary','M1_frozen_eq11'),('intercept','M2_loop_intercept')]:
        est = pd.DataFrame({dev:p[rule+'_'+dev+'_J'] for dev in ('cpu','gpu')})
        delta = est - m
        result[key+'_MAPE'] = (delta/m).abs().to_numpy().mean()*100
        result[key+'_gap_MAE_J'] = (delta.cpu-delta.gpu).abs().mean()
        result[key+'_vs_GPU_J'] = (m.cpu-m.gpu)[p[rule+'_choice']=='cpu'].sum()
    session_rows.append(result)
table('processors', session_rows)
q = pd.DataFrame(session_rows).set_index('session')
sensitivity('primary_vs_GPU_J',q.primary_vs_GPU_J)
sensitivity('intercept_vs_primary_J',q.intercept_vs_GPU_J-q.primary_vs_GPU_J)
table('omissions',omissions)
b = pd.read_csv(d/'batches.csv')
assert len(b)==80 and b.max_weight_difference.eq(0).all()
batch = []
for path,g in b.groupby('path'):
    loop = g.pivot(index='block',columns='arm',values='loop_net_J')
    total = g.pivot(index='block',columns='arm',values='process_J')
    assert len(loop)==8 and g.updates.nunique()==1 and g.predicted_uJ.nunique()==1
    delta = (loop.loader-loop.sliced)*1e6/g.updates.iloc[0]
    batch.append(dict(path=path,pairs=len(loop),positive_loop_pairs=(delta>0).sum(),
                      positive_process_pairs=(total.loader>total.sliced).sum(),
                      process_pct=100*(1-total.sliced.mean()/total.loader.mean()),
                      measured_over_fixed_forecast=delta.mean()/g.predicted_uJ.iloc[0]))
table('training',batch)

# Verify the published rounding and the retrospective sensitivity summaries.
reported = pd.DataFrame(decisions).set_index('endpoint')
for k, target in {
    'T5_1_H_mJ':[-144.25,-162.53,-125.97], 'T5_1_M_mJ':[-191.39,-197.73,-185.05],
    'T5_5_H_mJ':[50.43,48.30,52.56], 'T5_5_M_mJ':[3.92,2.16,5.69],
    'T5_10_H_mJ':[74.03,72.59,75.46], 'T5_10_M_mJ':[28.20,27.56,28.85],
    'T6_4_H_mJ':[33.59,30.62,36.55], 'T6_4_M_mJ':[-6.68,-8.13,-5.23],
    'T6_5_H_mJ':[46.87,39.61,54.14], 'T6_5_M_mJ':[4.73,2.13,7.33]
}.items():
    np.testing.assert_allclose(reported.loc[k,['mean','lo','hi']].to_numpy(float),target,atol=.005,rtol=0)
assert len(batch)==5 and all(a['positive_process_pairs']==a['positive_loop_pairs']==8 for a in batch)
f = pd.DataFrame(forecasts).query("study=='T6' and scope=='synthetic'").sort_values('fps')
np.testing.assert_allclose(f.predicted_pct,[4.26,5.23],atol=.005,rtol=0)
for k, count in [('T5_5_M_mJ',4),('T6_4_H_mJ',4),('T6_4_M_mJ',4),('T6_5_M_mJ',3),
                 ('primary_vs_GPU_J',1),('intercept_vs_primary_J',4)]:
    all_rows=[a for a in omissions if a['endpoint']==k]
    assert len(all_rows)==5 and all_rows[0]['omitted_session']==0
    assert sum(a['interval_sign']==all_rows[0]['interval_sign'] for a in all_rows[1:])==count
print('Verified Table 5 margins, 40 paired training comparisons and retrospective checks.')
