"""Numerical replay for the three main comparisons. All inputs are local."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import t
from scipy.integrate import trapezoid

base=Path(__file__).resolve().parent
src=base/'data'
out=base/'output'
out.mkdir(exist_ok=True)
def require(test, why):
    if not test:
        raise ValueError(why)
def ci(values):
    v=np.asarray(values,float)
    require(len(v)>1 and np.isfinite(v).all(),'nonfinite data or too few units')
    h=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return v.mean()+h*np.array([0,-1,1])
def check(v,goal,d=2):
    require(round(float(v),d)==float(goal),f'check failed {v} vs {goal}')
def write(name,rows):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
def read(name):
    return pd.read_csv(src/name,float_precision='round_trip')
for line in (base/'INPUTS.sha256').read_text().splitlines():
    sha,name=line.split(maxsplit=1)
    require(hashlib.sha256((base/name).read_bytes()).hexdigest()==sha,'input changed '+name)
# Detector. Each session contributes one paired estimate per rate.
p=read('module.csv.gz')
w=read('periods.csv')
keys=['study','session','block']
traces={k:g for k,g in p.groupby(keys)}
require(len(traces)==32 and len(w)==160 and w.n.sum()==40960,'incomplete record')
replay=[]
for r in w.itertuples():
    g=traces[r.study,r.session,r.block]
    ns=g.ns.to_numpy()
    require(ns[0]<r.start_ns<r.end_ns<ns[-1] and np.all((np.diff(ns)>0)&(np.diff(ns)<=300000000)),'clock or telemetry gap')
    require(r.n==256 and (r.end_ns-r.start_ns)*r.fps==r.n*10**9,'incorrect period')
    require(r.missed==0 and r.agreement>=dict(fp16=.97,fp32=.98)[r.precision],'service check failed')
    grid=np.r_[r.start_ns,ns[(ns>r.start_ns)&(ns<r.end_ns)],r.end_ns]
    power=np.interp(grid,ns,g.mW.to_numpy())/1000
    replay.append(trapezoid(power,(grid-r.start_ns)/1e9)/r.n)
np.testing.assert_allclose(replay,w.module_J_frame,atol=1e-9,rtol=1e-9)
w['raw']=replay
sessions=[];results=[]
for (study,f),v in w.groupby(['study','fps']):
    d=v.pivot(index=['session','block'],columns='precision',values='raw')
    require(len(d)==16 and d.notna().all().all() and d.groupby(level=0).size().tolist()==[4]*4,'missing pairs')
    q=d.groupby(level=0).mean()
    m=1000*(.95*q.fp32-q.fp16)
    s=100*(1-q.fp16/q.fp32)
    for i in q.index:
        sessions.append(dict(study=study,fps=f,session=i,fp32_J=q.fp32[i],fp16_J=q.fp16[i],saving_pct=s[i],margin_mJ=m[i]))
    # Thresholds for two separate perturbations. Signed values below zero indicate a deficit.
    for k,x in [('saving_pct',s),('margin_mJ',m),('common_W',m*f/50),('extra_fp16_mW',m*f)]:
        results.append(dict(study=study,fps=f,quantity=k,**dict(zip(['mean','lo','hi'],ci(x)))))
    check(s.mean(),{('T5',1):1.14,('T5',5):5.37,('T5',10):9.8,('T6',4):4.49,('T6',5):5.44}[study,f])
    print(study,f,'FPS',ci(s).round(4),'%   margin',ci(m).round(4),'mJ')
write('sessions',sessions)
write('thresholds',results)
# Comparing predictions on consecutive images with task measurements.
a=read('consecutive.csv')
cross=[];forecasts=[]
for board,v in a.groupby('board'):
    require(len(v)==24,'missing detector block')
    savings={};percentages={}
    for scope,g in v.groupby('scope'):
        q=g.pivot(index='block',columns='precision',values='total_J_image')
        savings[scope]=1000*(q.fp32-q.fp16)
        percentages[scope]=100*(1-q.fp16/q.fp32)
        if scope=='task':
            net=g.pivot(index='block',columns='precision',values='net_J_image')
            idle=g.groupby('block').idle_W.mean()
            for f in [1,4,5,10]:
                pred=100*(net.fp32-net.fp16)/(net.fp32+idle/f)
                forecasts.append(dict(board=board,fps=f,**dict(zip(['predicted_pct','lo','hi'],ci(pred)))))
    for measure,vals in [('mJ',savings),('percentage_points',percentages)]:
        delta=ci(vals['task']-vals['synthetic'])
        check(delta[0],{'NX':{'mJ':22.8,'percentage_points':-11},'Nano':{'mJ':14.8,'percentage_points':-5.9}}[board][measure],1)
        cross.append(dict(board=board,unit=measure,**dict(zip(['task_minus_model','lo','hi'],delta))))
write('scope',cross)
write('forecast_only',forecasts)
# Batch construction. Preserve pairing, and distinguish the two denominators.
b=read('batches.csv')
require(len(b)==80 and b.max_weight_difference.eq(0).all(),'weight difference or missing trial')
b['uJ']=1e6*b.loop_net_J/b.updates
plot=[];batch=[]
order={'pi_cpu':'Pi CPU','jetson_cpu':'NX CPU','jetson_cuda':'NX GPU','nano_cpu':'Nano CPU','nano_cuda':'Nano GPU'}
for name,desc in order.items():
    x=b[b.path==name]
    require(x.predicted_uJ.nunique()==1,'changing forecast')
    q=x.pivot(index='block',columns='arm',values='uJ')
    require(q.shape==(8,2) and q.notna().all().all(),'unpaired blocks')
    pct=100*(1-np.exp(np.log(q.sliced/q.loader).mean()))
    ratio=ci((q.loader-q.sliced)/x.predicted_uJ.iloc[0])
    r=x.groupby('arm').process_J.mean()
    proc=100*(1-r.sliced/r.loader)
    check(proc,dict(zip(order,[52.1,38.1,37.6,35.1,33.6]))[name],1)
    check(pct,dict(zip(order,[56,46,47,46,41]))[name],0)
    plot.append(dict(path=desc,loader=q.loader.mean()/1000,indexed=q.sliced.mean()/1000,percent=pct,ratio=ratio[0],lo=ratio[1],hi=ratio[2]))
    batch.append(dict(path=desc,above_idle_pct=pct,total_process_pct=proc,saved_J=r.loader-r.sliced))
write('batch_savings',batch)
write('plot_data',plot)
cc=read('components.csv')
v=cc[cc.study=='l1'].pivot(index='block',columns='metric',values='value')
for dev in ('cpu','cuda'):
    stages=v[sorted(x for x in v if x.startswith(dev+'.s') and x.endswith('/net_J_per_unit'))]
    np.testing.assert_allclose(1e6*(stages.iloc[:,1]-stages.iloc[:,0]).mean(),b[b.path=='nano_'+dev].predicted_uJ)
v=cc[cc.study=='n3'].pivot(index='block',columns='metric',values='value')
probe=np.exp(ci(np.log(v['q8.train/net_J_per_op']/(v['gpu_fma_graph.train/net_J_per_op']/8))))
for value,expected in zip(probe,[3.07,3.05,3.09]):check(value,expected)
print('Nano arithmetic ratio',probe.round(4))
# Processor decisions. Average within a session before forming intervals.
x=read('x1_trials.csv').pivot(index=['session','block'],columns=['count','processor'],values='task_J')
require(x.shape==(24,14) and x.notna().all().all(),'incomplete processor comparisons')
pred=json.loads((src/'x1_frozen_predictions.json').read_text())['predictions']
cost={};mape={}
for rule in ['M1_frozen_eq11','M2_loop_intercept','M3_median_outside','B1_affine_energy']:
    cost[rule]=sum(x[p['count'],p[rule+'_choice']] for p in pred)
    mape[rule]=np.mean([100*abs(p[rule+'_'+dev+'_J']/x[p['count'],dev].mean()-1) for p in pred for dev in ('cpu','gpu')])
write('decisions',[dict(rule=k,MAPE=mape[k],joules=v.mean()) for k,v in cost.items()])
u,v=list(cost)[:2]
diff=ci((cost[v]-cost[u]).groupby(level=0).mean())
for a,z in zip([mape[u],mape[v],*diff],[11.46,11.07,1.73,1.45,2.01]):check(a,z)
print('Loop intercept minus primary, J per seven requests',diff.round(4))
print('Checked all three comparisons, including 160 periodic windows and 40 paired batch tests.')
