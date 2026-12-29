"""Rebuild the classifier and training figures from the archived measurements."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.stats import t
base=Path(__file__).resolve().parent
data=base.parent/'edge_ai_v16/output'
out=base/'output'
out.mkdir(exist_ok=True)
ink='#132E43'
blue='#15587D'
rust='#A34113'
muted='#506477'
rule='#D5E0E5'
plt.rcParams.update({'pdf.fonttype':42,'font.family':'Liberation Sans','font.size':8.2,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':muted,'axes.linewidth':.55,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.labelcolor':ink,'xtick.major.size':2.4,'ytick.major.size':0,'axes.axisbelow':True})
v=pd.read_csv(data/'plot_data.csv').merge(pd.read_csv(data/'batch_savings.csv'),on='path')
assert len(v)==5
labels=['Pi CPU','NX CPU','NX GPU','Nano CPU','Nano GPU']
assert v.path.tolist()==labels
fig=plt.figure(figsize=(3.48,2.87))
def panel(bottom,lim,ticks):
    a=fig.add_axes([.186,bottom,.608,.304])
    a.set(xlim=lim,ylim=(-.55,4.55),yticks=range(4,-1,-1),yticklabels=labels,xticks=ticks)
    a.grid(axis='x',color=rule,lw=.48)
    for y in (3.5,1.5):a.axhline(y,lw=.47,zorder=0,c=rule,clip_on=False,xmin=-.27,xmax=1.31)
    return a
a=panel(.547,(30,60),[30,40,50,60])
b=panel(.076,(.8,1.15),[.8,.9,1,1.1])
fig.text(.01,.95,'(a)  Energy saved with indexed batches (%)',size=9,weight='bold')
fig.text(.01,.405,'(b)  Measured saving / predicted saving',size=9,weight='bold')
b.axvline(1,ls=(0,(3,2)),c=muted,lw=.9)
for i,r in v.iterrows():
    y=4-i
    a.plot([r.percent,r.total_process_pct],[y,y],color='#899fb0',lw=1.35)
    a.plot(r.percent,y,'o',color=blue,ms=4.1,label='Loop above idle' if not i else None)
    a.plot(r.total_process_pct,y,'s',color=rust,mfc='white',mew=1.1,ms=3.8,label='Total process' if not i else None)
    b.errorbar(r.ratio,y,xerr=[[r.ratio-r.lo],[r.hi-r.ratio]],fmt='o',color=blue,lw=1.05,capsize=2.1,ms=4)
    for axis,z,value,c in [(a,1.155,r.percent,blue),(a,1.315,r.total_process_pct,rust),(b,1.26,r.ratio,ink)]:
        axis.text(z,y,format(value,'.2f' if axis==b else '.1f'),transform=axis.get_yaxis_transform(),ha='right',va='center',weight='bold',color=c)
a.legend(loc='lower left',bbox_to_anchor=(-.275,1.035),frameon=False,borderaxespad=0,ncol=2,columnspacing=1,handlelength=.9,handletextpad=.36)
for z,label,c in [(1.155,'Loop',blue),(1.32,'Total',rust)]:
    a.text(z,1.12,label,transform=a.transAxes,weight='bold',color=c,ha='right',size=7.8)
fig.savefig(out/'Batch_savings_Nano.pdf',metadata={'CreationDate':None})


def classifier_plot(table, filename):
    fig=plt.figure(figsize=(3.48,1.64))
    a=fig.add_axes([.188,.30,.785,.50])
    a.set_xscale('log',base=2)
    a.set(xlim=(.46,17),ylim=(-.53,4.6),yticks=range(4,-1,-1),yticklabels=labels,xticks=[.5,1,2,4,8,16],xticklabels=['0.5','1','2','4','8','16'])
    a.axvspan(.5,2,fc='#d9ece7',lw=0)
    a.axvline(2,lw=.9,c='#32675c')
    a.axvline(1,lw=.7,ls=':',c=muted)
    for x in [4,8,16]:a.axvline(x,lw=.5,c=rule)
    for y in [3.5,1.5]:a.axhline(y,c=rule,lw=.45,xmin=-.22,clip_on=False)
    q=pd.read_csv(out/table)
    nano=pd.read_csv(data/'nano_transfer.csv')
    for i,(device,processor) in enumerate([('pi','cpu'),('jetson','cpu'),('jetson','cuda'),('nano','cpu'),('nano','cuda')]):
        for mode,c,marker,dy in [('train',blue,'o',.168),('infer',rust,'s',-.168)]:
            if device=='nano':
                g=nano[(nano.processor==processor)&(nano.operation==mode)].iloc[0]
                m,lo,hi=g.geometric_ratio,g.lo,g.hi
            else:
                u=q[(q.board==device)&(q.device==processor)&(q['mode']==mode)]
                r=np.log(u.measured_J/u.forecast_J)
                assert len(u)==8
                m,lo,hi=np.exp(r.mean()+np.array([0,-1,1])*t.ppf(.975,7)*r.sem())
            a.errorbar(m,4-i+dy,xerr=[[m-lo],[hi-m]],color=c,lw=1,capsize=1.9,marker=marker,ms=3.6,mfc=c if mode=='train' else 'white',label=('Training' if mode=='train' else 'Inference') if not i else None)
    a.legend(loc='lower left',bbox_to_anchor=(.41,1.07),ncol=2,frameon=False,borderaxespad=0,columnspacing=.7,handlelength=1.05,handletextpad=.3)
    a.text(1,4.94,'Factor of two',color='#24574c',fontsize=8,weight='bold',ha='center')
    fig.text(.55,.04,'Measured / predicted energy above idle',ha='center')
    fig.savefig(out/filename,metadata={'CreationDate':None})
    plt.close(fig)


classifier_plot("classifier.csv", "Classifier_transfer.pdf")
classifier_plot("classifier_loop.csv", "Classifier_transfer_loop.pdf")
