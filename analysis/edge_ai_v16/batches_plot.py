from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parent/'output'
v=pd.read_csv(base/'plot_data.csv')
ink='#102B42';blue='#145782';warm='#AE4911';slate='#4E6577';rule='#D6DFE6'
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':slate,'axes.linewidth':.55,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.labelcolor':ink,'xtick.major.size':2.4,'ytick.major.size':0,'axes.axisbelow':True})
fig=plt.figure(figsize=(3.48,2.92))
def panel(bottom,lim,ticks):
    a=fig.add_axes([.217,bottom,.635,.313])
    a.set(xlim=lim,ylim=(-.56,4.55),yticks=range(4,-1,-1),yticklabels=v.path,xticks=ticks)
    a.grid(axis='x',color=rule,lw=.48)
    for y in (3.5,1.5):a.axhline(y,lw=.42,zorder=0,c='#e4e9ee',clip_on=False,xmin=-.29,xmax=1.22)
    return a
a=panel(.54,(0,7.3),[0,2,4,6])
b=panel(.075,(.8,1.15),[.8,.9,1,1.1])
fig.text(.012,.95,'(a)  Energy above idle per update (mJ)',size=8.7,weight='bold')
fig.text(.012,.408,'(b)  Measured saving / predicted saving',size=8.7,weight='bold')
fig.text(.983,.883,'Saved',weight='bold',ha='right')
b.axvline(1,ls=(0,(3,2)),c=slate,lw=.9)
for i,r in v.iterrows():
    y=4-i
    a.plot([r.indexed,r.loader],[y,y],color='#9aaebf',lw=1.35)
    a.plot(r.loader,y,'s',color=warm,mfc='white',mew=1.1,ms=4.1,label='DataLoader' if i==0 else None)
    a.plot(r.indexed,y,'o',color=blue,ms=4.5,label='Indexed batches' if i==0 else None)
    b.errorbar(r.ratio,y,xerr=[[r.ratio-r.lo],[r.hi-r.ratio]],fmt='o',color=blue,lw=1.05,capsize=2.1,ms=4)
    for ax,t in [(a,f'{r.percent:.0f}%'),(b,f'{r.ratio:.2f}')]:
        ax.text(1.195,y,t,transform=ax.get_yaxis_transform(),ha='right',va='center',weight='bold',color=blue)
a.legend(loc='lower left',bbox_to_anchor=(-.05,1.018),frameon=False,borderaxespad=0,ncol=2,columnspacing=1,handlelength=.8,handletextpad=.41)
fig.savefig(base/'Batch_savings_Nano.pdf',metadata={'CreationDate':None})
