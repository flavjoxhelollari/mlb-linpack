"""Draw the cumulative Nano ablation from the original paired block data."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from scipy.stats import t
base=Path(__file__).resolve().parent/'output'
df=pd.read_csv(base.parent/'data/components.csv')
df=df[df.study=='l1'].pivot(index='block',columns='metric',values='value')
ink='#102B42'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#4E6577','axes.linewidth':.55,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'xtick.major.size':2.4,'ytick.major.size':0,'axes.axisbelow':True})
fig=plt.figure(figsize=(6.96,1.62))
for i,(kind,title,names,scale,yt) in enumerate([
 ('s','(a)  Training (mJ per update)',['Synthetic','DataLoader','Module','Adam','Host reads'],1e3,[0,2,4,6]),
 ('i','(b)  Inference (µJ per sample)',['Synthetic','Module','Argmax','Store'],1e6,[0,100,200,300])]):
    x=np.arange(len(names))
    ax=fig.add_axes([.042+i*.53,.16,.426-i*.041,.62])
    ax.set(xticks=x,xticklabels=names,yticks=yt,xlim=(-.29,x[-1]+.33),ylim=(0,yt[-1]*1.29))
    ax.grid(axis='y',lw=.52,c='#D6DFE6')
    for d,m,c in [('cpu','o','#145782'),('cuda','s','#AC480D')]:
        v=df[sorted(k for k in df if k.startswith(d+'.'+kind) and k.endswith('/net_J_per_unit'))]*scale
        y=v.mean().values
        ax.errorbar(x,y,yerr=v.sem()*t.ppf(.975,7),color=c,marker=m,ms=4,markeredgewidth=.9,lw=1.15,elinewidth=.8,capsize=2.3,ls='-' if d=='cpu' else '--',label=d.upper())
    fig.text(.004+i*.495,.895,title,weight='bold',size=8.7)
    if i==1:ax.legend(loc='upper right',bbox_to_anchor=(1.063,1.292),frameon=False,ncol=2,handlelength=1.6,columnspacing=1,handletextpad=.5,borderaxespad=0)
fig.savefig(base/'Nano_ablation.pdf',metadata={'CreationDate':None})
