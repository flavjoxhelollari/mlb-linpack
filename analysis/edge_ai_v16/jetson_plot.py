"""Plot paired geometric means for two five-block framework experiments."""
import csv
from math import exp, log, log2, sqrt
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parent / 'output'
boards = ['Orin NX','Orin Nano Super']
models = [('torch_cuda','PyTorch eager'),('ref_gpu','cuBLAS graph'),('torch_graph','PyTorch graph')]
conventions = [('above_idle_uJ','Above idle'),('total_uJ','Total')]
inputs = {}
with (root.parent / 'data' / 'paired_updates.csv').open(newline='') as fp:
    for row in csv.DictReader(fp):
        index = (row['device'], int(row['block']), row['implementation'])
        assert index not in inputs
        inputs[index] = row
assert len(inputs) == 40

def ratio(board, arm, metric):
    # Each log ratio uses a concurrent reference from the same randomized block.
    x = [log(float(inputs[board,j,arm][metric])/float(inputs[board,j,'ref_cpu'][metric])) for j in range(1,6)]
    half = 2.7764451051977987 * stdev(x)/sqrt(5)
    return [exp(mean(x) + e*half) for e in [0,-1,1]]

plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','svg.fonttype':'none','font.size':7.4})
ink, muted, grid, ref = '#162C40','#40566A','#DAE2E9','#47596A'
W,H = 514,158
fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(0,H))
ax.axis('off')
def text(x,y,t,sz=7.5,weight='normal',ha='left',color=ink):
    ax.text(x,y,t,fontsize=sz,va='center',ha=ha,color=color,weight=weight)
def line(x,y,u,v,color=grid,lw=.5,**kw):
    ax.plot([x,u],[y,v],color=color,lw=lw,solid_capstyle='butt',**kw)

text(4,146,'GPU implementation',7.7,'bold')
text(101,146,'Energy',7.7,'bold')
centers=[113,78,43]
for i,((arm,label),y) in enumerate(zip(models,centers)):
    text(4,y,label,7.7,'bold')
    for j,((column,descr),color) in enumerate(zip(conventions,['#174E7A','#A84B1B'])):
        text(101,y+7-14*j,descr,7.4,color=color)
for y in (95.5,60.5):
    line(4,y,510,y,grid,.52)
line(4,131,510,131,'#B6C4D0',.65)
line(4,25,510,25,'#B6C4D0',.65)
results=[]
for k,board in enumerate(boards):
    start=[155,340][k]; length=137
    def pos(r):return start+(log2(r)+1)*length/4
    text(start,146,f"({chr(97+k)}) {board}",8,'bold')
    text(start+169,146,('10 W','25 W')[k],7.3,ha='right',color=muted)
    for tick in (.5,1,2,4,8):
        x=pos(tick)
        line(x,25,x,131,ref if tick==1 else grid,.9 if tick==1 else .42,zorder=1)
        text(x,18,f'{tick:g}',6.9,weight='bold' if tick==1 else 'normal',ha='center',color=ref)
    for i,((arm,label),y) in enumerate(zip(models,centers)):
        for j,((column,descr),color) in enumerate(zip(conventions,['#174E7A','#A84B1B'])):
            avg,lo,hi=ratio(board,arm,column)
            assert .5<=lo<=avg<=hi<=8
            results.append([board,label,descr,5,avg,lo,hi])
            yy=y+7-j*14
            line(pos(lo),yy,pos(hi),yy,color,1.06,zorder=2)
            for value in [lo,hi]:
                line(pos(value),yy-2.1,pos(value),yy+2.1,color,.82,zorder=2)
            ax.plot(pos(avg),yy,marker=['o','D'][j],mfc=color,mec=color,ms=[4.6,4.15][j],mew=.35,zorder=3)
            text(start+169,yy,f'{avg:.2f}×',7.45,ha='right',color=color)
    text(start+length/2,5.7,'GPU / CPU energy per update',7.15,'normal','center',muted)
with (root/'jetson_comparison.csv').open('w',newline='') as g:
    w=csv.writer(g,lineterminator='\n')
    w.writerow(['device','implementation','energy','paired_blocks','ratio','lower_95','upper_95'])
    w.writerows(results)
fig.savefig(root/'Jetson_Energy_Comparison.pdf',metadata={'Title':'GPU energy relative to the CPU in five paired blocks per Jetson'})
fig.savefig(root/'Jetson_Energy_Comparison.svg')
