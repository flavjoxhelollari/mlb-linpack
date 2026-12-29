"""Editable Fig. 1. Run from this directory with Python 3.9+ and Inkscape."""
from draw import *
import csv

import subprocess, shutil
blue='#185779';dim='#476272';copper='#A7431C';light='#dfe9ee';rule='#b8c7cf'
def path(d,fc,sc='none',sw=0.4):
 add(f'<path d="{d}" fill="{fc}" stroke="{sc}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"/>')
def ellipse(x,y,rx,ry,c,stroke='none',sw=.5):
 add(f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" fill="{c}" stroke="{stroke}" stroke-width="{sw}"/>')
def center(x,y,t,sz=8.5,c=ink,b=False):txt(x,y,t,sz,b,c,'middle')
def rotor(x,y,size,tilt):
 group('motor-'+str(x),f'translate({x} {y}) scale({size})')
 # Projected disc, carbon blades and hub
 ellipse(0,0,16.1,3.6,'#e5edf1','#9bafb9',.43)
 group('blade-'+str(x),f'rotate({tilt})')
 path('M0 -0.7 Q5 -1.8 14 -0.8 L15.5 -0.3 L13.8 0.7 L0 0.65 Q-7 1.7 -14 0.8 L-15.5 0.25 L-14 -0.65 Z','#273f50')
 path('M11.9 -1 L14.4 -0.7 L15.3 -0.25 L13.6 0.6 L12.4 0.6 Z M-11.9 1 L-14.4 0.7 L-15.3 0.25 L-13.6 -0.6 L-12.4 -0.6 Z','#df7834')
 end()
 rect(-1.4,-.1,2.8,4.5,'#203745',.35)
 rect(-3.55,3.5,7.1,5.5,'#426170',1.3,'#182f40',.6)
 ellipse(0,3.5,3.6,1.15,'#79929e','#1d394b',.5)
 rect(-3.25,5.35,6.5,1.25,'#dbe6e9',.2)
 ellipse(0,0,1.95,1.3,'#132c3b')
 ellipse(-.25,-.35,1.25,.65,'#91aab8')
 end()

def drone():
 group('quadcopter')
 for x in (32,72):
  line([(x,25),(52,32)],'#324956',4.55)
  line([(x,24.5),(52,31.5)],'#91a8b1',2.3)
  rotor(x,20,.84,7 if x==32 else -7)
 # Landing gear
 for sign in (-1,1):
  x=52+sign*12
  line([(x,36),(x+sign*4.6,48),(x+sign*10,48)],'#1c343f',2.2)
  line([(x,36),(x+sign*4.6,47)],'#8098a5',.68)
 # Arms and front motors
 for sign in (-1,1):
  u=52+sign*35
  line([(52+sign*8,32),(u,37.2)],'#293f50',4.4)
  line([(52+sign*8,31.4),(u,36.15)],'#98adb8',2.0)
  line([(52+sign*27,35.1),(52+sign*27.6,38.1)],'#cf5d29',2.2)
  rotor(u,30.35,1,7.5 if sign<0 else -7.5)
 # Body, compute module, and camera gimbal
 path('M39 29 L44 25.5 L60 25.5 L65 29 L67 34 L62 39 L42 39 L37 34 Z','#263e50','#142e41',.73)
 path('M39 28.8 L44 25.1 L60 25.1 L65.1 28.8 L60.4 34 H43.6Z','#b8cbd3','#244052',.6)
 path('M39 28.8 L45 25.1 L59 25.1 L65 28.8 L61 30 L43 30 Z','#f5f8fa')
 path('M44 25.3 L47 23 H57 L60 25.3 Z','#647e8c','#304857',.45)
 rect(45,31.9,14,6.6,blue,.8,'#e2eff1',.55)
 for n in range(5):rect(47+n*2.15,33.3,1,3.8,'#a1c5d7',.3)
 for x in (40.5,63.5):
  dot(x,33.1,1.3,'#132833')
  dot(x,33.1,.72,'#dbe8ed')
 rect(46.1,39.1,11.8,4.5,'#4d6878',.8)
 rect(46.8,40.9,10.4,7.8,'#293f50',1.2,'#0d2434',.55)
 dot(52,45.4,4.25,'#0e2332')
 dot(52,45.4,3.5,'#91aab5')
 dot(52,45.4,2.8,'url(#glass)')
 dot(51.3,44.7,.94,'#edf5fc')
 end()

def car(i,x,y,body,roof,angle):
 group('vehicle'+str(i),f'translate({x} {y}) rotate({angle})')
 rect(-8.1,-3.45,17.8,8.5,'#455967',2.4)
 rect(-8.8,-4.2,17.6,8.4,body,2.2,'#182f3a',.3)
 rect(-5.4,-3.82,10.9,7.64,'#172d3b',1.6)
 path('M3 -3.1 L4.6 -2.65 L4.95 2.6 L3 3.1Z M-4.95 -2.45 L-3.6 -3 L-3.6 3 L-4.95 2.45Z','#627f8a')
 rect(-3.5,-3.22,6.1,6.44,roof,1.0)
 for k in [-2.7,2.7]:
  rect(7.35,k-.68,.9,1.36,'#f7f8d5',.25)
  rect(-8.55,k-.65,.84,1.3,'#c14623',.25)
 end()

def overhead():
 group('aerial-view')
 add('<defs><clipPath id="frame"><rect x="3" y="60" width="98" height="43" rx="1.1"/></clipPath></defs>')
 add('<g clip-path="url(#frame)">')
 rect(3,60,98,43,'#cddbc9')
 group('highway','rotate(-12 52 82)')
 for y in (59,105):line([(-12,y),(125,y)],'#b5cbb7',8)
 rect(-12,63,140,38,'#b3bdb9')
 rect(-12,65.2,140,33.5,'#7e8c94')
 for y in (67.45,96.55):line([(-12,y),(125,y)],'#f5f5ed',.78)
 line([(-12,82),(125,82)],'#f6f6f3',.96,'6.8,5')
 for i,(x,y) in enumerate([(27,74.9),(78,89.15)]):
  car(i,x,y,('#f9f8f0',blue)[i],('#ffffff','#5894b1')[i],(180,0)[i])
 for i,(x,y,r) in enumerate([(1,56,5),(11,58,4.6),(22,56,3.7),(32,55,4.6),(61,107,4.8),(72,109,4.2),(84,107,4.3),(92,110,5.8),(104,106,3.7)]):
  dot(x+1,y+1,.97*r,'#8fa895')
  dot(x,y,r,'#678e75')
  dot(x-1,y-1,r*.71,'#86a891')
 end()
 for x,y in ((26.1,80.2),(78.9,83.55)):
  rect(x-11.6,y-7.5,23.2,15,'none',0,'white',2.08)
  rect(x-11.6,y-7.5,23.2,15,'none',0,'#b34c17',1.1)
 end()
 rect(3,60,98,43,'none',1.1,'#7994a0',.56)
 end()
def art():
 group('drone-survey')
 poly([(52,46),(3,60),(101,60)],'#e1eff5')
 for x in (3,101):line([(52,46),(x,60)],'#7c9eb0',.52,'1.8,1.4')
 drone();overhead()
 # Horizontal leaders connect callouts to the processor and detector output.
 line([(58.1,35.1),(76.1,44.6),(98.6,44.6),(106.5,35.8)],dim,.64)
 dot(58.1,35.1,1.12,'white')
 dot(58.1,35.1,.72,blue)
 line([(90.6,83.55),(106.5,83.55)],'#ffffff',1.7)
 line([(90.6,83.55),(106.5,83.55)],dim,.67)
 dot(90.6,83.55,1.17,copper)
 # The camera is the lower sensor on the gimbal.
 line([(56.1,46.8),(68.5,54.7),(106.5,54.7)],dim,.61)
 dot(56.1,46.8,.89,blue)
 for y,t in [(32.3,'Onboard'),(41.9,'processor'),(57.6,'Camera'),(81,'Vehicle'),(90.5,'detections')]:
  txt(109,y,t,8.5,False,ink)
 end()

def mathlabel(x,y,parts,size=8.5,color=ink,anchor='middle'):
    """Italic variables with upright quantities and labels, kept as SVG text."""
    add(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Liberation Sans" font-size="{size}" fill="{color}">')
    for s in parts:
        s = s.replace(" ", "\u00a0")
        if s.startswith('$'):
            add(f'<tspan font-style="italic">{html.escape(s[1:])}</tspan>')
        else:
            add(f'<tspan>{html.escape(s)}</tspan>')
    add('</text>')

def frame_period():
    """Schematic power profile. Horizontal and vertical scales are illustrative."""
    group('frame-period')
    left,finish,right = 191,255,332
    top,level,zero = 32,60,82
    # Every future implementation with the same idle power pays this baseline.
    rect(left,level,right-left,zero-level,'#dce9ee')
    rect(left,top,finish-left,level-top,blue)
    line([(left,top),(finish,top),(finish,level),(right,level)],ink,.87)
    line([(left,level),(finish,level)],'#fff',.67)
    line([(right,level),(right,zero)],'#a1b9c7',.55)
    line([(left,21),(left,zero),(336,zero)],ink,.71)
    poly([(left-1.7,22),(left+1.7,22),(left,17.7)],ink)
    poly([(335,zero-1.7),(335,zero+1.7),(339,zero)],ink)
    group('power-axis','translate(181.5,52) rotate(-90)')
    center(0,0,'Power',8.6,ink)
    end()
    center((left+finish)/2,26.2,'Processing',8.7,ink,True)
    center((right+finish)/2,26.2,'Waiting',8.7,ink,True)
    center((left+finish)/2,43.7,'Energy',8.6,'white')
    mathlabel((left+finish)/2,53.8,['above idle  ', '$A'],8.6,'white')
    mathlabel((finish+right)/2,55.5,['Idle power  ', '$P'],8.5,dim)
    mathlabel((left+right)/2,74.3,['Lower bound  ', '$P', ' × ', '$L'],8.7)
    for x in (left,right):
        line([(x,zero),(x,96.7)],dim,.6)
    # Show the interval between successive frames rather than a run length.
    y=93
    line([(left+2,y),(left+25,y)],dim,.6)
    line([(right-25,y),(right-2,y)],dim,.6)
    poly([(left+.3,y),(left+4.1,y-1.45),(left+4.1,y+1.45)],dim)
    poly([(right-.3,y),(right-4.1,y-1.45),(right-4.1,y+1.45)],dim)
    mathlabel((left+right)/2,96.1,['Frame period  ', '$L', ' = ', '$d', '/', '$v'],8.7)
    end()

def budget_plot():
    group('periodic')
    folder=Path(__file__).resolve().parents[1]/'edge_ai_v16/output'
    def read(name):
        with (folder/name).open() as f:
            return list(csv.DictReader(f))
    bounds={(v['study'],int(v['fps'])):v for v in read('bounds.csv')}
    savings={(v['study'],int(v['fps'])):v for v in read('thresholds.csv') if v['quantity']=='saving_pct'}
    x=lambda pct:378.5+9.75*pct
    def point(xp,y,measured):
        if measured:dot(xp,y,2.2,blue)
        else:rect(xp-1.78,y-1.78,3.56,3.56,'white',0,ink,1.05)
    point(357,19.8,True);txt(363,22.5,'FP16 saving',8.1)
    point(426,19.8,False);txt(432,22.5,'Upper bound',8.1)
    for y in [46.2,67.3]:line([(353,y),(512,y)],rule,.4)
    for tick in [0,5,10]:
        line([(x(tick),27),(x(tick),88)],copper if tick==5 else rule,.84 if tick==5 else .48,'2,1.55' if tick==5 else '')
        center(x(tick),101,('5% target' if tick==5 else str(tick)+'%'),8,copper if tick==5 else dim,tick==5)
    for i,key in enumerate([('T5',1),('T6',4),('T6',5)]):
        yc=35.6+21.1*i
        txt(373,yc+2.6,str(key[1])+' fps',7.95,True,ink,'end')
        for j,(items,col) in enumerate([(savings,'mean'),(bounds,'ceiling_pct')]):
            row=items[key]; m,l,h=[float(row[z]) for z in (col,'lo','hi')]
            y=yc+(-4.3 if j==0 else 4.3)
            c=blue if j==0 else ink
            line([(x(l),y),(x(h),y)],c,1.1)
            for t in (l,h):line([(x(t),y-2),(x(t),y+2)],c,.8)
            point(x(m),y,j==0)
            txt(512,y+2.6,f'{m:.2f}%',7.9,j==0,c,'end')
    end()

def draw():
    rect(0,0,514,106,'white')
    add('<defs><radialGradient id="glass"><stop offset="0" stop-color="#537a9d"/><stop offset=".69" stop-color="#235575"/><stop offset="1" stop-color="#0c2437"/></radialGradient></defs>')
    for x in [164,343]:
        line([(x,1),(x,104)],rule,.55)
    for x,t in [(1,'(a)  Drone survey'),(174,'(b)  Power between frames'),(354,'(c)  Savings per frame')]:
        txt(x,10,t,9.7,True,ink)
    art()
    frame_period()
    budget_plot()
    svg('energy_budget',514,106)

if __name__=='__main__':
    draw()
    if shutil.which("inkscape"):
        subprocess.run(["inkscape", str(out/"energy_budget.svg"), "--export-type=pdf",
                        "--export-filename=" + str(out/"energy_budget.pdf")], check=True)
    else:
        print("Inkscape unavailable. Figure 1 saved as SVG only.")
