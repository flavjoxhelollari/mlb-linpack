import math as m, random, re, html
from pathlib import Path
random.seed(320)
out=Path(__file__).resolve().parent/'output'
out.mkdir(exist_ok=True)
ink='#172937'
navy='#18547b'
red='#aa4a21'
grey='#536575'
g=[]
def add(x):g.append(x)
def poly(points,fill,stroke='none',sw=.15,op=1):
 s=' '.join('%.3f,%.3f'%xy for xy in points)
 add(f'<polygon points="{s}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" opacity="{op}"/>')
def line(ps,c=ink,sw=.15,ds='',op=1):
 s=' '.join('%.3f,%.3f'%xy for xy in ps)
 add(f'<polyline points="{s}" fill="none" stroke="{c}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{ds or "none"}" opacity="{op}"/>')
def rect(x,y,w,h,c,r=0,st='none',sw=.25,d=''):
 add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}" stroke="{st}" stroke-width="{sw}" stroke-dasharray="{d or "none"}"/>')
def txt(x,y,label,size=8.6,bold=False,c=ink,a='start',font='Liberation Sans'):
 add(f'<text x="{x}" y="{y}" text-anchor="{a}" font-family="{font}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}">{html.escape(str(label))}</text>')
def dot(x,y,r,c):add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
def group(name,transform=''):
 add(f'<g id="{name}" transform="{transform}">')
def end():add('</g>')
def svg(name,w,h):
 defs='''<defs><linearGradient id="metal" x1="0%" x2="95%" y1="10%" y2="80%"><stop offset="0" stop-color="#a7b6c0"/><stop offset="0.48" stop-color="#f5f6ee"/><stop offset="1" stop-color="#b1bec4"/></linearGradient><linearGradient id="die" x1="40%" y1="0%" x2="70%" y2="100%"><stop stop-color="#33404b"/><stop offset="1" stop-color="#171b25"/></linearGradient></defs>'''
 (out/(name+'.svg')).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}pt" height="{h}pt" viewBox="0 0 {w} {h}">'+defs+'\n'.join(g)+'</svg>')
 g.clear()
