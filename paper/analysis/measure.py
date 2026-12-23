"""Runs a solution in the reference automaton and measures it: information, merges, events."""
import sys,pickle,lzma,os
from paths import *; sys.path.insert(0,ROOT)
import numpy as np
from collections import Counter,defaultdict
from backend.neural import engine as E
from backend.neural.solution import run,decode,check,cases_of,CASES,PARTICLES,HIDDEN,OUT,AXON,T,F,CARRIERS
N=24
def H(labels):
    c=np.array(list(Counter(labels).values()),float); p=c/c.sum(); return float(-(p*np.log2(p)).sum())
Y=[1,1,0,0]; A=[1,0,1,0]; B=[0,1,1,0]
def I(x,y): return H(x)+H(y)-H(list(zip(x,y)))
def frames(ca): return np.stack([cases_of(f,N) for f in ca.history])   # t,case,y,x
def info(fr):
    out=[]
    for f in fr:
        s=[f[c].tobytes() for c in range(4)]
        loc={}
        for nm,v in (('Y',Y),('A',A),('B',B)):
            m=0
            for y,x in np.argwhere((f!=f[0]).any(0)):
                m=max(m,I([int(f[c,y,x]) for c in range(4)],v))
            loc[nm]=m
        out.append(dict(H=H(s),SY=I(s,Y),SA=I(s,A),SB=I(s,B),lY=loc['Y'],lA=loc['A'],lB=loc['B']))
    return out
def pixmap(fr,v):
    """max over time of I(pixel;v)"""
    M=np.zeros((N,N))
    for f in fr:
        for y,x in np.argwhere((f!=f[0]).any(0)):
            M[y,x]=max(M[y,x],I([int(f[c,y,x]) for c in range(4)],v))
    return M
def events(ca,rules):
    """per case, list of (t, kind name, y,x)"""
    ev=[[] for _ in range(4)]
    for t,st in enumerate(ca.updates):
        for k,row,col,w in st:
            nm=rules[k].name
            if nm!='axon recovers': ev[row//(N+3)].append((t+1,nm,row%(N+3),col))
    return ev
def analyse(genome):
    grid,rules=decode(genome,N); rep=check(grid,rules); ca=run(grid,rules); fr=frames(ca); inf=info(fr); ev=events(ca,rules)
    mer=[]
    for c in range(4):
        m=[e for e in ev[c] if 'merge' in e[1]]; r=[e for e in ev[c] if 'arrives' in e[1]]
        mer.append(dict(n=len(m),t=m[0][0] if m else None,name=m[0][1] if m else None,pos=m[0][2:] if m else None,arr=r[0][0] if r else None,arrtype=r[0][1] if r else None,
             react=[e[:2] for e in ev[c] if 'becomes' in e[1]],wait=sum('waits' in e[1] for e in ev[c])))
    return dict(grid=grid,rules=rules,rep=rep,fr=fr,info=inf,ev=ev,mer=mer)
def load(name):
    return pickle.load(lzma.open(os.path.join(DATA,name+'.pkl.xz'),'rb'))
def save(obj,name):
    os.makedirs(DATA,exist_ok=True); pickle.dump(obj,lzma.open(os.path.join(DATA,name+'.pkl.xz'),'wb'))
def classify(a):
    """is the answer in the token at the merge, or in where/when a uniform merge happens?"""
    m=a['mer']; ot=[x['name'].split('into ')[1].split(' ')[0] for x in m]; pair=[tuple(sorted(x['name'].split(' merge')[0].split(' + '))) for x in m]
    IoY=I(ot,Y); Hp=H(pair); pos=[x['pos'] for x in m]; t=[x['t'] for x in m]
    kind='content' if IoY>.999 else ('place' if IoY<1e-9 else 'mixed')
    return dict(kind=kind,IoY=IoY,Hp=Hp,npair=len(set(pair)),npos=len(set(pos)),Ipos=I(pos,Y),IposT=I(list(zip(pos,ot)),Y),It=I(t,Y),t=t)
