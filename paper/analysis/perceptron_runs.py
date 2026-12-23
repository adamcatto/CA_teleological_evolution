"""
The spatial perceptron (backend/neural/perceptron.py), with relaxed and with strict layers (2, 2): learning runs with
consecutive seeds, what their solutions tolerate, and untrained networks. About 40 minutes on 4 cores.
"""
import os; os.environ['NUMBA_NUM_THREADS']='1'
import sys,time,lzma,pickle; from multiprocessing import get_context; from paths import *
sys.path.insert(0,ROOT)
import numpy as np
from backend.neural import perceptron as P
from backend.neural.perceptron_solution import check
from perceptron_tuning import pixels,solves,law_sets,tally_untrained
from backend.neural.solution import cases_of
SEEDS=range(1000,1020); N=24
# the relaxed net with its own reward weights and with those of the strict one, so that the layers are compared fairly
KINDS=dict(relaxed=lambda s:P.PerceptronConfig(seed=s),relaxed2=lambda s:P.PerceptronConfig(seed=s,anatomy=.5,variety=.3,three=.1),strict=lambda s:P.strict_config(seed=s))
def run_(job):
    kind,seed=job; cfg=KINDS[kind](seed); log=[]; t=time.time()
    ok,ep,net,sol=P.train(cfg,lambda u:log.append((u.episodes,u.tally,u.share)))
    r=dict(kind=kind,seed=seed,solved=False,episodes=ep,sec=time.time()-t,log=log,first=next((e for e,q,_ in log if q[:,4].sum()),None))
    if not ok: return r
    ca,rules,rep=check(sol,4); grid,laws,types,wires=sol; oy,ox=np.argwhere(grid==P.OUT)[0]; L=list(law_sets({int(t) for t in types[:5]}))
    r.update(solved=rep.correct==4 and not rep.problems,solution=sol,neurons=rep.hidden,steps=rep.steps,rules=len(rules),
             pixels=pixels(grid,laws,N),laws=(sum(solves(grid,l,N,oy,ox) for l in L),len(L)))
    # 500 sampled episodes of the trained network: how many meet the end, and different grids among those
    buf=P.part(P.new_buffer(8*4000,P.ACTIVE),0); S=set(); k=0; P.seed_rng(seed)
    for _ in range(500):
        buf[7][0]=0; o=P.blank(N); c,share=P.play(net,N,4,cfg.level,P.head_sizes(N),buf,*o,False,.2,.5,.25)
        if c==4 and share>.999: k+=1; S.add(o[0].tobytes())
    r['sampled']=(k,len(S)); return r
def untrained(job): return job[0],tally_untrained(job[1],50*1024,(2,2) if job[0] else ())
def save(o,name): pickle.dump(o,lzma.open(os.path.join(DATA,name+'.pkl.xz'),'wb'))
if __name__=='__main__':
    t0=time.time()
    with get_context('spawn').Pool(4) as p:
        R=[]
        for r in p.imap_unordered(run_,[(k,s) for s in SEEDS for k in KINDS],chunksize=1):
            R.append(r); print(f"{time.time()-t0:5.0f}s",r['kind'],r['seed'],r['solved'],r['episodes'],r['first'],r.get('laws'),[n['necessary'] for n in r.get('neurons',[])],flush=True)
            save(dict(runs=sorted(R,key=lambda r:(r['kind'],r['seed']))),'perceptron')
        U={s:np.zeros((2,5),int) for s in (False,True)}
        for s,t in p.imap_unordered(untrained,[(s,100+k) for k in range(20) for s in (False,True)]): U[s]+=t
    save(dict(runs=sorted(R,key=lambda r:(r['kind'],r['seed'])),untrained=U),'perceptron'); print(U)
