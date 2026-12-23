"""
Reinforcement learning from an untrained network, a blank grid and no rules (backend/neural/rl.py): learning runs, runs
rewarded only for all four cases, untrained networks, and what a trained network does when one decision is changed.
"""
import os; os.environ['NUMBA_NUM_THREADS']='1'
import sys; from multiprocessing import get_context; from paths import *
sys.path.insert(0,os.path.join(WORK,'perturb'))                     # backend/ with the patched copy of rl.py
from backend.neural import rl                                       # before measure.py, which puts the original on the path
import time; from measure import *
assert 'greedy < 0' in open(rl.__file__).read()
L=rl.most_decisions(N); G=lambda:np.zeros(N*N+E.RULES*E.GENE,np.int8)
def cc(g,genes):
    if not (g==OUT).any(): return 0
    oy,ox=np.argwhere(g==OUT)[0]; k=0
    for c in range(4):
        r=E.simulate(g,genes,N,E.CASE_A[c],E.CASE_B[c],72); k+=bool(E._right(r[0],N,c,oy,ox,r[2]))
    return k
def learn(seed,reward='cases',episodes=600_000):
    log=[]; t=time.time(); ok,ep,net,gen=rl.train(rl.LearningConfig(seed=seed,reward=reward,max_episodes=episodes),lambda u:log.append((u.episodes,u.tally,u.genome)))
    return dict(seed=seed,solved=bool(ok and log[-1][1][4]>=.95*log[-1][1].sum()),episodes=ep,net=net,genome=gen,log=log,sec=time.time()-t)
def run_(seed):
    r=learn(seed); net=r.pop('net'); r['log']=[q[:2] for q in r['log']]
    if not r['solved']: return r
    buf=rl._part(rl.new_buffer(rl.CHUNKS*L),0); E.seed_rng(seed); g=G()
    # one decision of the greedy episode changed: every decision that had an alternative, 5 random alternatives each
    buf[7][0]=0; rl.play(net,N,4,buf,g,1,False); m=int(buf[7][0]); head=buf[1][:m].copy(); opt=[bin(int(x)).count('1') for x in buf[2][:m]]; ch=[]
    for k in range(m):
        if opt[k]<2: continue
        for _ in range(5):
            buf[7][0]=0; c=rl.play(net,N,4,buf,g,-k-1,False); ch.append((k,int(head[k]),c,bool((g[:N*N]!=r['genome'][:N*N]).any()),bool((g!=r['genome']).any())))
    r['changed']=ch
    # sampled episodes: how many of the solutions differ
    S=[]
    for _ in range(500):
        buf[7][0]=0; c=rl.play(net,N,4,buf,g,0,False); S.append((c,g.tobytes()))
    r['sampled']=(sum(c==4 for c,_ in S),len({b for c,b in S if c==4}),len({b[:N*N] for c,b in S if c==4}))
    # the finished grid with one axon pixel erased
    grid,genes=E.split(r['genome'],N); r['ax']=[]
    for y,x in np.argwhere(grid==E.SYN): h=grid.copy(); h[y,x]=1; r['ax'].append(cc(h,genes))
    return r
def win(seed):
    r=learn(seed,'win',1_000_000); return dict(seed=seed,solved=r['solved'],tally=sum(q[1] for q in r['log']))
def untrained(k):
    net=rl.new_network(N,k); buf=rl.new_buffer(500_000); return sum(rl.play_batch(net,N,4,buf,8000,L,G(),False,1000*k+i) for i in range(20))
def first_episodes(seed=0):
    """Grids of the first four episodes that the untrained network of this seed plays (in the first of the 8 chunks)."""
    s0=np.random.default_rng(seed).integers(1<<24); buf=rl.new_buffer(500_000); out=[]
    for k in range(1,5):
        g=G(); rl.play_batch(rl.new_network(N,seed),N,4,buf,8*k,L,g,False,s0); out.append((k-1,cc(*E.split(g,N)),E.split(g,N)[0].copy()))
    return out
if __name__=='__main__':
    # data/example.pkl.xz is the documented run `python learn.py --seed 0`. Floating point differs between processors, so
    # a repetition can take a few updates more or less; its first batch must be the same.
    assert all(c==d and (g==h).all() for (_,c,g),(_,d,h) in zip(first_episodes(),load('example')['first']))
    with get_context('spawn').Pool(4) as p:                         # numba's threads do not survive a fork
        R=p.map(run_,range(1000,1064),chunksize=1); print('learned',sum(r['solved'] for r in R),'/ 64',flush=True); save(dict(runs=R),'learning')
        U=sum(p.map(untrained,range(25),chunksize=1)); print('untrained',U,flush=True)
        W=p.map(win,range(1000,1020),chunksize=1); print('win only',sum(r['solved'] for r in W),'/ 20',sum(r['tally'] for r in W),flush=True)
    save(dict(runs=R,untrained=U,win=W),'learning')
