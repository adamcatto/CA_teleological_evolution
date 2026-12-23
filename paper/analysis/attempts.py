"""Runs attempts: variant label first_seed count min_hidden evals polish [processes]"""
import sys,pickle,time,os
from paths import *
from multiprocessing import Pool
v,label=sys.argv[1:3]; s0,cnt,mh,ev,pol=map(int,sys.argv[3:8]); procs=int(sys.argv[8]) if len(sys.argv)>8 else 4
sys.path.insert(0,os.path.join(WORK,v))
from backend.neural.search import EvolutionConfig,run_attempt
def f(seed):
    cfg=EvolutionConfig(workers=1,min_hidden=mh,attempt_evals=ev,polish_evals=pol)
    log=[]; t=time.time(); r=run_attempt(seed,cfg,lambda p:log.append((p.evals,p.fitness,p.correct,p.needed,p.genome)))
    return dict(seed=seed,solved=r.solved,evals=r.evals,fitness=r.fitness,genome=r.genome,log=log,sec=time.time()-t)
if __name__=='__main__':
    out=[]
    with Pool(procs) as p:
        for r in p.imap_unordered(f,range(s0,s0+cnt),chunksize=1):
            out.append(r)
        pickle.dump(out,__import__('lzma').open(os.path.join(DATA,label+'.pkl.xz'),'wb'))
    print(label,sum(r['solved'] for r in out),'/',cnt,'sec/attempt',sum(r['sec'] for r in out)/cnt,flush=True)
