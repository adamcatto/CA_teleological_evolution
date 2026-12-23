"""no selection: random grids with random rules"""
import sys; from multiprocessing import Pool; from measure import *
from numba import njit
@njit
def go(seed,n):
    E.seed_rng(seed); h=np.zeros(5,np.int64); merged=0; out=0
    for _ in range(n):
        g=E.random_genome(24,4); grid,genes=E.split(g,24); m=1+E._ri(24)
        for i in range(m): genes[i]=E._random_gene(grid,24)
        f,key,c,need=E.evaluate(g,24,2); h[c]+=1
    return h
if __name__=='__main__':
    n=int(sys.argv[1])
    go(0,10)
    import time; t=time.time()
    with Pool(4) as p: r=sum(p.starmap(go,[(s,n//32) for s in range(1,33)]))
    print('random',n//32*32,r,time.time()-t); save(r,'random')
