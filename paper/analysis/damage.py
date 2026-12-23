"""single-pixel / whole-neuron deletions, then re-evolution from the damaged genome"""
import sys,pickle; from multiprocessing import Pool; from measure import *
def cc(g,genes):
    oy,ox=np.argwhere(g==E.OUT)[0]; k=0
    for c in range(4):
        r=E.simulate(g,genes,N,E.CASE_A[c],E.CASE_B[c],72); k+=bool(E._right(r[0],N,c,oy,ox,r[2]))
    return k
def f(r):
    g,genes=E.split(r['genome'],N); g=g.copy(); genes=genes.copy()
    ax=np.full((N,N),-1)
    for y,x in np.argwhere(g==E.SYN):
        h=g.copy(); h[y,x]=1; ax[y,x]=cc(h,genes)
    lab,n=E.components(g,N); body=[]
    for i in range(1,n+1): body.append(cc(np.where(lab==i,1,g).astype(np.int8),genes))
    # added single axon pixel (every EMPTY pixel next to an axon)
    add=np.full((N,N),-1)
    for y in range(1,N-1):
        for x in range(1,N-1):
            if g[y,x]==1 and (g[y-1:y+2,x-1:x+2]==E.SYN).any(): 
                h=g.copy(); h[y,x]=E.SYN; add[y,x]=cc(h,genes)
    # single rule deletions
    rd=[]
    for q in range(E.RULES):
        if genes[q,0]:
            z=genes.copy(); z[q:-1]=genes[q+1:]; z[-1]=0; rd.append(cc(g,z))
    # recovery: erase one necessary neuron, or a fatal axon pixel and its axon-neighbours
    rng=np.random.default_rng(r['seed']); rec=[]
    for kind in ('neuron','axon'):
        for rep in range(3):
            h=g.copy()
            if kind=='neuron':
                nec=[i+1 for i,b in enumerate(body) if b<4]; i=nec[rng.integers(len(nec))]; h[lab==i]=1
            else:
                fat=np.argwhere((ax>=0)&(ax<4)); y,x=fat[rng.integers(len(fat))]; s=h[y-1:y+2,x-1:x+2]; s[s==E.SYN]=1
            gen=r['genome'].copy(); gen[:N*N]=h.reshape(-1); start=cc(h,genes)
            E.seed_rng(int(r['seed'])*10+rep); ar=E.new_archive(N); fit,key,_,_=E.evaluate(gen,N,2); E._insert(*ar,gen,fit,key)
            best=gen.copy(); st=np.array([-9.,0,0]); ev=0; first4=None
            while ev<160000:
                E.evolve_chunk(*ar,best,st,N,4,2,200,.6); ev+=200
                if st[1]==4 and first4 is None: first4=ev
                if st[1]==4 and st[2]>=2: break
            rec.append((kind,start,first4,ev if st[1]==4 and st[2]>=2 else None))
    return dict(seed=r['seed'],ax=ax,body=body,add=add,rd=rd,rec=rec)
if __name__=='__main__':
    s=[r for r in load('default')+load('show211') if r['solved']]
    with Pool(4) as p: out=p.map(f,s,chunksize=1)
    save(out,'damage'); print('dmg',len(out))
