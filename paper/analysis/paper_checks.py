"""
Two counts that the focused paper states (Sections 4.3 and 4.4):

  python paper/analysis/paper_checks.py wirings    # every strict-layer wiring and law setting that solves XOR, by the
                                                   # number of different responses of its four hidden neurons
  python paper/analysis/paper_checks.py erasures   # which kind of pixel can be erased from a solution (43 solutions)
"""
import collections, itertools, os, sys
def wirings():
    # cases (A,B); a neuron: signs for its two sources in {0,1,-1}, not both 0, threshold 0..2
    NEUR=[(s,t) for s in itertools.product((0,1,-1),repeat=2) if s!=(0,0) for t in range(3)]
    def fire(n,x,y):
        (s1,s2),t=n
        if (s1==-1 and x) or (s2==-1 and y): return 0
        return int((s1==1 and x)+(s2==1 and y)>=t)
    def resp(n,u,v): return tuple(fire(n,u[i],v[i]) for i in range(4))
    A=(1,0,1,0); B=(0,1,1,0); XOR=(1,1,0,0)           # truth values per case
    canon=lambda r:min(r,tuple(1-v for v in r))
    def name(r):
        T={A:'A',B:'B',tuple(1-v for v in A):'~A',tuple(1-v for v in B):'~B'}
        T.update({(0,0,1,0):'AND',(1,1,1,0):'OR',(1,0,0,0):'A~B',(0,1,0,0):'B~A',XOR:'XOR',(0,0,0,1):'NOR',(1,1,0,1):'NAND'})
        return T.get(r,''.join(map(str,r)))
    count=collections.Counter(); kinds=collections.Counter()
    for lT,lF in itertools.product((0,1),repeat=2):
        ex=lambda truth:tuple(lT if v else lF for v in truth)
        a,b=ex(A),ex(B)
        memo={}
        for n1,n2 in itertools.product(NEUR,repeat=2):
            h1,h2=resp(n1,a,b),resp(n2,a,b)
            for n3,n4 in itertools.product(NEUR,repeat=2):
                if not (n3[0][0] or n4[0][0]) or not (n3[0][1] or n4[0][1]): continue
                h3,h4=resp(n3,h1,h2),resp(n4,h1,h2)
                if (h3,h4) not in memo:
                    sols=[]
                    for o in NEUR:
                        if not (o[0][0] and o[0][1]): continue
                        z=resp(o,h3,h4)
                        for wp,wm in itertools.product((0,1),repeat=2):
                            if tuple(wp if v else wm for v in z)==XOR: sols.append((o,wp,wm))
                    memo[(h3,h4)]=len(sols)
                k=memo[(h3,h4)]
                if not k: continue
                hs=[h1,h2,h3,h4]
                # as functions of the truth values: what each hidden neuron reports, excited or quiet
                d=len({canon(r) for r in hs if len(set(r))>1})
                count[d]+=k
                if d==4:
                    l1=tuple(sorted(name(canon(r)) for r in (h1,h2))); l2=tuple(sorted(name(canon(r)) for r in (h3,h4)))
                    kinds[(l1,l2)]+=k
    print(sorted(count.items()), sum(count.values()))
    for k,v in kinds.most_common(): print(k,v)


def erasures():
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    from figures import load
    from backend.neural import perceptron as P
    from backend.neural.engine import seed_cells
    from perceptron_tuning import solves
    tried, survived = collections.Counter(), collections.Counter()
    for run in load('perceptron')['runs']:
        if not run['solved']:
            continue
        grid, laws = run['solution'][0], run['solution'][1]
        n = len(grid)
        oy, ox = np.argwhere(grid == P.OUT)[0]
        row, ca, cb = seed_cells(n)
        trial = grid.copy()
        names = {P.AXON: 'axon', P.EXC: 'exciting synapse', P.INH: 'inhibiting synapse', P.NUCLEUS: 'nucleus', P.HILL: 'hillock'}
        for y in range(1, n - 1):
            for x in range(1, n - 1):
                t = grid[y, x]
                if t in (P.EMPTY, P.OUT, P.INPUT) or (y == row and x in (ca, cb)):
                    continue
                kind = 'body' if P.BODY <= t < P.BODY + P.TYPES else names[int(t)]
                trial[y, x] = P.EMPTY
                tried[kind] += 1
                survived[kind] += solves(trial, laws, n, oy, ox)
                trial[y, x] = t
    for kind in tried:
        print(f'{kind}: XOR survives {survived[kind]} of {tried[kind]} erasures')


if __name__ == '__main__':
    {'wirings': wirings, 'erasures': erasures}[sys.argv[1] if len(sys.argv) > 1 else 'wirings']()
