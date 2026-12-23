"""Writes docs/data.js: the grids and runs that the website animates. Tokens are written as letters, 'a' + token."""
import json; from measure import *
enc=lambda g:''.join(chr(97+int(v)) for v in np.asarray(g).reshape(-1))
def film(fr): return [[enc(f[c]) for c in range(4)] for f in fr]
a=analyse(load('show211')[0]['genome']); ex=load('example')
S=sorted((r for r in load('default') if r['solved']),key=lambda r:r['seed'])
def start(g): g=np.array(g).reshape(N,N).copy(); g[2,6]=g[2,17]=0; return enc(g)      # input places without a value
from backend.neural.perceptron_solution import check, cases_of as net_cases
P=load('perceptron_example'); netfilm=lambda k:film([net_cases(f,N) for f in check(P[k]['runs'][0]['solution'],4)[0].history])
D=dict(n=N,strict=netfilm('strict'),relaxed=netfilm('relaxed'),
    net={k:dict(first=[dict(e=e,c=c,g=start(g)) for e,c,g in v['first']],runs=[dict(s=r['seed'],e=r['episodes'],g=start(r['solution'][0])) for r in v['runs']]) for k,v in P.items()},
    evolved=film(a['fr']),learned=film([cases_of(f,N) for f in ex['frames']]),
    first=[dict(e=e,c=c,g=start(g)) for e,c,g in ex['first']],
    log=[dict(e=int(e),t=[int(x) for x in t],c=int(c),g=start(g)) for e,t,c,g in ex['log']],
    gallery=[dict(s=r['seed'],k=classify(q)['kind'],g=start(q['grid'])) for r in S for q in [analyse(r['genome'])]])
open(os.path.join(ROOT,'docs','data.js'),'w').write('const DATA='+json.dumps(D,separators=(',',':'))+';\n'); print(len(D['evolved']),len(D['learned']),len(D['log']),len(D['gallery']))
