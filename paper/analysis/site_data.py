"""Writes docs/data.js: the grids and runs that the website animates. Tokens are written as letters, 'a' + token."""
import json; from measure import *
enc=lambda g:''.join(chr(97+int(v)) for v in np.asarray(g).reshape(-1))
def film(fr): return [[enc(f[c]) for c in range(4)] for f in fr]
a=analyse(load('show211')[0]['genome']); ex=load('example')
S=sorted((r for r in load('default') if r['solved']),key=lambda r:r['seed'])
def start(g): g=np.array(g).reshape(N,N).copy(); g[2,6]=g[2,17]=0; return enc(g)      # input places without a value
from backend.neural.perceptron_solution import check, cases_of as net_cases
P=load('perceptron_example'); netfilm=lambda k:film([net_cases(f,N) for f in check(P[k]['runs'][0]['solution'],4)[0].history])
from backend.neural import painter as Q; from backend.neural.painter_solution import check as paint_check
B=load('painter'); BR=B['shown']; W=next(r for r in B['runs'] if r['seed']==BR[0]['seed']); names=[str(r['seed']) if len({q['seed'] for q in BR})>1 else 'abcd'[i] for i,r in enumerate(BR)]; log=[(e,f[Q.FORMED],100*t[4]/t.sum()) for e,f,t in W['log']]; log={e:v for e,*v in log}
painted={f"painted{s}":film([net_cases(f,N) for f in paint_check(*r['solution'],examine=False)[0].history]) for s,r in zip(names,BR)}
D=dict(n=N,**painted,paint=dict(first=[dict(e=e,c=c,g=start(g)) for e,c,g in B['first']],runs=[dict(s=s,e=r['episodes'],g=start(r['solution'][0])) for s,r in zip(names,BR)],
        way=[dict(e=e,c=c,g=start(g),n=round(float(log[e][0]),2),x=round(float(log[e][1]),1)) for e,g,_,c in W['way']]),
    strict=netfilm('strict'),relaxed=netfilm('relaxed'),
    net={k:dict(first=[dict(e=e,c=c,g=start(g)) for e,c,g in v['first']],runs=[dict(s=r['seed'],e=r['episodes'],g=start(r['solution'][0])) for r in v['runs']]) for k,v in P.items()},
    evolved=film(a['fr']),learned=film([cases_of(f,N) for f in ex['frames']]),
    first=[dict(e=e,c=c,g=start(g)) for e,c,g in ex['first']],
    log=[dict(e=int(e),t=[int(x) for x in t],c=int(c),g=start(g)) for e,t,c,g in ex['log']],
    gallery=[dict(s=r['seed'],k=classify(q)['kind'],g=start(q['grid'])) for r in S for q in [analyse(r['genome'])]])
open(os.path.join(ROOT,'docs','data.js'),'w').write('const DATA='+json.dumps(D,separators=(',',':'))+';\n'); print(len(D['evolved']),len(D['learned']),len(D['log']),len(D['gallery']))
