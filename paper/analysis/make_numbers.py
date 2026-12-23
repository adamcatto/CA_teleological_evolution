"""Writes every number quoted in the paper to numbers.tex, and asserts the general statements."""
from figures import *
P={}; pc=lambda k,n:f"{100*k/n:.0f}\\%"
ci=lambda k,n:f"{100*k/n:.0f}\\%, 95\\% interval {100*wilson(k,n)[0]:.0f}--{100*wilson(k,n)[1]:.0f}\\%"
d=load('default'); S=[r for r in d if r['solved']]; n=len(d); ns=len(S); W='zero one two three four five six seven eight nine ten eleven twelve'.split(); w=lambda k:W[k] if k<13 else str(k)
any4=lambda d:sum(any(q[2]==4 for q in r['log']) for r in d)
P['nSolved']=ns; P['pSolved']=ci(ns,n); P['nAnyfour']=any4(d); P['pAnyfour']=pc(any4(d),n); P['nUnsolved']=n-ns
P['nUnsolvedOne']=sum(r['log'][-1][2]==4 for r in d if not r['solved']); assert all(r['log'][-1][2]==3 or r['log'][-1][3]==1 for r in d if not r['solved'])
P['medEvals']=f"{int(np.median([tsolve(r,2) for r in S])):,}"; P['secAtt']=round(np.mean([r['sec'] for r in d]))
m3=load('mh3'); k=sum(r['solved'] for r in m3); assert len(m3)==32; P['nThree']=w(k); P['pThree']=ci(k,32)
R=load('random'); P['rndN']=f"{R.sum():,}"; assert R[3]==R[4]==0; print('random',R)
from multiprocessing import Pool
with Pool() as p: AN=list(zip(S,p.map(analyse,[r['genome'] for r in S]))); CL=[classify(a) for r,a in AN]; K=Counter(c['kind'] for c in CL); assert K['mixed']==0
P['nContent']=K['content']; P['nPlace']=K['place']; P['pContent']=pc(K['content'],ns); P['pPlace']=pc(K['place'],ns)
pl=[(a,c) for (r,a),c in zip(AN,CL) if c['kind']=='place']; co=[(a,c) for (r,a),c in zip(AN,CL) if c['kind']=='content']
P['nPlacePos']=sum(c['Ipos']>.999 for a,c in pl); assert all(c['Ipos']>.999 or c['It']>.999 for a,c in pl) and all(c['npair']==1 for a,c in pl)
out=lambda a:[m['name'].split('into ')[1].split(' ')[0] for m in a['mer']]
assert all(len(set(out(a)))==1 for a,c in pl); print('content out types',Counter(len(set(out(a))) for a,c in co))
emit=lambda a:len({x.name for x in a['rules'] if 'leaves as' in x.name}); print('emission codes differ, content',Counter(emit(a) for a,c in co),'place',Counter(emit(a) for a,c in pl))
re=lambda a:any(m['react'] for m in a['mer']); 
print('place: react before merge',sum(any(t<m['t'] for m in a['mer'] for t,_ in m['react']) for a,c in pl),[ (r['seed']) for (r,a),c in zip(AN,CL) if c['kind']=='place' and not re(a)])
print('reacting content',sum(re(a) for a,c in co))
def codes(a):
    k={}
    for x in a['rules']:
        if 'leaves as' in x.name: k.setdefault(x.name.split()[0],set()).add(x.name.split()[-1])
    return k['TRUE'],k['FALSE']
assert sum(bool(set.intersection(*codes(a))) for a,c in co)==1; assert Counter(codes(a)[0]==codes(a)[1] for a,c in pl)=={False:9,True:5}
assert all(codes(a)[0]==codes(a)[1] or any(t<m['t'] for m in a['mer'] for t,_ in m['react']) for a,c in pl)
fst=lambda a:next(k for k,x in enumerate(a['info']) if x['lY']>.999); mm=lambda a:min(m['t'] for m in a['mer'])
P['nBefore']=w(sum(fst(a)<mm(a) for a,c in pl)); assert all(fst(a)>=mm(a) for a,c in co); print('content at first merge',sum(fst(a)==mm(a) for a,c in co))
P['nLate']=sum(next(k for k,x in enumerate(a['info']) if x['H']<1.001)==len(a['info'])-1 for r,a in AN)
for r,a in AN:
    assert a['rep'].correct==4 and not a['rep'].problems and all(m['n']==1 for m in a['mer']) and abs(a['info'][-1]['H']-1)<1e-9 and all(abs(i['SY']-1)<1e-9 for i in a['info'])
print('needed by reference',Counter(a['rep'].needed for r,a in AN))
def rng(k,v,med=True): P[k+'Min'],P[k+'Max'],P[k+'Med']=min(v),max(v),int(np.median(v))
rng('ax',[int((a['grid']==AXON).sum()) for r,a in AN]); rng('gene',[int((E.split(r['genome'],N)[1][:,0]!=0).sum()) for r,a in AN]); rng('st',[a['rep'].steps for r,a in AN])
rows=[]; 
for l,nm in (('default','Full search'),('nostones','Without stepping-stone rewards'),('noarchive','Without the diversity archive'),('blindrules','With blind rule proposals only'),('mh1','Requesting one necessary neuron')):
    q=[r for r in load(l) if r['seed']<1040]; assert len(q)==40,(l,len(q)); a=sum(any(z[2]==4 and z[3]>=2 for z in r['log']) for r in q); b=any4(q)
    if l=='mh1': a=sum(E.evaluate(r['genome'],N,1)[3]>=2 for r in q if r['solved']); P['mhOneSolved']=sum(r['solved'] for r in q); P['mhOneTwo']=w(a)
    rows.append(f"{nm}&{a} ({100*a/40:.0f}\\%)&{b} ({100*b/40:.0f}\\%)\\\\"); print(l,a,b,ci(a,40))
P['ablateRows']='\n'.join(rows)
D=[x for x in load('damage') if x['seed']!=211]; assert len(D)==ns
A=np.concatenate([x['ax'][x['ax']>=0] for x in D]); P['nAxTot']=f"{len(A):,}"; P['pAxOK']=pc((A==4).sum(),len(A)); P['pAxZero']=pc((A==0).sum(),len(A)); rd=np.concatenate([x['rd'] for x in D]); assert len(rd)==363 and (rd==4).sum()==1; print('ax hist',np.bincount(A),'rules',np.bincount(rd))
for k,t in (('axon','recAx'),('neuron','recNe')):
    q=[z for x in D for z in x['rec'] if z[0]==k]; v=[z[3] if z[3] else 1e9 for z in q]; P[t+'OK']=sum(z[3] is not None for z in q); P[t+'N']=len(q); P[t+'Med']=f"{int(np.median(v)):,}"; print(k,sorted(v)[:5],np.percentile(v,[25,50,75,90]),Counter(z[1] for z in q))
v=[tsolve(r,2) or 1e9 for r in d]; P['scrMed']=f"{int(np.median(v)):,}"
open(os.path.join(PAPER,'numbers.tex'),'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k,v in P.items())+'\n'); print({k:v for k,v in P.items() if k!='ablateRows'})
