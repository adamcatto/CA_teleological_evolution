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
M1=[r for r in load('mh1') if r['solved']]
with Pool() as p: P['mhOnePlace']=sum(classify(x)['kind']=='place' for x in p.map(analyse,[r['genome'] for r in M1]))
# learning from nothing (learning.py)
Q=load('learning'); LR=Q['runs']; assert len(LR)==64; LS=[r for r in LR if r['solved']]; m=len(LS); P['lSolved']=m; P['lN']=64; P['lCI']=f"{100*wilson(m,64)[0]:.0f}--{100*wilson(m,64)[1]:.0f}\\%"
ep=[r['episodes'] for r in LS]; P['lEpMin'],P['lEpMax'],P['lEpMed']=(f"{round(v,-3):,.0f}" for v in (min(ep),max(ep),float(np.median(ep)))); P['lSec']=round(np.mean([r['sec'] for r in LR]))
P['lEx']=f"{load('example')['episodes']:,}"
with Pool() as p: LA=p.map(analyse,[r['genome'] for r in LS]); LC=Counter(classify(a)['kind'] for a in LA)
assert all(a['rep'].correct==4 and not a['rep'].problems and all(x['n']==1 for x in a['mer']) for a in LA); print('learned kinds',LC,'codes equal',sum(codes(a)[0]==codes(a)[1] for a in LA))
P['lContent'],P['lPlace']=LC['content'],LC['place']; P['lMixed']=LC['mixed']
nd=Counter(a['rep'].needed for a in LA); print('learned needed',nd,'drawn',Counter(len(a['rep'].hidden) for a in LA)); P['lOne']=nd[1]; P['lTwo']=sum(v for k,v in nd.items() if k>=2); P['lDrawn']=f"{np.mean([len(a['rep'].hidden) for a in LA]):.1f}"
ax_=np.concatenate([r['ax'] for r in LS]); P['lAxTot']=f"{len(ax_):,}"; P['lAxOK']=w(int((ax_==4).sum())); assert set(ax_)=={0,4}
ch=[(r['seed'],)+q for r in LS for q in r['changed']]; gr=[q for q in ch if q[2]<2]; ru=[q for q in ch if q[2]>=2]
for k,q in (('G',gr),('R',ru)): P['lCh'+k+'N']=f"{len(q):,}"; P['lCh'+k+'OK']=pc(sum(x[3]==4 for x in q),len(q)); P['lCh'+k+'Any']=pc(sum(x[3]>0 for x in q),len(q))
print('changed grid decisions that change the final grid',np.mean([x[4] for x in gr]),'solved among those',np.mean([x[3]==4 for x in gr if x[4]]),'heads',{h:(sum(x[2]==h for x in ch),round(np.mean([x[3]==4 for x in ch if x[2]==h]),3)) for h in range(8) if any(x[2]==h for x in ch)})
pn=[np.mean([x[3]==4 for x in gr if x[0]==r['seed']]) for r in LS]; print('per network',np.percentile(pn,[0,25,50,75,100])); P['lChGLo'],P['lChGHi']=(f"{100*v:.0f}\\%" for v in np.percentile(pn,[25,75]))
sm=[r['sampled'] for r in LS]; print('sampled (solved, genomes, grids) of 500',np.median(sm,axis=0)); P['lSamp']=int(np.median([q[0] for q in sm])); assert all(q[0]==q[2] for q in sm)
fs=[next((e for e,t in r['log'] if t[4]),None) for r in LS]; print('first solution',np.median(fs)); P['lFirst']=f"{round(float(np.median(fs)),-3):,.0f}"
if 'win' in Q:
    P['lWinN']=len(Q['win']); assert not any(r['solved'] for r in Q['win']); W_=sum(r['tally'] for r in Q['win']); print('win',W_); assert W_[4]==1; P['lWinEp']=f"{W_.sum()/1e6:.0f}"
    U=Q['untrained']; print('untrained',U); P['lUnN']=f"{U.sum()/1e6:.1f}"; assert U[4]==0; P['lUnRate']=f"{round(U.sum()/U[1:].sum(),-1):,.0f}"
# the spatial perceptron (perceptron_runs.py)
M=load('perceptron'); MU=M['untrained']; mk={k:[r for r in M['runs'] if r['kind']==k] for k in ('strict','relaxed','relaxed2')}
nx=lambda c:c in ('A xor B','not (A xor B)')
for k,n in (('strict','S'),('relaxed','R'),('relaxed2','Q')):
    q=mk[k]; assert len(q)==20; g=[r for r in q if r['solved']]; P['m'+n]=len(g); P['mCI'+n]='--'.join(f"{100*v:.0f}" for v in wilson(len(g),20))+'\\%'
    e=[r['episodes'] for r in g]; P['mEp'+n]=f"{round(float(np.median(e)),-3):,.0f}" if g else '--'; P['mMin'+n],P['mMax'+n]=(f"{round(v,-3):,.0f}" for v in (min(e),max(e)))
    print(k,len(g),'first',[r['first'] for r in q if not r['solved']],'needed',Counter(sum(h['necessary'] for h in r['neurons']) for r in g),'laws',Counter(r['laws'] for r in g),'pixels',sum(r['pixels'] for r in g).tolist(),'sampled',np.median([r['sampled'] for r in g],axis=0),'steps',min(r['steps'] for r in g),max(r['steps'] for r in g),'rules',min(r['rules'] for r in g),max(r['rules'] for r in g))
    print('   computes',Counter(tuple(sorted(h['computes'] for h in r['neurons'])) for r in g))
    print('   hidden computing XOR',sum(any(nx(h['computes']) for h in r['neurons'][:4]) for r in g),'fails end with 0..4',[r['log'][-1][1].sum(0).tolist() for r in q if not r['solved']])
P['mN']=20; G=[r for r in M['runs'] if r['solved']]; assert all(r['laws'][0]==2 for r in G); P['mAll']=len(G)
P['mAllNeeded']=sum(all(h['necessary'] for h in r['neurons']) for r in G)
px=sum(r['pixels'] for r in G); P['mEr'],P['mErN'],P['mPa'],P['mPaN']=(f"{v:,}" for v in (px[0,1],px[0,0],px[1,1],px[1,0])); P['mErP'],P['mPaP']=pc(px[0,1],px[0,0]),pc(px[1,1],px[1,0])
for k,n in ((True,'S'),(False,'R')): assert MU[k][:,4].sum()==0; print('untrained',k,MU[k].tolist()); P['mUn'+n]=f"{MU[k].sum():,}"; P['mUnX'+n]=int(MU[k][:,4].sum()); P['mUnT'+n]=int(MU[k][:,3].sum()); P['mUnC'+n]=f"{100*MU[k][1].sum()/MU[k].sum():.2f}\\%"
P['mNeg']=sum(all(h['computes'].startswith('not') for h in r['neurons'][:2]) for r in mk['strict']); assert all({h['computes'] for h in r['neurons'][2:4]}=={'A and not B','B and not A'} and all(len(h['excited_by'])==len(h['inhibited_by'])==1 for h in r['neurons'][2:4]) for r in mk['strict'])
RG=[r for r in mk['relaxed'] if r['solved']]; P['mHidX']=w(sum(any(nx(h['computes']) for h in r['neurons'][:4]) for r in RG)); P['mVarR']=len({tuple(sorted(h['computes'] for h in r['neurons'][:4])) for r in RG})
print('nets with A or B and A and B among the hidden (or negated)',sum(any('or' in h['computes'].split() for h in r['neurons'][:4]) and any(h['computes'] in ('A and B','not (A and B)') for h in r['neurons'][:4]) for r in RG))
assert all(r['first'] is None for r in M['runs'] if not r['solved']); assert {r['laws'][1] for r in G}=={48,144,432}
def lawset(r):
    l,used=r['solution'][1],{int(t) for t in r['solution'][2][:5]}; assert l[0]!=l[1]; return tuple(sorted(int(l[2+t]) for t in used))+tuple(int(v) for v in l[-2:])
print('law sets',Counter(map(lawset,G))); same=lambda q:set(q[:-2])=={1} and q[-2:]==(0,1); P['mLawSame']=sum(same(lawset(r)) for r in G); assert [lawset(r) for r in G if not same(lawset(r))]==[(0,1,0)]; assert len({r['solution'][0].tobytes() for r in G})==len(G)
P['mSamp']=int(np.median([r['sampled'][0] for r in G])); print('repeated grids',sum(r['sampled'][0]!=r['sampled'][1] for r in G))
# the network that paints whole grids (painter_runs.py)
B=load('painter'); BR=[r for r in B['runs'] if r['seed'] in range(40,44)]; assert len(BR)==4; g,=[r for r in BR if r['solved']]; P['qN']=w(4); P['qCI']='--'.join(f"{100*v:.0f}" for v in wilson(1,4))+'\\%'
P['qSeed']=g['seed']; P['qEp']=f"{round(g['episodes'],-3):,}"; P['qRight']=g['right']; P['qDiff']=g['different']; P['qRun']=g['checked'][1]; P['qLeft']=w(g['checked'][1]-g['checked'][0]); assert P['qRun']==100
assert all(sum(h['necessary'] for h in q)==5 and len(q)==6 for _,q in g['reports']); P['qSame']=sum(sorted(h['computes'] for h in q)==sorted(['A','A','A or B','A and not B','B and not A','A xor B']) for _,q in g['reports'])
for r in BR:
    if not r['solved']: from backend.neural import painter as Q; f,t=r['log'][-1][1:]; print('painter',r['seed'],r['episodes'],'right',t.tolist(),'best',f[Q.BEST],'pair',f[Q.PAIR],'join',f[Q.JOIN]); assert t[3]>.9*t.sum() or r['seed']==40; assert not any(q[4] for _,_,q in r['log'])
# the same network untrained (painter_untrained.py)
U=load('painter_untrained')['runs']; UR=sum(r['right'] for r in U); UG=sum(r['grids'] for r in U); assert UR[4]==UR[5]==0 and UG==1_024_000
P['qUnN']=f"{UG:,}"; P['qUnX']=int(UR[4]+UR[5]); P['qUnT']=int(UR[3]); P['qUnW']=f"{sum(r['working'] for r in U):,}"; P['qUnO']=f"{sum(r['output'] for r in U):,}"; print('untrained painter',UR.tolist(),P['qUnW'],P['qUnO'])
# what the designer writes and what a universe takes, in bits (economy.py)
E=load('economy'); P['ePhys']=f"{round(E['physics'],-2):,}"; P['eGram']=f"{round(E['assembling']['grammar'],-2):,}"
for case,n in (('assembling','A'),('painting','P')):
    e=E[case]; spec=e['reward']+e['generator']; P['eRew'+n]=f"{round(e['reward'],-2):,}"; P['eGen'+n]=f"{round(e['generator'],-2):,}"; P['eSpec'+n]=f"{round(spec,-2):,}"
    P['eOne'+n]=f"{round(e['alone'],-1):,.0f}"; P['eMany'+n]=f"{e['together']:.0f}"; P['eDist'+n]=f"{e['distinct']:,}"; P['ePix'+n]=f"{e['pixels']:.0f}"; P['eDiff'+n]=f"{e['differ']:.0f}"
    P['eEven'+n]=f"{spec/e['alone']:.0f}"; P['eEvenT'+n]=f"{round(spec/e['together'],-1):,.0f}"
# the specification item by item, and the work of finding a universe
for case,n in (('assembling','A'),('painting','P')):
    e=E[case]; P['eNet'+n]=f"{round(e['network'],-2):,}"; P['eLearn'+n]=f"{round(e['learning'],-2):,}"; P['eBuild'+n]=f"{round(e['building'],-2):,}"; P['eFix'+n]=e['fixed']
M=load('perceptron'); first=lambda k:[r['first'] if r['first'] is not None else np.inf for r in M['runs'] if r['kind']==k]
for k,n in (('strict','S'),('relaxed','R')): P['eFirst'+n]=f"{round(float(np.median(first(k))),-3):,.0f}"; print('first success',k,np.median(first(k)))
P['eChance']=f"{int(UG/3//10000*10000):,}"          # none in UG draws: at 95% the chance is below 3/UG
# what the learner supplies: the chance of connected neurons before learning, and of XOR once they are connected
# (all strict runs, trials up to the batch of the first XOR, so drawn while the network learns)
con=M['untrained'][True]; P['hConn']=f"{round(con.sum()/con[1].sum(),-2):,.0f}"
up=[sum(int(np.asarray(t)[1].sum()) for ep,t,_ in r['log'] if ep<=r['first']) for r in M['runs'] if r['kind']=='strict']
P['hGiven']=f"{round(float(np.mean(up)),-3):,.0f}"; rare=con.sum()/con[1].sum()*np.mean(up); P['hRare']=f"{rare/1e6:.0f}"; P['hInfo']=f"{np.log2(rare):.0f}"
P['hBits']=f"{round(E['assembling']['hints'],-1):,}"; P['hPct']=f"{100*E['assembling']['hints']/(E['assembling']['reward']+E['assembling']['generator']):.0f}\\%"
W=load('designer_work'); assert all(r['right']==4 for r in W if r['solved']); print('designer work',up,rare)
kr=lambda v:f"{round(v,-3):,}"; xor=[r for r in W if r['goal']=='1100' and r['hints']=='both']; easy=[r for r in W if r['goal'] not in ('1100','0011')]; xn=[r for r in W if r['goal']=='0011']
assert len(xor)==3 and len(easy)==8 and len(xn)==1 and all(r['solved'] for r in xor+easy+xn) and not any(r['successes'] for r in W if r['hints']!='both') and sum(r['hints']!='both' for r in W)==9
P['hXorA'],P['hXorB']=kr(min(r['first'] for r in xor)),kr(max(r['first'] for r in xor)); P['hXnor']=kr(xn[0]['first']); P['hEasyA'],P['hEasyB']=kr(min(r['first'] for r in easy)),kr(max(r['first'] for r in easy))
P['eSteps']=f"{E['checking']['steps']:.0f}"; P['eUpd']=f"{round(E['checking']['updates'],-3):,.0f}"
open(os.path.join(PAPER,'numbers.tex'),'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k,v in P.items())+'\n'); print({k:v for k,v in P.items() if k!='ablateRows'})
