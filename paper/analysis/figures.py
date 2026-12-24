import sys; from measure import *
import matplotlib; matplotlib.use('pdf')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch,FancyBboxPatch
from matplotlib.collections import PatchCollection
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999','axes.linewidth':.6,
 'xtick.color':'#555','ytick.color':'#555','axes.labelcolor':'#333','axes.titlesize':8,'axes.titleweight':'bold','axes.titlelocation':'left','pdf.fonttype':42,'xtick.major.width':.5,'ytick.major.width':.5,'legend.frameon':False})
O=os.path.join(PAPER,'figs','')
BLUE,ORG,AQUA,YEL,MAG,GRN,VIO,RED='#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647'
COL={1:'#f6f6f4',2:BLUE,3:RED,5:'#c9cfdf',6:'#c79a9a',7:'#cdb08c',8:'#c79bba',9:'#ac9ccd',10:'#a3cc8d',11:'#ffe15a',17:'#6d9a58',13:'#222222',14:'#00a583',15:YEL,16:VIO}
TXT={2:'T',3:'F',13:'1',14:'2',15:'3',16:'4'}
def rgb(h): return [int(h[i:i+2],16)/255 for i in (1,3,5)]
def draw(ax,g,crop=None,fs=4.5,txt=True,lines=True):
    y0,y1,x0,x1=crop or (0,g.shape[0],0,g.shape[1]); s=g[y0:y1,x0:x1]
    im=np.array([[rgb(COL[int(v)]) for v in r] for r in s]); ax.imshow(im,extent=(x0-.5,x1-.5,y1-.5,y0-.5),interpolation='nearest')
    if lines:
        ax.hlines(np.arange(y0,y1+1)-.5,x0-.5,x1-.5,color='#fff',lw=.35); ax.vlines(np.arange(x0,x1+1)-.5,y0-.5,y1-.5,color='#fff',lw=.35)
    if txt:
        for y,x in np.argwhere(np.isin(s,list(TXT))):
            ax.text(x+x0,y+y0+.04,TXT[int(s[y,x])],ha='center',va='center',fontsize=fs,color='w' if s[y,x]!=15 else '#222',fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
def crop(g,p=1):
    ys,xs=np.nonzero(g!=1); return max(0,ys.min()-p),min(N,ys.max()+p+1),max(0,xs.min()-p),min(N,xs.max()+p+1)
CN=['A=T, B=F','A=F, B=T','A=T, B=T','A=F, B=F']
def get(l,s): return analyse([r for r in load(l) if r['seed']==s][0]['genome'])

def f_concept():
    f,ax=plt.subplots(figsize=(6.6,2.75)); ax.set_xlim(0,100); ax.set_ylim(0,42); ax.axis('off')
    def box(x,y,w,h,t,sub,c):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.2',fc=c+'18',ec=c,lw=1)); ax.text(x+w/2,y+h-3.2,t,ha='center',va='center',fontweight='bold',fontsize=8); ax.text(x+w/2,y+(h-5)/2,sub,ha='center',va='center',fontsize=6.6,color='#333',linespacing=1.35)
    box(1,13,25,17,'Beginning','initial grid of pixels +\nordered local rules\n(free, evolved)',GRN)
    box(37.5,13,25,17,'Run','3 × 3 local updates;\nno pixel sees the goal\n(fixed kinds of rule)','#666666')
    box(74,13,25,17,'End','output pixel = A xor B\nin all four cases,\nnothing else left (fixed)',ORG)
    a=dict(arrowstyle='-|>',mutation_scale=11,lw=1.4,shrinkA=0,shrinkB=0)
    ax.add_patch(FancyArrowPatch((26.6,21.5),(37,21.5),color='#555',**a)); ax.add_patch(FancyArrowPatch((63,21.5),(73.5,21.5),color='#555',**a))
    ax.add_patch(FancyArrowPatch((86,12.4),(14,12.4),connectionstyle='arc3,rad=-.13',color=ORG,**a))
    ax.text(50,1.2,'across generations: beginnings are kept or discarded according to how near the end they come',ha='center',fontsize=7.2,color='#333')
    ax.text(50,35,'within a run: ordinary local causation, from beginning to end',ha='center',fontsize=7.2,color='#333')
    f.savefig(O+'concept.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)

def f_rules():
    K=[('1  Leave the input',[[0,5,0],[0,2,10],[0,0,0]],[[0,5,0],[0,5,13],[0,0,0]]),('2  Move',[[0,0,0],[0,13,10],[0,0,0]],[[0,0,0],[0,17,13],[0,0,0]]),
     ('3  Change type at a neuron',[[0,0,0],[0,13,10],[0,9,0]],[[0,0,0],[0,17,15],[0,9,0]]),('4  Merge at a neuron',[[15,0,0],[0,15,0],[0,9,0]],[[17,0,0],[0,14,0],[0,9,0]]),
     ('5  Wait at a neuron',[[0,0,0],[0,15,0],[0,9,0]],[[0,0,0],[0,15,0],[0,9,0]]),('6  Read out',[[0,0,0],[0,14,0],[0,0,11]],[[0,0,0],[0,17,0],[0,0,3]]),('7  Axon recovers (always on)',[[0,0,0],[0,17,0],[0,0,0]],[[0,0,0],[0,10,0],[0,0,0]])]
    f=plt.figure(figsize=(6.6,2.95)); C=dict(COL); COL[0]='#ffffff'
    for i,(t,a,b) in enumerate(K):
        r,c=divmod(i,4); X=.005+c*.25; Y=.56-r*.5
        f.text(X,Y+.375,t,fontsize=7,fontweight='bold')
        for j,g in enumerate((a,b)):
            ax=f.add_axes([X+j*.12,Y,.098,.335]); g=np.array(g); draw(ax,g,fs=8,lines=False)
            for y in range(3):
                for x in range(3): ax.add_patch(Rectangle((x-.5,y-.5),1,1,fc='none',ec='#bbb',lw=.5,hatch='////' if g[y,x]==0 else None)) if g[y,x] else ax.add_patch(Rectangle((x-.5,y-.5),1,1,fc='#fff',ec='#ccc',lw=.5))
        f.text(X+.1085,Y+.165,'→',ha='center',va='center',fontsize=9)
    X=.77; items=[(5,'input marker'),(10,'axon'),(17,'recovering axon'),(9,'hidden neuron (4 types)'),(11,'output'),(13,'particle (types 1–4)')]
    for k,(v,t) in enumerate(items):
        ax=f.add_axes([X,.37-k*.062,.022,.05]); draw(ax,np.array([[v]]),fs=5.5); f.text(X+.03,.395-k*.062,t,fontsize=6.6,va='center')
    ax=f.add_axes([X,.37-6*.062,.022,.05]); ax.add_patch(Rectangle((0,0),1,1,fc='#fff',ec='#aaa',lw=.6)); ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off'); f.text(X+.03,.395-6*.062,'any token / unchanged',fontsize=6.6,va='center')
    COL.pop(0); f.savefig(O+'rules.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)

def f_film():
    a=get('show211',211); fr=a['fr']; g=a['grid']; T_=[0,7,12,15,17,21]; cr=(1,20,4,20)
    f,axs=plt.subplots(4,len(T_),figsize=(6.6,5.5),gridspec_kw=dict(wspace=.05,hspace=.07,left=.075,right=1,top=.955,bottom=0))
    for c in range(4):
        for j,t in enumerate(T_):
            draw(axs[c,j],fr[min(t,len(fr)-1)][c],cr,fs=5.6)
            if c==0: axs[c,j].set_title(f'step {t}',fontsize=7.5,loc='center',pad=3)
        axs[c,0].set_ylabel(CN[c],fontsize=7,rotation=90,labelpad=3)
    f.savefig(O+'film.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)

def dist(g):
    from collections import deque
    o=tuple(np.argwhere(g==OUT)[0]); D={o:0}; q=deque([o])
    while q:
        y,x=q.popleft()
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                p=(y+dy,x+dx)
                if p not in D and (g[p]==AXON or p in ((2,6),(2,17))): D[p]=D[(y,x)]+1; q.append(p)
    return D
def tracks(a):
    """two carriers per case followed through the recorded frames: lists of (t,pos,token)"""
    out=[]
    for c in range(4):
        fr=a['fr'][:,c]; tr=[[(0,(2,6),int(fr[0][2,6]))],[(0,(2,17),int(fr[0][2,17]))]]; live=[0,1]
        for t in range(1,len(fr)):
            P=[tuple(p) for p in np.argwhere(np.isin(fr[t],CARRIERS))]
            if len(P)==len(live)==2:
                a0,b0=tr[0][-1][1],tr[1][-1][1]; ch=lambda p,q:max(abs(p[0]-q[0]),abs(p[1]-q[1]))
                if max(ch(a0,P[0]),ch(b0,P[1]))>max(ch(a0,P[1]),ch(b0,P[0])) or (max(ch(a0,P[0]),ch(b0,P[1]))==max(ch(a0,P[1]),ch(b0,P[0])) and fr[t][P[0]]!=tr[0][-1][2] and fr[t][P[1]]!=tr[1][-1][2]): P=P[::-1]
                for k in (0,1): tr[k].append((t,P[k],int(fr[t][P[k]])))
            elif len(P)==1:
                if len(live)==2:
                    for k in (0,1): tr[k].append((t,P[0],int(fr[t][P[0]])))
                    live=[0]; mt=t
                else: tr[0].append((t,P[0],int(fr[t][P[0]])))
        out.append((tr,mt))
    return out
def world(ax,a,c,T,leg=False):
    D=dist(a['grid']); tr,mt=T[c]
    oth=[{t:D[q] for t,q,_ in tr[1-k]} for k in (0,1)]; off=lambda k,t,d: d+((.6 if k==0 else -.6) if t<mt and oth[k].get(t)==d else 0)
    for k,ls in ((0,'-'),(1,(0,(2.2,1.2)))):
        p=[(t,off(k,t,D[q])) for t,q,_ in tr[k] if k==0 or t<=mt]; ax.plot(*zip(*p),color='#aaa',lw=1.1,ls=ls,zorder=1)
        for t,q,v in tr[k]:
            if k and t>=mt: continue
            ax.scatter(t,off(k,t,D[q]),s=12,color=COL[v],zorder=3,edgecolor='w',linewidth=.5,marker='s' if v in (2,3) else 'o')
    ax.scatter(mt,D[tr[0][[x[0] for x in tr[0]].index(mt)][1]],s=70,facecolor='none',edgecolor='#222',linewidth=.9,zorder=4)
    ax.set_title(CN[c],fontsize=7.2,pad=3); ax.set_ylim(-1,None)
def f_world(content):
    A=[('show211',211),content]; f,axs=plt.subplots(2,4,figsize=(6.6,4.0),sharey='row',sharex='row',gridspec_kw=dict(wspace=.09,hspace=.75,left=.07,right=1,top=.90,bottom=.16))
    for r,(l,s) in enumerate(A):
        a=get(l,s); T=tracks(a)
        for c in range(4): world(axs[r,c],a,c,T); axs[r,c].set_xlabel('step',labelpad=1); axs[r,c].grid(axis='y',color='#eee',lw=.5); axs[r,c].set_axisbelow(True)
        axs[r,0].set_ylabel('axon pixels to output')
    f.text(.005,.975,'(a) Place: one merge rule for all cases; the answer is where the particles meet',fontsize=8,fontweight='bold'); f.text(.005,.500,'(b) Content: the merge rules are a table from particle types to a result',fontsize=8,fontweight='bold')
    x=.05
    for v,t in ((2,'T'),(3,'F'),(13,'particle 1'),(14,'particle 2'),(15,'particle 3'),(16,'particle 4')):
        ax=f.add_axes([x,.012,.02,.04]); ax.scatter(.5,.5,s=17,color=COL[v],marker='s' if v<4 else 'o'); ax.axis('off'); f.text(x+.023,.032,t,fontsize=6.8,va='center'); x+=.075 if v<4 else .118
    ax=f.add_axes([x,.005,.03,.055]); ax.scatter(.5,.5,s=60,facecolor='none',edgecolor='#222',linewidth=.9); ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off'); f.text(x+.033,.032,'merge',fontsize=6.8,va='center')
    f.savefig(O+'world.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
def smap(ax,a,v,crop_):
    M=pixmap(a['fr'],v); g=a['grid']; draw(ax,np.where(np.isin(g,HIDDEN),6,np.where(g==AXON,10,g))*0+1,crop_,txt=False)
    from matplotlib.colors import LinearSegmentedColormap
    cm=LinearSegmentedColormap.from_list('b',['#dfe9f6','#0b3d80'])
    y0,y1,x0,x1=crop_
    for y in range(y0,y1):
        for x in range(x0,x1):
            if g[y,x]!=1: ax.add_patch(Rectangle((x-.5,y-.5),1,1,fc='#dcdcdc' if g[y,x] in HIDDEN else cm(M[y,x]) ,ec='w',lw=.35))
    return cm
def f_info(content):
    f=plt.figure(figsize=(6.6,4.5)); A=[('show211',211,'(a) Place'),(*content,'(b) Content')]
    for r,(l,s,t) in enumerate(A):
        a=get(l,s); i=a['info']; Y0=.60-r*.50
        ax=f.add_axes([.065,Y0,.36,.33]); x=range(len(i))
        for k,c,lab,ls in (('H','#444','whole grid: all information kept','-'),('SY',ORG,'whole grid: about A xor B','-'),('lY',BLUE,'best single pixel: about A xor B','-'),('SA',AQUA,'whole grid: about A',(0,(3,1.2)))):
            ax.plot(x,[q[k]+(.02 if k=='SY' else 0) for q in i],color=c,lw=1.7,ls=ls,label=lab,)
        ax.set_ylim(-.05,2.15); ax.set_ylabel('bits'); ax.set_xlabel('step',labelpad=1); ax.set_title(t+f' (attempt {s})'); ax.grid(axis='y',color='#eee',lw=.5)
        for m in sorted({q['t'] for q in a['mer']}): ax.plot([m,m],[-.05,.04],color='#222',lw=1)
        if r==0: ax.legend(fontsize=6,loc='center left',bbox_to_anchor=(.0,.70),handlelength=1.8,labelspacing=.25)
        cr=crop(a['grid'],0)
        for j,(v,n) in enumerate(((A_,'about A'),(B_,'about B'),(Y,'about A xor B'))):
            ax=f.add_axes([.455+j*.18,Y0-.02,.17,.35]); cm=smap(ax,a,v,cr); ax.set_title(n,fontsize=7.2,loc='center',pad=3)
    ax=f.add_axes([.60,.045,.25,.018]); ax.imshow(np.linspace(0,1,64)[None],aspect='auto',cmap=cm,extent=(0,1,0,1)); ax.set_yticks([]); ax.set_xticks([0,.5,1]); ax.tick_params(length=2,labelsize=6.5); ax.set_xlabel('largest information in one pixel at any step (bits)',fontsize=6.5,labelpad=1)
    f.savefig(O+'infoflow.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
A_,B_=A,B
def f_gallery(n=99):
    s=[r for r in load('default') if r['solved']]; s.sort(key=lambda r:r['seed']); s=s[:n]; f,axs=plt.subplots(6,7,figsize=(6.6,6.6),gridspec_kw=dict(wspace=.06,hspace=.24,left=0,right=1,top=.97,bottom=0)); axs=axs.ravel()
    for ax in axs[len(s):]: ax.axis('off')
    for ax,r in zip(axs,s):
        a=analyse(r['genome']); k=classify(a)['kind']; draw(ax,a['grid'],txt=False); ax.set_title(f"{r['seed']}  {k}",fontsize=6.3,fontweight='normal',loc='center',pad=2)
        for x in (6,17): ax.add_patch(Rectangle((x-.5,1.5),1,1,fc=BLUE,ec='w',lw=.35))
    f.savefig(O+'gallery.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
def f_lineage():
    L=load('show211')[0]['log']; idx=[0]; best=(0,0)
    sel=[]; 
    for e,fit,c,n,g in L: sel.append((e,fit,c,n,g))
    ks=[0,1,2,3]; 
    # first record of each (correct, needed) level and the last
    seen=set(); pick=[]
    for q in sel:
        if (q[2],q[3]) not in seen: seen.add((q[2],q[3])); pick.append(q)
    if pick[-1] is not sel[-1]: pick.append(sel[-1])
    print('lineage',[(p[0],round(p[1],2),p[2],p[3]) for p in pick],len(sel))
    f=plt.figure(figsize=(6.6,2.9)); m=len(pick); w=1/m
    for i,p in enumerate(pick):
        ax=f.add_axes([i*w+.004,.50,w-.008,.40]); g=p[4][:N*N].reshape(N,N).copy(); draw(ax,g,txt=False)
        for x in (6,17): ax.add_patch(Rectangle((x-.5,1.5),1,1,fc=BLUE,ec='w',lw=.35))
        ax.set_title(f'{p[0]:,}\n{p[2]}/4 correct',fontsize=6.6,loc='center',pad=2,fontweight='normal')
    ax=f.add_axes([.065,.115,.93,.29]); ax.step([q[0]/1000 for q in sel],[q[1] for q in sel],where='post',color=BLUE,lw=1.8); ax.set_xlabel('evaluations (thousands)',labelpad=1); ax.set_ylabel('best fitness'); ax.grid(axis='y',color='#eee',lw=.5)
    for p in pick: ax.scatter(p[0]/1000,p[1],s=22,color=BLUE,edgecolor='w',zorder=3,linewidth=.7)
    f.savefig(O+'lineage.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)

def wilson(k,n):
    z=1.96;p=k/n;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return c-h,c+h
def tsolve(r,need):
    for e,f_,c,n,g in r['log']:
        if c==4 and n>=need: return e
    return None
VAR=[('default','full search',BLUE),('nostones','no stepping stones',ORG),('noarchive','no diversity archive',AQUA),('blindrules','blind rule proposals',VIO)]
def f_search():
    f,(ax,bx)=plt.subplots(1,2,figsize=(6.6,2.55),gridspec_kw=dict(width_ratios=[1.25,1],wspace=.25,left=.07,right=.985,top=.9,bottom=.15))
    ends=[]
    for l,nm,c in VAR:
        d=[r for r in load(l) if r['seed']<1040]; t=sorted(x for x in (tsolve(r,2) for r in d) if x); n=len(d)
        ax.step([0]+[x/1000 for x in t]+[160],[0]+[100*(i+1)/n for i in range(len(t))]+[100*len(t)/n],where='post',color=c,lw=1.9,label=nm)
    ax.set_xlabel('evaluations (thousands)',labelpad=1); ax.set_ylabel('attempts solved (%)'); ax.set_ylim(0,100); ax.set_xlim(0,160); ax.grid(axis='y',color='#eee',lw=.5); ax.legend(loc='upper left',fontsize=6.8); ax.set_title('(a) Same 40 seeds, four versions of the search')
    for r in load('default'):
        L=r['log']; ok=r['solved']; bx.step([q[0]/1000 for q in L]+[r['evals']/1000],[q[1] for q in L]+[L[-1][1]],where='post',color=BLUE if ok else '#b5b5b5',lw=.8,alpha=.55)
    bx.plot([],[],color=BLUE,label='solved'); bx.plot([],[],color='#b5b5b5',label='not solved'); bx.legend(loc='lower right',fontsize=6.8); bx.set_xlabel('evaluations (thousands)',labelpad=1); bx.set_ylabel('best fitness'); bx.set_title('(b) All 64 default attempts'); bx.grid(axis='y',color='#eee',lw=.5)
    f.savefig(O+'search.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
def f_damage():
    D=load('damage'); d0=[x for x in D if x['seed']==211][0]; D=[x for x in D if x['seed']!=211]; g=get('show211',211)['grid']
    from matplotlib.colors import LinearSegmentedColormap
    f=plt.figure(figsize=(6.6,2.7)); ax=f.add_axes([0,.02,.27,.84]); cr=crop(g,0); draw(ax,g*0+1,cr,txt=False); ramp=['#0b3d80','#257de0','#7fb1ee','#bcd5f5','#e3e3e0']
    ne=0
    for y,x in np.argwhere(g!=1):
        v=d0['ax'][y,x]; c='#ac9ccd' if g[y,x] in HIDDEN else COL[int(g[y,x])] if v<0 else ramp[int(v)]
        ax.add_patch(Rectangle((x-.5,y-.5),1,1,fc=c,ec='w',lw=.35))
    ax.set_title('(a) Erasing one axon pixel')
    bx=f.add_axes([.36,.17,.24,.69]); tot=np.array([[ (x['ax'][x['ax']>=0]==k).sum() for k in range(5)] for x in D]); fr=100*tot.sum(0)/tot.sum()
    bx.bar(range(5),fr,color=ramp[:4]+['#c9c9c5'],width=.72); [bx.text(k,v+1,f'{v:.0f}',ha='center',fontsize=7,color='#333') for k,v in enumerate(fr)]; bx.set_xticks(range(5)); bx.set_xlabel('cases still correct',labelpad=1); bx.set_ylabel('axon pixels (%)'); bx.set_title('(b) All solutions'); 
    cx=f.add_axes([.70,.17,.295,.69])
    scr=sorted(x for x in (tsolve(r,2) for r in load('default')) if x); n0=len(load('default'))
    def curve(t,n,c,l): cx.step([.2]+[x/1000 for x in t]+[160],[0]+[100*(i+1)/n for i in range(len(t))]+[100*len(t)/n],where='post',color=c,lw=1.9,label=l)
    for k,c,l in (('axon',AQUA,'axon cut'),('neuron',ORG,'neuron erased')):
        R=[q for x in D for q in x['rec'] if q[0]==k]; curve(sorted(q[3] for q in R if q[3]),len(R),c,l)
    curve(scr,n0,BLUE,'from scratch'); cx.set_xscale('log'); cx.set_xlim(.2,160); cx.set_xticks([1,10,100]); cx.set_xticklabels(['1','10','100']); cx.set_ylim(0,102); cx.set_xlabel('evaluations (thousands, log scale)',labelpad=1); cx.set_ylabel('solved again (%)'); cx.legend(fontsize=6.6,loc='upper left'); cx.set_title('(c) Lineage recovery'); cx.grid(axis='y',color='#eee',lw=.5)
    f.savefig(O+'damage.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
def f_versions():
    s,g,fr=load('spread'); a=get('show211',211); f=plt.figure(figsize=(6.6,2.45))
    ax=f.add_axes([0,.02,.30,.84]); draw(ax,fr[-1][0],fs=6); ax.set_title(f'(a) Copying, step {len(fr)-1}')
    ax=f.add_axes([.32,.02,.30,.84]); draw(ax,a['fr'][12][0],(1,20,2,21),fs=6); ax.set_title('(b) Carriers only, step 12')
    ax=f.add_axes([.70,.17,.295,.69])
    for c in range(4):
        ax.plot(np.isin(fr[:,c],(2,3)).sum((1,2)),color=ORG,lw=1.6,alpha=.8,label='copying' if c==0 else None); ax.plot(np.isin(a['fr'][:,c],(2,3)).sum((1,2)),color=BLUE,lw=1.6,alpha=.8,label='carriers only' if c==0 else None)
    ax.set_xlabel('step',labelpad=1); ax.set_ylabel('truth values on the grid'); ax.set_title('(c) Truth values, 4 cases'); ax.grid(axis='y',color='#eee',lw=.5); ax.legend(fontsize=6.8,loc='center right')
    f.savefig(O+'versions.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
def f_learning():
    L=load('example')['log']; x=np.array([q[0] for q in L])/1000; T_=np.array([q[1] for q in L]); n=T_.sum(1)
    f,ax=plt.subplots(figsize=(6.6,2.7),gridspec_kw=dict(left=.07,right=.985,top=.90,bottom=.145))
    ax.plot(x,100*T_@np.arange(5)/4/n,color=BLUE,lw=1.9,label='Correct cases, average (the reward)'); ax.plot(x,100*T_[:,4]/n,color=ORG,lw=1.9,label='Episodes that solve all four cases')
    ax.set_ylim(0,102); ax.set_xlim(0,x[-1]*1.01); ax.yaxis.set_major_formatter(lambda v,_:f'{v:.0f}%'); ax.set_xlabel('episodes played (thousands)',labelpad=1); ax.grid(axis='y',color='#eee',lw=.5); ax.legend(loc='upper left',fontsize=6.8)
    ax.set_title('Learning XOR from an untrained network, a blank grid and no rules'); f.savefig(O+'learning.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
def f_stages():
    d=load('example'); L=d['log']; m=len(L); P=[(f'step {e}',c,g) for e,c,g in d['first']]+[(f'step {q[0]/1000:.0f}k',q[2],q[3]) for q in (L[0],L[m//3],L[2*m//3],L[-1])]
    f,axs=plt.subplots(2,4,figsize=(6.6,3.75),gridspec_kw=dict(wspace=.05,hspace=.24,left=0,right=1,top=.925,bottom=0))
    for ax,(t,c,g) in zip(axs.ravel(),P):
        draw(ax,np.array(g).reshape(N,N),txt=False); [ax.add_patch(Rectangle((x-.5,1.5),1,1,fc=BLUE,ec='w',lw=.35)) for x in (6,17)]
        ax.set_title(f'{t}: {c}/4 correct',fontsize=7.2,loc='center',pad=3,fontweight='normal')
    f.savefig(O+'stages.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
def f_build():
    """grid damaged after it is finished, and one decision changed while it is built"""
    R=[r for r in load('learning')['runs'] if r['solved']]; ax_=np.concatenate([r['ax'] for r in R]); ch=[q for r in R for q in r['changed']]
    f,axs=plt.subplots(1,3,figsize=(6.6,2.35),sharey=True,gridspec_kw=dict(wspace=.09,left=.075,right=1,top=.87,bottom=.17))
    for ax,(t,v) in zip(axs,(('(a) Finished: pixel erased',ax_),('(b) Building: grid choice',[q[2] for q in ch if q[1]<2]),('(c) Building: rule choice',[q[2] for q in ch if q[1]>=2]))):
        fr=100*np.bincount(v,minlength=5)/len(v); ax.bar(range(5),fr,color=['#c9c9c5']*4+[BLUE],width=.72); [ax.text(k,y+1.5,f'{y:.0f}',ha='center',fontsize=7,color='#333') for k,y in enumerate(fr)]; ax.set_title(t,fontsize=7.4); ax.set_xlabel('cases correct at the end',labelpad=1); ax.set_ylim(0,110); ax.set_yticks(range(0,101,25)); print(t,len(v),fr.round(1))
    axs[0].set_ylabel('trials (%)'); f.savefig(O+'build.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
# the spatial perceptron (perceptron_runs.py, perceptron_images.py)
PCOL={1:'#f6f6f4',2:BLUE,3:RED,5:'#c9cfdf',6:'#d9a3a3',7:'#d9a3a3',8:'#d9a3a3',10:'#a3cc8d',11:'#ffe15a',17:'#6d9a58',13:'#222222',14:'#00a583',18:'#8c2f2f',19:'#222222',20:'#00a583',21:'#3f8f22',22:'#222222',23:'#00a583',24:ORG,25:'#222222',26:'#00a583',27:'#b96a6a',28:'#222222',29:'#00a583'}
def pdraw(ax,g,inputs=False):
    global COL,TXT
    old=COL,TXT; COL,TXT=PCOL,TXT; draw(ax,np.asarray(g),fs=5.6,txt=False); COL,TXT=old
    if inputs: [ax.add_patch(Rectangle((x-.5,1.5),1,1,fc=BLUE,ec='w',lw=.35)) for x in (6,17)]
def f_psteps(kind):
    """first row: the untrained network's first four episodes; second row: four learned grids"""
    d=load('perceptron_example')[kind]; P_=[(f'step {k}: {c}/4 correct',g) for k,c,g in d['first']]+[(f"seed {r['seed']}, step {r['episodes']/1000:.0f}k: 4/4 correct",r['solution'][0]) for r in d['runs']]
    f,axs=plt.subplots(2,4,figsize=(6.6,3.75),gridspec_kw=dict(wspace=.05,hspace=.16,left=0,right=1,top=.945,bottom=0))
    for ax,(t,g) in zip(axs.ravel(),P_): pdraw(ax,g,True); ax.set_title(t,fontsize=6.9,loc='center',pad=3,fontweight='normal')
    f.savefig(O+f'psteps_{kind}.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
def f_pfilm():
    from backend.neural.perceptron_solution import check as pcheck
    ca=pcheck(load('perceptron_example')['strict']['runs'][0]['solution'],4)[0]; fr=frames(ca); m=len(fr)-1; T_=[0]+[round(m*k/5) for k in (1,2,3,4)]+[m]
    f,axs=plt.subplots(4,6,figsize=(6.6,4.65),gridspec_kw=dict(wspace=.05,hspace=.05,left=.04,right=1,top=.96,bottom=0))
    for c in range(4):
        for j,t in enumerate(T_):
            pdraw(axs[c,j],fr[t][c])
            if c==0: axs[c,j].set_title(f'step {t}',fontsize=7.2,loc='center',pad=3)
        axs[c,0].set_ylabel(CN[c],fontsize=7,labelpad=3)
    f.savefig(O+'pfilm.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
PK=(('strict','Strict layers',BLUE),('relaxed2','Relaxed, same reward',ORG),('relaxed','Relaxed, first reward','#00b894'))
def f_plearn():
    L=load('perceptron_example')['strict']['runs'][0]['log']; x=np.array([e for e,_,_ in L])/1000; q=np.array([t.sum(0)/t.sum() for _,t,_ in L])*100; R=load('perceptron')['runs']
    f,axs=plt.subplots(1,2,figsize=(6.6,2.6),gridspec_kw=dict(wspace=.2,left=.065,right=.99,top=.9,bottom=.15))
    a,b=axs; a.plot(x,q[:,3],color=ORG,lw=1.8,label='three cases right'); a.plot(x,q[:,4],color=BLUE,lw=1.8,label='all four right: XOR'); a.set_xlim(0,x[-1]); a.set_ylabel('episodes (%)'); a.set_title('(a) One run, strict layers')
    for k,n,c in PK:
        r=[r for r in R if r['kind']==k]; e=sorted(v['episodes'] for v in r if v['solved']); b.step([0]+[v/1000 for v in e]+[200],[100*i/len(r) for i in range(len(e)+1)]+[100*len(e)/len(r)],where='post',color=c,lw=1.8,label=n)
    b.set_xlim(0,200); b.set_ylabel('runs that have succeeded (%)'); b.set_title('(b) All runs')
    for ax in axs: ax.set_ylim(0,102); ax.grid(axis='y',color='#eee',lw=.5); ax.set_xlabel('episodes played (thousands)',labelpad=1); ax.legend(loc='upper left',fontsize=6.6)
    f.savefig(O+'plearn.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
def f_perceptron(): f_psteps('relaxed'); f_psteps('strict'); f_pfilm(); f_plearn()
# the network that paints whole grids (painter_runs.py)
def f_painter():
    from backend.neural import painter as Q
    D=load('painter'); S=D['shown']; P_=[(f'grid {k}: {c}/4 correct',g) for k,c,g in D['first']]+[(f"seed {r['seed']}, grid {r['episodes']/1000:.0f}k: 4/4 correct",r['solution'][0]) for r in S]
    f,axs=plt.subplots(2,4,figsize=(6.6,3.75),gridspec_kw=dict(wspace=.05,hspace=.16,left=0,right=1,top=.945,bottom=0)); [ax.axis('off') for ax in axs.ravel()[len(P_):]]
    for ax,(t,g) in zip(axs.ravel(),P_): pdraw(ax,g,True); ax.set_title(t,fontsize=6.9,loc='center',pad=3,fontweight='normal')
    f.savefig(O+'painter.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
    R=D['runs']; f,axs=plt.subplots(1,len(R),figsize=(6.6,2.1),sharey=True,squeeze=False,gridspec_kw=dict(wspace=.12,left=.07,right=.99,top=.78,bottom=.19))
    for ax,r in zip(axs[0],R):
        x=np.array([e for e,_,_ in r['log']])/1000; m=np.array([v for _,v,_ in r['log']])
        for y,c,n in ((m[:,Q.FORMED]/Q.NEURONS,'#999999','complete neurons (of 6)'),(m[:,Q.COMBINE]/3,ORG,'stages towards a neuron that computes XOR (of 3)'),([t[4]/t.sum() for _,_,t in r['log']],BLUE,'grids that compute XOR')): ax.plot(x,100*np.array(y),color=c,lw=1.6,label=n)
        ax.set_xlim(0,x[-1]); ax.set_ylim(0,102); ax.grid(axis='y',color='#eee',lw=.5); ax.set_title(f"seed {r['seed']}",fontsize=7.2); ax.set_xlabel('grids painted (thousands)',labelpad=1)
    axs[0,0].set_ylabel('%'); f.legend(*axs[0,0].get_legend_handles_labels(),ncol=3,loc='upper center',fontsize=6.8,frameon=False)
    f.savefig(O+'painterlearn.pdf',bbox_inches='tight',pad_inches=.03); plt.close(f)
if __name__=='__main__':
    C=('default',1012)
    f_concept(); f_rules(); f_versions(); f_film(); f_world(C); f_info(C); f_gallery(); f_lineage(); f_search(); f_damage(); f_learning(); f_stages(); f_build(); f_perceptron(); f_painter()
