"""Copies backend/ once per search variant and patches the engine of each copy."""
import shutil, os
from paths import *
def patch(v,*pairs):
    d=os.path.join(WORK,v); shutil.copytree(os.path.join(ROOT,'backend'),os.path.join(d,'backend'),dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    p=os.path.join(d,'backend/neural/engine.py'); s=open(p).read()
    for a,b in pairs: assert s.count(a)==1,(v,a); s=s.replace(a,b)
    open(p,'w').write(s)
patch('base')
patch('nostones',('fitness += 0.06 * (','fitness += 0.0 * ('))
patch('noarchive',('(key * 5 + merged) * 4 + min(needed if correct == 4 else count, 3)','0'),('KEYS = 81 * 5 * 4','KEYS = 1'),('KEEP = 24  ','KEEP = 2000'))
patch('blindrules',('_observed_gene(grid, genes, n) if _ri(4) else _random_gene(grid, n)','_random_gene(grid, n)'))
# learned from nothing: `greedy` = -k replaces the k-th decision of a greedy episode by a random other one
d=os.path.join(WORK,'perturb'); shutil.copytree(os.path.join(ROOT,'backend'),os.path.join(d,'backend'),dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
p=os.path.join(d,'backend/neural/rl.py'); s=open(p).read()
a='''    if greedy:
        a = np.argmax(p[:SIZES[head]])
'''
b='''    if greedy < 0 and m == -greedy - 1:
        first, seen = np.argmax(p[:SIZES[head]]), 0
        for o in range(SIZES[head]):
            if mask >> o & 1 and o != first:
                seen += 1
                if np.random.randint(0, seen) == 0:
                    a = o
    elif greedy:
        a = np.argmax(p[:SIZES[head]])
'''
assert s.count(a)==1; open(p,'w').write(s.replace(a,b))
