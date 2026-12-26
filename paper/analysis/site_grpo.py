"""Writes docs/method/painter-grpo/data.js, the two grids that the page about GRPO animates. It needs the runs in outs/, see painter_variants.py.
  a: a grid from the last batch of GRPO with one score per move, seed 41, typical for these runs: three right cases
  b: a grid that solves XOR, painted under the structural penalty 0.03, seed 40"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from backend.neural import painter as Q
from backend.neural.painter_solution import check
from backend.neural.perceptron_solution import cases_of
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
N = Q.N


def encode(g): return ''.join(chr(97 + int(v)) for v in np.asarray(g).reshape(-1))


def last(variant, seed, right):
    """The last painted grid of a run with this many right cases that also has them when it is run pixel by pixel, and nothing left over."""
    found = [(u.episodes, u.grids[i].copy(), u.laws[i].astype(int)) for u in Q.EpisodeFile(os.path.join(ROOT, 'outs', variant, f'painter_{seed}.bin'))
             for i in np.flatnonzero(u.facts[:, Q.RIGHT] == right)]
    for e, g, laws in reversed(found):
        automaton, _, report = check(g, laws)
        if report.correct == right and (right < 4 or not report.problems): return e, g, automaton
    raise SystemExit(f'no grid with {right} right cases in {variant}, seed {seed}')


out, runs = {}, []
for name, variant, seed, right in (('a', 'grpo-steps', 41, 3), ('b', 'ppo-structure0.03', 40, 4)):
    e, g, automaton = last(variant, seed, right)
    g = g.reshape(N, N).copy(); g[2, 6] = g[2, 17] = 0                                    # input places without a value
    out['painted' + name] = [[encode(f[c]) for c in range(4)] for f in (cases_of(h, N) for h in automaton.history)]
    runs.append(dict(s=name, e=int(e), g=encode(g))); print(name, variant, seed, 'batch ending at grid', e, 'steps', len(out['painted' + name]))
with open(os.path.join(ROOT, 'docs', 'method', 'painter-grpo', 'data.js'), 'w') as f:
    f.write('Object.assign(DATA, ' + json.dumps(out, separators=(',', ':')) + ');\nDATA.paint = ' + json.dumps(dict(first=[], runs=runs), separators=(',', ':')) + ';\n')
