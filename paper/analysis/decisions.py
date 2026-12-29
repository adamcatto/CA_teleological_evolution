"""
One decision of each trained generator with everything that goes into the network and comes out of it, for the figures
of the focused paper (data/decisions.pkl.xz).

  NUMBA_NUM_THREADS=1 python paper/analysis/decisions.py painter_41.npz strict.npz

The files hold the weights (``parameters``) of the painter with seed 41 and of the assembling network with strict layers
and seed 0 (``python paper/analysis/site_formal.py train strict`` makes the second).
"""
import lzma
import os
import pickle
import sys

import numpy as np

from paths import DATA, ROOT

sys.path.insert(0, ROOT)
from backend.neural import painter as Q          # noqa: E402
from backend.neural import perceptron as P       # noqa: E402
from backend.neural import ppo                   # noqa: E402
from backend.neural.engine import seed_cells     # noqa: E402

N = 24


def painting(theta, seed=5, at=172):
    """Decisions ``at`` (paint) and ``at`` + 1 (move) of the sampled trial that the website shows."""
    cfg = Q.PainterConfig()
    grid, laws, facts = np.empty((N, N), dtype=np.int8), np.empty(Q.LAWS, dtype=np.int64), np.zeros(Q.FACTS)
    buf = Q.new_buffer(1)
    net = Q.views(theta, Q.FEATURES, Q.OUTPUTS)
    Q.paint(net, seed, cfg.moves, cfg.rewards, cfg.discount, cfg.trace, grid, laws, facts, buf, 0, False)
    assert facts[Q.RIGHT] == 4
    seen, heads, acts, _, values, _, _ = buf

    r, a, b = seed_cells(N)
    g = np.full((N, N), P.EMPTY, dtype=np.int8)
    g[r, a] = g[r, b] = P.TRUE
    g[Q.OUTPUT] = P.OUT
    out, h, p = {}, np.empty(Q.WIDTH, dtype=np.float32), np.empty(Q.MOST_OPTIONS, dtype=np.float32)
    for m in range(at + 2):
        head, act = int(heads[0, m]), int(acts[0, m])
        if m >= at:
            on = [int(v) for v in seen[0, m][:list(seen[0, m]).index(-1)]]
            Q.forward(net, seen[0, m], Q.START[head], Q.SIZES[head], h, p)
            out['paint' if head == Q.PAINT else 'move'] = dict(
                number=m + 1, on=on, p=p[:Q.SIZES[head]].copy(), chosen=act, value=float(values[0, m]), grid=g.copy(),
                pen=_pen(seen[0, m]))
        if head == Q.PAINT and act != Q.KEEP:
            pen = _pen(seen[0, m])
            if pen not in ((r, a), (r, b), Q.OUTPUT):
                g[pen] = Q.PALETTE[act]
    assert set(out) == {'paint', 'move'}
    return out


def _pen(features):
    row = next(v for v in features if Q.F_ROW <= v < Q.F_COLUMN) - Q.F_ROW
    column = next(v for v in features if Q.F_COLUMN <= v < Q.F_NUCLEUS) - Q.F_COLUMN
    return int(row), int(column)


def assembling(theta):
    """A move of an axon with several open options, in one sampled trial of the trained network."""
    cfg = P.strict_config(seed=0)
    decide, axon, found = P.decide, P._axon, []

    def tape(net, buf, head, mask, greedy, h, p):
        a = decide(net, buf, head, mask, greedy, h, p)
        if head == P.CONE:
            at = sys._getframe(1).f_locals
            m = buf[7][0] - 1
            found.append(dict(number=m + 1, on=[int(v) for v in buf[0][m] if v >= 0], p=p[:P.head_sizes(N)[P.CONE]].copy(),
                              chosen=int(a), value=float(buf[5][m]), mask=int(mask), grid=at['grid'].copy(),
                              tip=(int(at['y']), int(at['x'])), source=int(at['s'])))
        return a

    P.decide, P._axon = tape, P._axon.py_func
    play = lambda f, seed: (P.seed_rng(seed), f(theta, N, cfg.hidden, cfg.level, P.head_sizes(N), ppo.part(
        ppo.new_buffer(8 * 4000, P.ACTIVE), 0), *P.blank(N), False, cfg.anatomy, cfg.variety, cfg.three))[1]
    seed = next(s for s in range(3, 100) if play(P.play, s) == (4, 1.0))    # the first such trial that reaches the end
    try:
        # in plain Python, to see the grid at each decision; its share of the anatomy adds booleans, so only the answers count
        assert play(P.play.py_func, seed)[0] == 4
    finally:
        P.decide, P._axon = decide, axon

    def interest(d):
        open_ = bin(d['mask']).count('1')
        near = (np.isin(d['grid'][max(0, d['tip'][0] - 2):d['tip'][0] + 3, max(0, d['tip'][1] - 2):d['tip'][1] + 3],
                        range(P.BODY, P.BODY + P.TYPES))).any()
        chance = d['p'][d['p'] > 0]
        return (bool(near) and d['source'] >= 2 and open_ >= 4, float(-(chance * np.log(chance)).sum()))

    return max(found, key=interest)


if __name__ == '__main__':
    weights = [np.load(path)['parameters'] for path in sys.argv[1:3]]
    out = dict(painting=painting(weights[0]), assembling=assembling(weights[1]))
    with lzma.open(os.path.join(DATA, 'decisions.pkl.xz'), 'wb') as f:
        pickle.dump(out, f)
    for name, d in (('paint', out['painting']['paint']), ('move', out['painting']['move']), ('axon', out['assembling'])):
        print(name, d['number'], len(d['on']), d['chosen'], np.round(d['p'], 2).tolist(), round(d['value'], 3))
