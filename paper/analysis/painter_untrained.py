"""
The network that paints whole grids (backend/neural/painter.py), untrained: 20 networks paint 51,200 grids each and
none of them learns. The counterpart of the untrained trials in perceptron_runs.py. About 15 minutes on 4 cores.
"""
import sys, lzma, pickle
from paths import *
sys.path.insert(0, ROOT)
import numpy as np
from backend.neural import painter as Q

SEEDS, BATCH, BATCHES = range(100, 120), 1024, 50


def tally(seed, buf):
    """Counts over the grids that the untrained network ``seed`` paints."""
    cfg = Q.PainterConfig()
    theta = Q.untrained(seed)
    grids, laws = np.empty((BATCH, Q.N, Q.N), dtype=np.int8), np.empty((BATCH, Q.LAWS), dtype=np.int64)
    facts = np.zeros((BATCH, Q.FACTS))
    # right: grids with 0..4 right cases; 5 is all four with a synapse that still waits
    t = dict(seed=seed, grids=0, right=np.zeros(6, dtype=np.int64), neuron=0, working=0, output=0)
    for b in range(BATCHES):
        Q.paint_batch(theta, 1_000_000 * seed + BATCH * b, cfg.moves, cfg.rewards, cfg.discount, cfg.trace,
                      grids, laws, facts, buf)
        t['grids'] += BATCH
        t['right'] += np.bincount(facts[:, Q.RIGHT].astype(int), minlength=6)
        t['neuron'] += int((facts[:, Q.FORMED] > 0).sum())         # a neuron of the right shape
        t['working'] += int((facts[:, Q.FED] > 0).sum())           # a neuron that fires
        t['output'] += int((facts[:, Q.REACH] >= 1).sum())         # the output pixel hears a neuron
    return t


if __name__ == '__main__':
    buf, runs = Q.new_buffer(BATCH), []
    for seed in SEEDS:
        runs.append(tally(seed, buf))
        t = runs[-1]
        print(seed, t['right'].tolist(), t['neuron'], t['working'], t['output'], flush=True)
        pickle.dump(dict(runs=runs), lzma.open(os.path.join(DATA, 'painter_untrained.pkl.xz'), 'wb'))
