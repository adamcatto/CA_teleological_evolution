"""
How finely tuned are the beginnings and the laws that lead to XOR? For the spatial perceptron
(``backend/neural/perceptron.py``):

  python paper/analysis/perceptron_tuning.py chance [episodes] [strict]   # untrained networks: how often does it just happen
  python paper/analysis/perceptron_tuning.py near outs/run_0001/best.json ...   # around learned solutions

``near`` changes one thing at a time in a solution and runs the pixels again: every single pixel of the grid, and
all combinations of laws.
"""
import itertools
import json
import os
import sys

import numpy as np
from numba import njit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from backend.neural import perceptron as P  # noqa: E402
from backend.neural.engine import CASE_A, CASE_B, TARGET, seed_cells  # noqa: E402
from backend.neural.ppo import new_buffer, new_network  # noqa: E402


@njit(cache=True)
def solves(grid, laws, n, oy, ox):
    for c in range(4):
        g, _, settled = P.simulate(grid, laws, n, CASE_A[c], CASE_B[c], 20 * n)
        if not settled or g[oy, ox] != TARGET[c]:
            return False
    return True


@njit(cache=True)
def pixels(grid, laws, n):
    """
    [erased, painted] x [tried, still XOR]: each axon or neuron pixel turned EMPTY, each empty pixel that touches
    an axon or neuron turned into axon.
    """
    out = np.zeros((2, 2), dtype=np.int64)
    r, ca, cb = seed_cells(n)
    oy, ox = 0, 0
    for y in range(n):
        for x in range(n):
            if grid[y, x] == P.OUT:
                oy, ox = y, x
    trial = grid.copy()
    for y in range(1, n - 1):
        for x in range(1, n - 1):
            t = grid[y, x]
            if t == P.OUT or t == P.INPUT or (y == r and (x == ca or x == cb)):
                continue
            if t == P.EMPTY and (grid[y - 1:y + 2, x - 1:x + 2] == P.EMPTY).all():
                continue
            kind = int(t == P.EMPTY)
            trial[y, x] = P.AXON if kind else P.EMPTY
            out[kind, 0] += 1
            out[kind, 1] += solves(trial, laws, n, oy, ox)
            trial[y, x] = t
    return out


def law_sets(used):
    """All laws that differ on this grid: thresholds of types that it does not use stay 0."""
    for ends in itertools.product((0, 1), repeat=4):
        for thresholds in itertools.product(*[range(3) if t in used else (0,) for t in range(P.TYPES)]):
            yield np.array(ends[:2] + thresholds + ends[2:])


def near(paths):
    totals, laws_right, laws_tried = np.zeros((2, 2), dtype=int), 0, 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            best = json.load(f)
        grid, laws = np.array(best["grid"], dtype=np.int8), np.array(best["laws"])
        n = len(grid)
        oy, ox = np.argwhere(grid == P.OUT)[0]
        changed = pixels(grid, laws, n)
        used = {int(t) - P.BODY for t in np.unique(grid) if P.BODY <= t < P.BODY + P.TYPES}
        right = [solves(grid, other, n, oy, ox) for other in law_sets(used)]
        totals += changed
        laws_right += sum(right)
        laws_tried += len(right)
        print(f"{path}: XOR survives erasing a pixel {changed[0, 1]}/{changed[0, 0]}, painting one "
              f"{changed[1, 1]}/{changed[1, 0]}; laws that work on this grid {sum(right)}/{len(right)}")
    print(f"All {len(paths)}: erasing {totals[0, 1]}/{totals[0, 0]}, painting {totals[1, 1]}/{totals[1, 0]}, "
          f"laws {laws_right}/{laws_tried}")


def tally_untrained(seed, episodes, layers):
    """Episodes with 0..4 right answers played by an untrained network: [not all connected, all connected]."""
    n, hidden, sizes, level = 24, 4, P.head_sizes(24), P.PerceptronConfig(layers=layers).level
    theta, buf, sample = new_network(P.num_features(n), sizes, seed), new_buffer(1024 * 260, P.ACTIVE), P.blank(n)
    return sum(P.play_batch(theta, n, hidden, level, sizes, buf, 1024, 2000, sample, 0.2, 0.5, 0.25,
                            1000 * seed + i)[0] for i in range(episodes // 1024))


def chance(episodes, layers):
    tally = sum(tally_untrained(k, 20 * 1024, layers) for k in range(max(1, episodes // (20 * 1024))))
    print(f"{tally.sum()} episodes. Right answers 0..4: {tally.sum(axis=0).tolist()}, "
          f"of these with all neurons connected: {tally[1].tolist()}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "chance":
        chance(int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000, (2, 2) if "strict" in sys.argv else ())
    elif len(sys.argv) > 2 and sys.argv[1] == "near":
        near(sys.argv[2:])
    else:
        sys.exit(__doc__)
