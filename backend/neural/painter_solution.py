"""
Painted grids in the project's own automaton, ``NeuralXORAutomaton``, with explicit 3x3 rules as in
``perceptron_solution.py``. What each neuron does is taken from the frames, not from the wiring that the rewards use.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from . import perceptron as P
from .engine import seed_cells
from .painter import N, OUTPUT, _label
from .perceptron_solution import AXONS, FUNCTIONS, compiled_frames, rules_of, run
from .solution import Report, cases_of, correct_cases


def neurons(grid: np.ndarray, laws: np.ndarray, frames: np.ndarray) -> List[dict]:
    """
    What each neuron hears, its threshold and what it computes. ``necessary``: XOR breaks when its nucleus is
    painted over.
    """
    r, *columns = seed_cells(N)
    axon = grid == P.AXON
    axon[r, columns] = True
    axon[[0, -1]] = axon[:, [0, -1]] = False
    lab = np.zeros((N, N), dtype=np.int64)
    _label(axon, lab, np.zeros(N * N + 1, dtype=np.int64))
    nuclei = [(y, x) for y, x in np.argwhere(grid[1:-1, 1:-1] == P.NUCLEUS) + 1]
    speaks = {int(lab[r, columns[0]]): ["A"], int(lab[r, columns[1]]): ["B"]}

    def around(y, x):
        return [(i, j) for i in range(y - 1, y + 2) for j in range(x - 1, x + 2) if 0 <= i < N and 0 <= j < N]

    def axons(y, x):
        return {int(lab[c]) for c in around(y, x)} - {0}

    for k, at in enumerate(nuclei):
        for c in around(*at):
            if grid[c] == P.HILL:
                for a in axons(*c):
                    if f"neuron {k + 1}" not in speaks.setdefault(a, []):
                        speaks[a].append(f"neuron {k + 1}")
    out = []
    for k, (y, x) in enumerate(nuclei):
        heard = {t: sorted({s for c in around(y, x) if grid[c] == t for a in axons(*c) for s in speaks.get(a, [])})
                 for t in (P.EXC, P.INH)}
        fired = [frames[:, c, y, x][np.isin(frames[:, c, y, x], (P.NUCLEUS + 1, P.NUCLEUS + 2))] for c in range(4)]
        code = tuple(int(f[0] == P.NUCLEUS + 1) if len(f) else -1 for f in fired)
        body = [int(grid[c]) - P.BODY for c in around(y, x) if P.BODY <= grid[c] < P.BODY + P.TYPES]
        without = grid.copy()
        without[y, x] = P.EMPTY
        out.append({
            "name": f"neuron {k + 1}", "token": f"HIDDEN_NEURON_{body[-1] + 1 if body else 1}", "at": (int(y), int(x)),
            "threshold": int(laws[P.L_THRESHOLD + (body[-1] if body else 0)]),
            "excited_by": heard[P.EXC], "inhibited_by": heard[P.INH], "computes": FUNCTIONS.get(code, "never fires"),
            "necessary": _right(without, laws) < 4,
        })
    return out


def _right(grid, laws) -> int:
    end = compiled_frames(grid, laws, 20 * N)[-1][:, OUTPUT[0], OUTPUT[1]]
    return int((end == [P.TRUE, P.TRUE, P.FALSE, P.FALSE]).sum())


def check(grid: np.ndarray, laws: np.ndarray, examine: bool = True) -> Tuple[object, list, Report]:
    """
    Run a grid with its laws and look for broken promises: (automaton, rules, report). Without ``examine`` the report
    says nothing about the neurons.
    """
    frames = np.stack(compiled_frames(grid, laws, 20 * N))
    rules = rules_of(frames)
    ca = run(grid, rules)
    mine = np.stack([cases_of(f, N) for f in ca.history])
    problems = []
    if mine.shape != frames.shape or (mine != frames).any():
        problems.append("the rules do not reproduce the physics")
    truth = np.isin(mine, (P.TRUE, P.FALSE)).sum(axis=(2, 3))
    if (truth[0] != 2).any() or (truth > 2).any() or (np.diff(truth, axis=0) > 1).any() or (truth[-1] > 1).any():
        problems.append("truth values multiply")
    r, a, b = seed_cells(N)
    axon = grid == P.AXON
    axon[r, [a, b]] = True
    if (np.isin(mine, AXONS) & ~axon).any():
        problems.append("a particle leaves the axon")
    still = grid != P.OUT
    still[r, [a, b]] = False
    if (mine[-1][:, still] != grid[still]).any():
        problems.append("something is left over after the answer")
    hidden = neurons(grid, laws, frames) if examine else []
    return ca, rules, Report(correct_cases(ca, grid), len(ca.history) - 1, hidden, problems)
