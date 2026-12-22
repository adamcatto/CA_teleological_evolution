"""
Reference implementation of the neural cellular automaton, in plain NumPy.

The grid is the usual token grid. What makes it neural is the physics:

  1. Signals (TRUE / FALSE) only live on tissue. EMPTY cells are inert.
  2. A SYNAPSE cell only conducts: it copies a signal of its *own* neuron from a neighbouring cell,
     when a 3x3 rule (IGNORE = wildcard, any rotation / reflection) says so.
  3. A neuron fires as one unit, once, after all axon terminals touching its body have a signal. The
     answer comes from the first rule of its type with the same number of TRUE and FALSE inputs.
  4. Every neuron type is a linear threshold unit, so no single neuron can compute XOR.

Cells latch, so each run settles. Updates are synchronous.

This file does not use the compiled simulator in `engine.py`: results found by the search are checked
here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..rule import Rule
from ..vocabulary import NeuralCellularAutomatonVocabulary as V

SIGNALS = (int(V.TRUE), int(V.FALSE))
HIDDEN = tuple(int(t) for t in (V.HIDDEN_NEURON_1, V.HIDDEN_NEURON_2, V.HIDDEN_NEURON_3, V.HIDDEN_NEURON_4))

# (A, B, XOR)
CASES = tuple((a, b, SIGNALS[0] if a != b else SIGNALS[1]) for a, b in (
    (SIGNALS[0], SIGNALS[1]), (SIGNALS[1], SIGNALS[0]), (SIGNALS[0], SIGNALS[0]), (SIGNALS[1], SIGNALS[1])))


@dataclass
class Network:
    """A developed individual."""
    anatomy: np.ndarray                 # (N, N) tokens at rest
    owner: np.ndarray                   # (N, N) neuron id owning each body / axon cell, -1 = EMPTY
    body: np.ndarray                    # (N, N) neuron id whose body covers the cell, else -1
    rules: List[Rule]                   # in priority order
    names: Dict[int, str] = field(default_factory=dict)    # neuron id -> "A", "B", "OUT", "H1", ...

    @property
    def hidden_ids(self) -> List[int]:
        return [i for i in self.names if i > 2]

    def token(self, neuron: int) -> int:
        return int(self.anatomy[self.body == neuron][0])

    def input_ids(self, neuron: int) -> List[int]:
        """Presynaptic neurons, one per axon terminal touching the body."""
        return [int(self.owner[y, x]) for y, x in self.terminals(neuron)]

    def terminals(self, neuron: int) -> List[Tuple[int, int]]:
        n = self.anatomy.shape[0]
        out = []
        for y in range(n):
            for x in range(n):
                if self.anatomy[y, x] != V.SYNAPSE or self.owner[y, x] == neuron:
                    continue
                if (self.body[max(0, y - 1):y + 2, max(0, x - 1):x + 2] == neuron).any():
                    out.append((y, x))
        return out

    def contacts(self) -> List[Tuple[int, int, int]]:
        """
        (y, x, neuron) wherever an axon joins a body: every terminal, i.e. exactly the inputs the neurons
        count, and one starting point per axon.
        """
        out = [(y, x, i) for i in self.names if i > 1 for y, x in self.terminals(i)]
        for i in self.names:
            body = np.argwhere(self.body == i)
            axon = {(int(y), int(x)) for y, x in np.argwhere((self.owner == i) & (self.anatomy == V.SYNAPSE))}
            while axon:
                branch, todo = [], [min(axon)]
                axon.remove(todo[0])
                while todo:
                    y, x = todo.pop()
                    branch.append((y, x))
                    for c in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                        if c in axon:
                            axon.remove(c)
                            todo.append(c)
                y, x = min(sorted(branch), key=lambda c: np.abs(body - c).sum(axis=1).min())
                out.append((y, x, i))
        return out


def drive(rule: Rule) -> int:
    """Net input a neuron rule stands for: #TRUE - #FALSE."""
    return int((rule.input_grid == SIGNALS[0]).sum() - (rule.input_grid == SIGNALS[1]).sum())


def physics_violations(rules: List[Rule]) -> List[str]:
    """Rules that a neural CA may not contain. Empty for every evolved network."""
    problems = []
    by_type: Dict[int, List[Rule]] = {}
    for r in rules:
        out = int(r.output_grid[1, 1])
        seen = {int(t) for t in r.input_grid.reshape(-1) if int(t) in SIGNALS}
        if out not in SIGNALS or np.count_nonzero(r.output_grid) != 1:
            problems.append(f"{r.name}: must write one signal, to its centre cell")
        if not seen:
            problems.append(f"{r.name}: creates a signal out of nothing")
        if r.input_grid[1, 1] == V.SYNAPSE:
            if seen != {out}:
                problems.append(f"{r.name}: synapse changes the signal it carries")
        else:
            by_type.setdefault(int(r.input_grid[1, 1]), []).append(r)
    for tok, rs in by_type.items():
        t = [drive(r) for r in rs if r.output_grid[1, 1] == SIGNALS[0]]
        f = [drive(r) for r in rs if r.output_grid[1, 1] == SIGNALS[1]]
        if t and f and not (min(t) > max(f) or max(t) < min(f)):
            problems.append(f"{V(tok).name}: not a threshold unit")
    return problems


class NeuralAutomaton:
    """
    One input case. ``history`` holds the visible grid after every step. ``frozen`` = (neuron, value)
    holds a neuron at a constant signal.
    """

    def __init__(self, net: Network, a: int, b: int, frozen: Optional[Tuple[int, int]] = None):
        self.net = net
        self.grid = net.anatomy.copy()
        held = None
        if frozen is not None:
            held, value = frozen
            self.grid[net.body == held] = value
        self.grid[net.body == 0] = a
        self.grid[net.body == 1] = b
        self.history = [self.grid.copy()]
        self._terminals = {i: net.terminals(i) for i in net.names if i > 1 and i != held}
        self._conduct = []
        for r in net.rules:
            if r.input_grid[1, 1] == V.SYNAPSE:
                variants = [np.rot90(m, k) for m in (r.input_grid, r.input_grid.T) for k in range(4)]
                self._conduct.append((variants, int(r.output_grid[1, 1])))

    def _axon_response(self, y: int, x: int) -> Optional[int]:
        net, n = self.net, self.grid.shape[0]
        view = np.full((3, 3), int(V.EMPTY))
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                yy, xx = y + dy, x + dx
                if 0 <= yy < n and 0 <= xx < n:
                    own = net.owner[yy, xx] == net.owner[y, x]
                    view[dy + 1, dx + 1] = self.grid[yy, xx] if own else net.anatomy[yy, xx]
        if not np.isin(view, SIGNALS).any():
            return None
        for variants, out in self._conduct:
            if any(((p == V.IGNORE) | (p == view)).all() for p in variants):
                return out
        return None

    def _neuron_response(self, i: int) -> Optional[int]:
        inputs = [int(self.grid[c]) for c in self._terminals[i]]
        if not inputs or any(v not in SIGNALS for v in inputs):
            return None
        for r in self.net.rules:
            if r.input_grid[1, 1] != self.net.token(i):
                continue
            if all((r.input_grid == s).sum() == inputs.count(s) for s in SIGNALS):
                return int(r.output_grid[1, 1])
        return None

    def step(self) -> bool:
        """Advance one step. False once nothing changes any more."""
        new = self.grid.copy()
        for y, x in np.argwhere(self.grid == V.SYNAPSE):
            v = self._axon_response(y, x)
            if v is not None:
                new[y, x] = v
        for i in self._terminals:
            if self.value(i) is None:
                v = self._neuron_response(i)
                if v is not None:
                    new[self.net.body == i] = v
        if (new == self.grid).all():
            return False
        self.grid = new
        self.history.append(new.copy())
        return True

    def run(self, max_steps: int = 200) -> "NeuralAutomaton":
        while len(self.history) <= max_steps and self.step():
            pass
        return self

    def value(self, neuron: int) -> Optional[int]:
        """TRUE / FALSE once the neuron has fired, else None."""
        v = int(self.grid[self.net.body == neuron][0])
        return v if v in SIGNALS else None


def run_cases(net: Network, frozen: Optional[Tuple[int, int]] = None) -> List[NeuralAutomaton]:
    return [NeuralAutomaton(net, a, b, frozen).run() for a, b, _ in CASES]


def num_correct(runs: List[NeuralAutomaton]) -> int:
    return sum(r.value(2) == target for r, (_, _, target) in zip(runs, CASES))


@dataclass
class Report:
    """What the reference simulator says about a network."""
    correct: int
    responses: Dict[str, List[Optional[int]]]     # neuron -> value per case
    lesions: Dict[str, int]                       # hidden neuron -> most cases still correct when it is
                                                  # replaced by a constant (TRUE or FALSE)
    violations: List[str]

    @property
    def causal(self) -> List[str]:
        return [h for h, c in self.lesions.items() if c < self.correct]


def check(net: Network) -> Report:
    runs = run_cases(net)
    return Report(
        correct=num_correct(runs),
        responses={name: [r.value(i) for r in runs] for i, name in net.names.items()},
        lesions={net.names[i]: max(num_correct(run_cases(net, (i, v))) for v in SIGNALS) for i in net.hidden_ids},
        violations=physics_violations(net.rules),
    )


class StackedRun:
    """
    The four cases stacked vertically with boundary rows, in the format `viewer_log` expects from an
    automaton (``history``, ``rules``) plus ``anatomy`` and ``links`` (axon cell y, x, body centre y, x;
    same in all cases) so the viewer can draw signals *on* the tissue.
    """

    def __init__(self, net: Network):
        runs = run_cases(net)
        t = max(len(r.history) for r in runs)
        self.rules = list(net.rules)
        self.history = [_stack([r.history[min(k, len(r.history) - 1)] for r in runs]) for k in range(t)]
        self.anatomy = _stack([net.anatomy] * len(runs))
        self.links = [[y, x, *np.argwhere(net.body == i).mean(axis=0).tolist()] for y, x, i in net.contacts()]


def _stack(grids: List[np.ndarray]) -> np.ndarray:
    w = grids[0].shape[1]
    wall = np.array([[int(V.EMPTY)] * w, [int(V.VERTICAL_BOUNDARY)] * w, [int(V.EMPTY)] * w])
    parts = [grids[0]]
    for g in grids[1:]:
        parts += [wall, g]
    return np.vstack(parts)
