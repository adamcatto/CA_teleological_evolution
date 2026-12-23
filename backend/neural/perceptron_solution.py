"""
Learned perceptrons in the project's own automaton: the initial pixel grid plus a list of 3x3 ``LocalRule``s, run by
``NeuralXORAutomaton`` on the four input cases at once. The compiled physics is only used to find out which rules
a run needs; the automaton then has to get the same frames from the rules alone.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..cellular_automata import NeuralXORAutomaton
from ..rule import LocalRule, Rule, SynchronousRuleSet
from ..vocabulary import PerceptronVocabulary as V
from . import perceptron as P
from .engine import CASE_A, CASE_B, seed_cells
from .solution import CASES, Report, cases_of, correct_cases

# What a neuron says in the cases TF, FT, TT, FF (1 = excited)
FUNCTIONS = {
    (0, 0, 0, 0): "always quiet", (1, 1, 1, 1): "always excited", (1, 0, 1, 0): "A", (0, 1, 0, 1): "not A",
    (0, 1, 1, 0): "B", (1, 0, 0, 1): "not B", (0, 0, 1, 0): "A and B", (1, 1, 0, 1): "not (A and B)",
    (1, 1, 1, 0): "A or B", (0, 0, 0, 1): "not (A or B)", (1, 0, 0, 0): "A and not B", (0, 1, 0, 0): "B and not A",
    (1, 0, 1, 1): "A or not B", (0, 1, 1, 1): "B or not A", (1, 1, 0, 0): "A xor B", (0, 0, 1, 1): "A equals B",
}
AXONS = [P.AXON, P.TRAIL, P.EXCITED, P.QUIET]


def _words(token: int) -> str:
    return V(int(token)).name.lower().replace("_", " ").replace("particle 1", "excited particle") \
        .replace("particle 2", "quiet particle").replace("synapse", "axon")


def rule_for(window: np.ndarray, new: int) -> LocalRule:
    """The local rule behind one update: only the pixels that matter are specified, the rest match anything."""
    t = int(window[4])
    pattern = np.zeros(9, dtype=int)
    pattern[4] = t
    if t in (P.TRUE, P.FALSE):
        pattern[1] = P.INPUT
        name = f"{_words(t)} leaves as {_words(new)}"
    elif t == P.NUCLEUS:
        pattern[:] = window                                 # it counts, so all of its window matters
        name = f"nucleus fires: {'excited' if new == P.NUCLEUS + 1 else 'quiet'}"
    elif t in (P.EXCITED, P.QUIET, P.TRAIL, P.NUCLEUS + 1, P.NUCLEUS + 2, P.HILL + 1, P.HILL + 2):
        name = f"{_words(t)} becomes {_words(new)}"
    else:
        # the pixel that something is taken over from
        causes = {P.AXON: (new, P.HILL + 1 + new - P.EXCITED), P.HILL: (P.NUCLEUS + new - P.HILL,),
                  P.EXC: (P.EXCITED + new - P.EXC - 1,), P.INH: (P.EXCITED + new - P.INH - 1,)}
        if t == P.OUT:
            wanted: Tuple[int, ...] = (P.EXCITED, P.QUIET)
        else:
            wanted = causes.get(t, (P.NUCLEUS + 1, P.NUCLEUS + 2))
        at = next(k for k in range(9) if k != 4 and window[k] in wanted)
        pattern[at] = window[at]
        name = f"{_words(t)} next to {_words(window[at])} becomes {_words(new)}"
    out = np.zeros(9, dtype=int)
    out[4] = new
    return LocalRule(name, "", pattern.reshape(3, 3), out.reshape(3, 3), V)


def compiled_frames(grid: np.ndarray, laws: np.ndarray, limit: int) -> List[np.ndarray]:
    """Frames of the four cases, (time, case, row, column), from ``next_state``."""
    n = len(grid)
    r, ca, cb = seed_cells(n)
    g = np.stack([grid] * 4)
    g[:, r, ca], g[:, r, cb] = CASE_A, CASE_B
    frames = [g]
    while len(frames) <= limit:
        new = g.copy()
        for c, y, x in np.argwhere(g[:, 1:-1, 1:-1] != P.EMPTY) + (0, 1, 1):    # nothing happens at the edge
            new[c, y, x] = P.next_state(g[c, y - 1:y + 2, x - 1:x + 2].copy().reshape(-1), laws)
        if (new == g).all():
            break
        frames.append(new)
        g = new
    return frames


def rules_of(frames: Sequence[np.ndarray]) -> List[LocalRule]:
    """The rules behind all updates between the frames, in the order in which they first come up."""
    rules: Dict[bytes, LocalRule] = {}
    for before, after in zip(frames, frames[1:]):
        for c, y, x in np.argwhere(before != after):
            rule = rule_for(before[c, y - 1:y + 2, x - 1:x + 2].reshape(-1), int(after[c, y, x]))
            rules.setdefault(rule.input_grid.tobytes(), rule)
    return list(rules.values())


def run(grid: np.ndarray, rules: Sequence[Rule]) -> NeuralXORAutomaton:
    """The four cases until nothing changes, as in ``solution.run``."""
    n = len(grid)
    r, ca, cb = seed_cells(n)
    limit = 20 * n
    rule_set = SynchronousRuleSet(rules)
    automaton = NeuralXORAutomaton((n, n), rule_set, V, max_steps=limit, history_length=limit + 2,
                                   base_grid=grid.astype(int), seed_cells=((r, ca), (r, cb)))
    automaton._step_hooks = lambda: None                    # object lists are not needed, and slow
    while automaton.current_step < limit:
        automaton.step()
        if (automaton.history[-1] == automaton.history[-2]).all():
            automaton.history.pop()
            rule_set.updates.pop()
            break
    automaton.updates = rule_set.updates
    return automaton


def neurons(laws, types, wires, hidden: int) -> List[dict]:
    """
    What each neuron hears, its threshold and what it computes. ``necessary``: XOR breaks if the neuron always
    sends the same, whichever of the two it is.
    """
    names = ["A", "B"] + [f"neuron {j + 1}" for j in range(hidden)] + ["output neuron"]
    thresholds = laws[P.L_THRESHOLD:P.L_READ]
    sent = np.stack([P.fire(np.array([1 - laws[int(a == P.FALSE)], 1 - laws[int(b == P.FALSE)]]), thresholds, types, wires,
                            hidden) for a, b in zip(CASE_A, CASE_B)])
    whole = [P.answers(laws, types, wires, hidden, True, j, v) for j in range(hidden + 1) for v in (0, 1)]
    out = []
    for j in range(hidden + 1):
        code = tuple(int(v) for v in sent[:, 2 + j])
        out.append({
            "name": names[2 + j], "token": V(P.BODY + int(types[j])).name, "threshold": int(thresholds[types[j]]),
            "excited_by": [names[s] for s in range(3 + hidden) if wires[s, j] > 0],
            "inhibited_by": [names[s] for s in range(3 + hidden) if wires[s, j] < 0],
            "computes": FUNCTIONS.get(code, "never fires"), "necessary": max(whole[2 * j:2 * j + 2]) < 4,
        })
    return out


def check(solution, hidden: int) -> Tuple[NeuralXORAutomaton, List[LocalRule], Report]:
    """Run ``solution`` = (grid, laws, types, wires) in ``NeuralXORAutomaton`` and look for broken promises."""
    grid, laws, types, wires = solution
    n = len(grid)
    frames = compiled_frames(grid, laws, 20 * n)
    rules = rules_of(frames)
    ca = run(grid, rules)
    problems = []
    if not (grid == P.OUT).any():
        return ca, rules, Report(0, len(ca.history) - 1, neurons(laws, types, wires, hidden), ["no output pixel"])
    mine = np.stack([cases_of(f, n) for f in ca.history])
    if mine.shape[0] != len(frames) or (mine != np.stack(frames)).any():
        problems.append("the rules do not reproduce the physics")
    truth = np.isin(mine, (P.TRUE, P.FALSE)).sum(axis=(2, 3))
    if (truth[0] != 2).any() or (truth > 2).any() or (np.diff(truth, axis=0) > 1).any() or (truth[-1] > 1).any():
        problems.append("truth values multiply")
    r, a, b = seed_cells(n)
    axon = (grid == P.AXON)
    axon[r, [a, b]] = True
    if (np.isin(mine, AXONS) & ~axon).any():
        problems.append("a particle leaves the axon")
    still = grid != P.OUT
    still[r, [a, b]] = False
    if (mine[-1][:, still] != grid[still]).any():
        problems.append("something is left over after the answer")
    return ca, rules, Report(correct_cases(ca, grid), len(ca.history) - 1, neurons(laws, types, wires, hidden), problems)


SYMBOLS = {P.EMPTY: ".", P.TRUE: "T", P.FALSE: "F", P.INPUT: "I", P.AXON: "+", P.OUT: "O", P.NUCLEUS: "@", P.EXC: "e",
           P.INH: "i", P.HILL: "h", P.BODY: "1", P.BODY + 1: "2", P.BODY + 2: "3"}


def summarize(grid: np.ndarray, rules: Sequence[Rule], rep: Report, ca: NeuralXORAutomaton) -> str:
    """The initial grid of the first case, the answers, and what each neuron does."""
    n = len(grid)
    lines = ["".join(SYMBOLS[int(v)] for v in row) for row in cases_of(ca.history[0], n)[0]] + [""]
    out = tuple(np.argwhere(grid == P.OUT)[0])
    for (a, b), end in zip(CASES, cases_of(ca.history[-1], n)):
        lines.append(f"A={SYMBOLS[a]} B={SYMBOLS[b]}: output {SYMBOLS[int(end[out])]}")
    for h in rep.hidden:
        heard = " and ".join(p for p in (h["excited_by"] and "excited by " + ", ".join(h["excited_by"]),
                                         h["inhibited_by"] and "inhibited by " + ", ".join(h["inhibited_by"])) if p)
        lines.append(f"{h['name']}: {heard}, threshold {h['threshold']}: {h['computes']}"
                     + ("" if h["necessary"] else " (not necessary)"))
    lines.append(f"{len(rules)} local rules, settled after {rep.steps} steps")
    return "\n".join(lines)
