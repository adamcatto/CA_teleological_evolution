"""
Evolved solutions in the project's own automaton: a pixel grid plus a list of 3x3 ``LocalRule``s, run by
``NeuralXORAutomaton`` on the four input cases at once. Nothing here uses the compiled engine's simulator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..cellular_automata import NeuralXORAutomaton
from ..rule import LocalRule, Rule, RuleSet
from ..vocabulary import NeuralCellularAutomatonVocabulary as V
from . import engine

T, F = int(V.TRUE), int(V.FALSE)
CASES = ((T, F), (F, T), (T, T), (F, F))        # A, B in the automaton's order
CONDUCTORS = (int(V.SYNAPSE), int(V.INPUT_NEURON))
HIDDEN = tuple(int(t) for t in (V.HIDDEN_NEURON_1, V.HIDDEN_NEURON_2, V.HIDDEN_NEURON_3, V.HIDDEN_NEURON_4))

FUNCTIONS = {                                   # value in the four cases -> name
    "TFTF": "A", "FTTF": "B", "FTFT": "not A", "TFFT": "not B",
    "FFTF": "A and B", "TTTF": "A or B", "TTFT": "not (A and B)", "FFFT": "not (A or B)",
    "TFFF": "A and not B", "FTFF": "B and not A", "FTTT": "B or not A", "TFTT": "A or not B",
    "TTFF": "A xor B", "FFTT": "A xnor B",
}


class RecordingRuleSet(RuleSet):
    """
    ``RuleSet`` that notes every local update. ``updates[t]`` lists what turned frame t into frame t + 1
    as [rule index, row, column, window]: the 3x3 window (9 tokens, row by row) around the pixel at the
    moment the rule matched it. Rules apply in order, so a later rule sees what earlier ones wrote.

    ``frozen`` = (mask, value) makes the pixels under the mask take ``value`` whenever they are updated.
    """
    def __init__(self, rules: Sequence[Rule], frozen: Optional[Tuple[np.ndarray, int]] = None):
        super().__init__(rules)
        self.frozen = frozen
        self.updates: List[list] = []

    def apply(self, grid_array: np.ndarray) -> np.ndarray:
        g = grid_array
        step = []
        for k, rule in enumerate(self.rules):
            for i, j in np.argwhere(rule.matches(g)):
                step.append([k, int(i) + 1, int(j) + 1, g[i:i + 3, j:j + 3].reshape(-1).tolist()])
            before, g = g, rule.apply(g)
            if self.frozen is not None:
                mask, value = self.frozen
                g = np.where(mask & (g != before), value, g)
        self.updates.append(step)
        return g


def run(grid: np.ndarray, rules: Sequence[Rule], frozen: Optional[Tuple[np.ndarray, int]] = None) -> NeuralXORAutomaton:
    """
    Run the four cases until nothing changes, at most n steps. The returned automaton has the frames in
    ``history`` and the local updates between them in ``updates``. ``frozen`` = (n x n mask, value).
    """
    n = grid.shape[0]
    if frozen is not None:
        gap = np.zeros((3, n), dtype=bool)
        m = frozen[0]
        frozen = (np.vstack([m, gap, m, gap, m, gap, m]), frozen[1])
    recorder = RecordingRuleSet(rules, frozen)
    ca = NeuralXORAutomaton((n, n), recorder, base_grid=grid, max_steps=n, num_hidden_neuron_types=4)
    for _ in range(n):
        ca.step()
        if not recorder.updates[-1]:
            ca.history.pop()
            recorder.updates.pop()
            break
    ca.updates = recorder.updates
    return ca


def settled(ca: NeuralXORAutomaton) -> np.ndarray:
    """(4, n, n): last frame of each case."""
    return np.stack(ca.individual_grids)


def decode(genome: np.ndarray, n: int) -> Tuple[np.ndarray, List[LocalRule]]:
    """The initial grid and the explicit rules of a genome, without the rules that never match in a run."""
    grid, table = engine.split(genome, n)
    grid = grid.astype(int)
    rules = []
    for row in engine.expand(table).astype(int):
        out = np.zeros((3, 3), dtype=int)
        out[1, 1] = row[9]
        rules.append(LocalRule(f"{V(int(row[4])).name} -> {V(int(row[9])).name}", "", row[:9].reshape(3, 3).copy(), out, V))
    used = sorted({u[0] for step in run(grid, rules).updates for u in step})
    return grid, [rules[k] for k in used]


def rule_problems(rules: Sequence[Rule]) -> List[str]:
    """Rules that break the roles of the vocabulary, see ``engine.legal_rules``."""
    problems = []
    drives: Dict[int, Dict[int, List[int]]] = {}
    for r in rules:
        window, out = r.input_grid, r.output_grid
        centre, value = int(window[1, 1]), int(out[1, 1])
        nt, nf = int((window == T).sum()), int((window == F).sum())
        if (out != 0).sum() != 1 or value not in (T, F):
            problems.append(f"{r.name}: writes something else than a truth value to its centre")
        elif centre in (0, int(V.EMPTY), T, F, int(V.VERTICAL_BOUNDARY)):
            problems.append(f"{r.name}: updates a pixel that is not tissue")
        elif nt + nf == 0:
            problems.append(f"{r.name}: creates a truth value from nothing")
        elif centre in CONDUCTORS:
            if (nf if value == T else nt):
                problems.append(f"{r.name}: a conducting pixel changes the value")
        else:
            drives.setdefault(centre, {T: [], F: []})[value].append(nt - nf)
    for token, d in drives.items():
        if d[T] and d[F] and not (min(d[T]) > max(d[F]) or max(d[T]) < min(d[F])):
            problems.append(f"{V(token).name}: not a threshold function")
    return problems


def combining_pixels(ca: NeuralXORAutomaton, grid: np.ndarray, inverted: bool) -> List[Tuple[int, int]]:
    """
    Pixels with a value in all four cases that no single neighbour determined: none had the same value (or,
    with ``inverted``, always the opposite one) before them in all cases. There signals combine.
    """
    n = grid.shape[0]
    end = settled(ca)
    order = np.zeros((4, n, n), dtype=int)
    for k, (_, row, col, _) in enumerate(u for step in ca.updates for u in step):
        order[row // (n + 3), row % (n + 3), col] = k + 1
    found = []
    for y, x in np.argwhere((order > 0).all(axis=0)):
        around = [(yy, xx) for yy in (y - 1, y, y + 1) for xx in (x - 1, x, x + 1)]
        before = [end[:, q[0], q[1]] for q in around if (order[:, q[0], q[1]] < order[:, y, x]).all()]
        if not any((v == end[:, y, x]).all() or (inverted and (v == T + F - end[:, y, x]).all()) for v in before):
            found.append((int(y), int(x)))
    return found


def neurons(grid: np.ndarray) -> List[Tuple[int, np.ndarray]]:
    """Hidden neurons as (token, n x n mask), from left to right."""
    labels, count = engine.components(grid.astype(np.int8), grid.shape[0])
    found = [(int(grid[labels == i][0]), labels == i) for i in range(1, count + 1)]
    return sorted((f for f in found if f[0] in HIDDEN), key=lambda f: np.argwhere(f[1])[:, 1].mean())


@dataclass
class Report:
    correct: int                # cases in which the output pixel settles on the XOR value
    steps: int
    hidden: List[dict]          # per hidden neuron: token, top-left pixel, size, functions, computes, necessary
    problems: List[str]

    @property
    def features(self) -> List[dict]:
        """Hidden neurons that XOR depends on and in which signals combine, but not yet into XOR."""
        return [h for h in self.hidden if h["necessary"] and h["computes"] and not {"A xor B", "A xnor B"} & set(h["computes"])]


def check(grid: np.ndarray, rules: Sequence[Rule]) -> Report:
    out = tuple(np.argwhere(grid == V.OUTPUT_NEURON)[0])

    def correct(end):
        return sum(int(end[c][out]) == (T if a != b else F) for c, (a, b) in enumerate(CASES))

    ca = run(grid, rules)
    end = settled(ca)
    combining = combining_pixels(ca, grid, inverted=True)
    hidden = []
    for token, mask in neurons(grid):
        def functions(pixels):
            tables = {"".join("T" if v == T else "F" if v == F else "?" for v in end[:, y, x]) for y, x in pixels}
            return sorted(FUNCTIONS[t] for t in tables if "?" not in t and len(set(t)) == 2)

        names = functions(np.argwhere(mask))
        y, x = np.argwhere(mask)[0]
        hidden.append({
            "token": V(token).name, "row": int(y), "col": int(x), "pixels": int(mask.sum()),
            "functions": names,
            "computes": sorted(set(functions(p for p in combining if mask[p])) | ({"A xor B", "A xnor B"} & set(names))),
            "necessary": all(correct(settled(run(grid, rules, (mask, v)))) < 4 for v in (T, F)),
        })
    wires = [p for p in combining_pixels(ca, grid, inverted=False) if grid[p] in CONDUCTORS]
    problems = rule_problems(rules) + [f"pixel {p} is a wire that computes" for p in wires]
    return Report(correct(end), len(ca.history) - 1, hidden, problems)


SYMBOLS = {int(V.EMPTY): ".", T: "T", F: "F", int(V.INPUT_NEURON): "I", int(V.SYNAPSE): "+", int(V.OUTPUT_NEURON): "O"}
SYMBOLS.update({t: str(i + 1) for i, t in enumerate(HIDDEN)})


def summarize(grid: np.ndarray, rules: Sequence[Rule], rep: Report) -> str:
    """The initial grid next to the four settled grids, and what the hidden neurons compute."""
    end = settled(run(grid, rules))
    n = grid.shape[0]
    titles = ["initial grid"] + [f"A={'TF'[a == F]} B={'TF'[b == F]}" for a, b in CASES]
    lines = ["  ".join(t.ljust(n) for t in titles)]
    for y in range(n):
        lines.append("  ".join("".join(SYMBOLS[int(v)] for v in g[y]) for g in [grid, *end]))
    lines.append("")
    for h in rep.hidden:
        lines.append(f"{h['token']} at row {h['row']}, column {h['col']} ({h['pixels']} pixels)"
                     f"{'' if h['necessary'] else ', not necessary'}: "
                     + (f"computes {', '.join(h['computes'])}" if h["computes"] else f"passes on {', '.join(h['functions']) or 'nothing'}"))
    lines.append(f"{len(rules)} local rules, settled after {rep.steps} steps")
    return "\n".join(lines)
