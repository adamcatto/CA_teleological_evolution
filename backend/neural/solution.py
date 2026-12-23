"""
Evolved solutions in the project's own automaton: a pixel grid plus a list of 3x3 ``LocalRule``s, run by
``NeuralXORAutomaton`` on the four input cases at once. Nothing here uses the compiled simulator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from ..cellular_automata import NeuralXORAutomaton
from ..rule import AtomicRuleSet, LocalRule, Rule
from ..vocabulary import ParticleVocabulary as V
from . import engine

T, F = int(V.TRUE), int(V.FALSE)
CASES = ((T, F), (F, T), (T, T), (F, F))        # A, B in the automaton's order
TRUTH = (T, F)
PARTICLES = (int(V.PARTICLE_1), int(V.PARTICLE_2), int(V.PARTICLE_3), int(V.PARTICLE_4))
CARRIERS = TRUTH + PARTICLES
HIDDEN = (int(V.HIDDEN_NEURON_1), int(V.HIDDEN_NEURON_2), int(V.HIDDEN_NEURON_3), int(V.HIDDEN_NEURON_4))
AXON, TRAIL, OUT = int(V.SYNAPSE), int(V.SYNAPSE_RECOVERING), int(V.OUTPUT_NEURON)


def run(grid: np.ndarray, rules: Sequence[Rule]) -> NeuralXORAutomaton:
    """
    Run the four cases until nothing changes, at most 3 n steps. The returned automaton has the frames in
    ``history`` and the local updates between them in ``updates``.
    """
    n = grid.shape[0]
    r, ca, cb = engine.seed_cells(n)
    rule_set = AtomicRuleSet(rules)
    ca_ = NeuralXORAutomaton((n, n), rule_set, V, max_steps=3 * n, history_length=3 * n + 2, base_grid=grid,
                             seed_cells=((r, ca), (r, cb)))
    while ca_.current_step < ca_.max_steps:
        ca_.step()
        if (ca_.history[-1] == ca_.history[-2]).all():      # settled: drop the idle step
            ca_.history.pop()
            rule_set.updates.pop()
            break
    ca_.updates = rule_set.updates
    return ca_


def cases_of(frame: np.ndarray, n: int) -> np.ndarray:
    """(4, n, n): the four cases of a stacked frame."""
    return np.stack([frame[c * (n + 3):c * (n + 3) + n] for c in range(4)])


def _rule_name(pattern: np.ndarray, out: np.ndarray) -> str:
    """What a rule does, in words."""
    short = lambda t: V(int(t)).name.replace("PARTICLE_", "P").replace("HIDDEN_NEURON_", "neuron ")
    centre = int(pattern[1, 1])
    body = [t for t in pattern.reshape(-1) if t in HIDDEN]
    near = f" at {short(body[0])}" if body else ""
    moved = [(int(a), int(b)) for k, (a, b) in enumerate(zip(pattern.reshape(-1), out.reshape(-1))) if b and k != 4]
    if centre == TRAIL:
        return "axon recovers"
    if not moved:
        return f"{short(centre)} waits{near}"
    was, becomes = moved[0]
    if was in PARTICLES:
        return f"{short(centre)} + {short(was)} merge into {short(out[1, 1])}{near}"
    if centre in TRUTH:
        return f"{short(centre)} leaves as {short(becomes)}"
    if was == OUT:
        return f"{short(centre)} arrives: output {short(becomes)}"
    return f"{short(centre)} moves" if becomes == centre else f"{short(centre)} becomes {short(becomes)}{near}"


def explicit_rules(genes: np.ndarray) -> List[LocalRule]:
    return [LocalRule(_rule_name(p, o), "", p, o, V) for p, o in zip(*engine.expand(genes))]


def decode(genome: np.ndarray, n: int) -> Tuple[np.ndarray, List[LocalRule]]:
    """The initial grid and the explicit rules of a genome, without the rules that never apply in a run."""
    grid, genes = engine.split(genome, n)
    grid, rules = grid.astype(int), explicit_rules(genes)
    used = sorted({u[0] for step in run(grid, rules).updates for u in step})
    return grid, [rules[k] for k in used]


def rule_problems(rules: Sequence[Rule]) -> List[str]:
    """
    Rules that break the physics. As ``AtomicRuleSet`` applies a rule as a whole or not at all, what holds
    for every rule holds for every run.
    """
    problems = []
    for r in rules:
        before, after = r.input_grid.reshape(-1).astype(int), r.output_grid.reshape(-1).astype(int)
        written = [(int(a), int(b)) for a, b in zip(before, after) if b != 0]
        blank = [a for a, _ in written if a == 0]
        n_in = sum(a in CARRIERS for a, _ in written)
        n_out = sum(b in CARRIERS for _, b in written)
        types_in = {a for a, _ in written if a in PARTICLES}
        types_out = {b for _, b in written if b in PARTICLES}
        if blank:
            problems.append(f"{r.name}: overwrites a pixel it has not looked at")
        if n_out > n_in:
            problems.append(f"{r.name}: creates a truth value or particle")
        for a, b in written:
            if b in TRUTH and a != OUT:
                problems.append(f"{r.name}: writes a truth value outside the output pixel")
            if b in PARTICLES and a not in PARTICLES + (AXON,):
                problems.append(f"{r.name}: puts a particle outside the axon")
            if a in HIDDEN + (int(V.EMPTY), int(V.INPUT_NEURON), int(V.VERTICAL_BOUNDARY)):
                problems.append(f"{r.name}: changes {V(a).name}")
        if types_in and types_out and (types_in != types_out or n_out < n_in) and not np.isin(before, HIDDEN).any():
            problems.append(f"{r.name}: computes without a hidden neuron")
    return problems


def run_problems(ca: NeuralXORAutomaton, grid: np.ndarray) -> List[str]:
    """The same physics, read off the frames of a run."""
    n = grid.shape[0]
    problems = []
    frames = np.stack([cases_of(f, n) for f in ca.history])             # (time, case, row, column)
    truth = np.isin(frames, TRUTH).sum(axis=(2, 3))
    carriers = np.isin(frames, CARRIERS).sum(axis=(2, 3))
    if (truth[0] != 2).any() or (truth > 2).any():
        problems.append("a grid does not start with two truth values, or gets more than two")
    if (np.diff(carriers, axis=0) > 0).any():
        problems.append("truth values and particles multiply")
    if (np.isin(frames, PARTICLES) & (grid != AXON)).any():
        problems.append("a particle leaves the axon")
    if (np.isin(frames[1:], TRUTH) & (grid != OUT) & ~np.isin(frames[:-1], TRUTH)).any():
        problems.append("a truth value appears outside the output pixel")
    return problems


def correct_cases(ca: NeuralXORAutomaton, grid: np.ndarray) -> int:
    """Cases that end with the XOR value at the output pixel as the only truth value or particle."""
    n = grid.shape[0]
    out = tuple(np.argwhere(grid == OUT)[0])
    if len(ca.updates) >= ca.max_steps:                                 # still going
        return 0
    return sum(int(end[out]) == (T if a != b else F) and int(np.isin(end, CARRIERS).sum()) == 1
               for end, (a, b) in zip(cases_of(ca.history[-1], n), CASES))


def neurons(grid: np.ndarray) -> List[Tuple[int, np.ndarray]]:
    """Hidden neurons as (token, n x n mask), from top to bottom."""
    labels, count = engine.components(grid.astype(np.int8), grid.shape[0])
    return [(int(grid[labels == i][0]), labels == i) for i in range(1, count + 1)]


@dataclass
class Report:
    correct: int                # cases with the right answer
    steps: int
    hidden: List[dict]          # per hidden neuron: token, top-left pixel, what happens at it, necessary
    problems: List[str]

    @property
    def needed(self) -> int:
        return sum(h["necessary"] for h in self.hidden)


def check(grid: np.ndarray, rules: Sequence[Rule]) -> Report:
    n = grid.shape[0]
    ca = run(grid, rules)
    hidden = []
    for token, mask in neurons(grid):
        does = set()
        for k, row, col, _ in (u for step in ca.updates for u in step):
            r, c = row % (n + 3), col
            if mask[r - 1:r + 2, c - 1:c + 2].any() and token in rules[k].input_grid:
                does.add(rules[k].name.split(" at ")[0])
        without = np.where(mask, int(V.EMPTY), grid)
        y, x = np.argwhere(mask).min(axis=0)
        hidden.append({"token": V(token).name, "row": int(y), "col": int(x), "does": sorted(does),
                       "necessary": correct_cases(run(without, rules), without) < 4})
    return Report(correct_cases(ca, grid), len(ca.history) - 1, hidden, rule_problems(rules) + run_problems(ca, grid))


SYMBOLS = {int(V.EMPTY): ".", T: "T", F: "F", int(V.INPUT_NEURON): "I", AXON: "+", TRAIL: "-", OUT: "O"}
SYMBOLS.update({t: str(i + 1) for i, t in enumerate(HIDDEN)})
SYMBOLS.update({t: "abcd"[i] for i, t in enumerate(PARTICLES)})


def summarize(grid: np.ndarray, rules: Sequence[Rule], rep: Report) -> str:
    """The initial grid of the first case, the answers, and what happens at the hidden neurons."""
    ca = run(grid, rules)
    n = grid.shape[0]
    lines = ["".join(SYMBOLS[int(v)] for v in row) for row in cases_of(ca.history[0], n)[0]]
    out = tuple(np.argwhere(grid == OUT)[0])
    lines.append("")
    for (a, b), end in zip(CASES, cases_of(ca.history[-1], n)):
        lines.append(f"A={SYMBOLS[a]} B={SYMBOLS[b]}: output {SYMBOLS[int(end[out])]}")
    for h in rep.hidden:
        lines.append(f"{h['token']} at row {h['row']}, column {h['col']}{'' if h['necessary'] else ', not necessary'}: "
                     + ("; ".join(h["does"]) or "nothing"))
    lines.append(f"{len(rules)} local rules, settled after {rep.steps} steps")
    return "\n".join(lines)
