"""
python -m pytest tests -q      (needs requirements-evolve.txt and pytest)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.neural import engine  # noqa: E402
from backend.neural.search import EvolutionConfig, run_attempt  # noqa: E402
from backend.neural.solution import CASES, F, T, check, decode, neurons, run, settled  # noqa: E402
from backend.rule import LocalRule, Rule, RuleSet  # noqa: E402
from backend.vocabulary import NeuralCellularAutomatonVocabulary as V  # noqa: E402

N = 16


@pytest.fixture(scope="module")
def genomes():
    """Genomes from the middle of a run: working, half-working and broken grids."""
    engine.seed_rng(5)
    ar = engine.new_archive(N)
    best, stats = np.zeros(N * N + engine.RULES * engine.RULE_LEN, dtype=np.int8), np.array([-9.0, 0, 0])
    engine.init_archive(*ar, N, 3, 2, 300)
    engine.evolve_chunk(*ar, best, stats, N, 3, 2, 20_000, 0.6)
    rng = np.random.default_rng(5)
    return [ar[0][q, rng.integers(0, ar[2][q])].copy() for q in rng.integers(0, ar[3][-1], 25)]


def _fast(g, case, steps=N, label=0, value=0):
    grid, rules = engine.split(g, N)
    lab, _ = engine.components(grid, N)
    a, b = CASES[case]
    return engine.simulate(grid, engine.pack(engine.expand(rules)), N, a, b, steps, lab, label, value)


def test_compiled_simulator_matches_the_automaton(genomes):
    signals = 0
    for g in genomes:
        grid, rules = decode(g, N)
        ca = run(grid, rules)
        for t in (len(ca.history) // 2, len(ca.history) - 1):
            for c in range(4):
                fast = _fast(g, c, t)[0]
                np.testing.assert_array_equal(fast, ca.history[t][c * (N + 3):c * (N + 3) + N])
                signals += int(np.isin(fast, (T, F)).sum())
    assert signals > 3_000      # the comparison covered real activity


def test_freezing_a_neuron_matches_the_automaton(genomes):
    frozen = 0
    for g in genomes[:15]:
        grid, rules = decode(g, N)
        lab, _ = engine.components(grid.astype(np.int8), N)
        for _, mask in neurons(grid):
            # all rules, not only the ones that match without the lesion
            full = [LocalRule("", "", r[:9].reshape(3, 3), np.pad([[r[9]]], 1), V) for r in engine.expand(engine.split(g, N)[1]).astype(int)]
            for value in (T, F):
                end = settled(run(grid, full, (mask, value)))
                for c in range(4):
                    np.testing.assert_array_equal(_fast(g, c, N, lab[mask][0], value)[0], end[c])
                frozen += int(np.isin(end[:, mask], (T, F)).sum())
    assert frozen > 200


def test_recorded_updates_explain_every_change(genomes):
    for g in genomes[:15]:
        grid, rules = decode(g, N)
        ca = run(grid, rules)
        assert len(ca.updates) == len(ca.history) - 1
        for before, after, step in zip(ca.history, list(ca.history)[1:], ca.updates):
            replay, previous = before.copy(), None
            for k, row, col, window in step:
                if k != previous:                           # all matches of one rule happen at once
                    seen, previous = replay.copy(), k
                np.testing.assert_array_equal(seen[row - 1:row + 2, col - 1:col + 2].reshape(-1), window)
                assert replay[row, col] != after[row, col]
                replay[row, col] = rules[k].output_grid[1, 1]
            np.testing.assert_array_equal(replay, after)


def test_rules_and_grids_respect_the_limits(genomes):
    for g in genomes:
        grid, rules = decode(g, N)
        assert check(grid, rules).problems == []            # legal rules, and no wire that computes
        assert (grid == V.OUTPUT_NEURON).sum() == 1 and (grid == V.INPUT_NEURON).sum() >= 4
        for _, mask in neurons(grid):
            assert mask.sum() >= 9
            y, x = np.argwhere(mask).T
            assert mask[y.min():y.min() + 3].any(axis=0).sum() >= 3
            near = np.zeros_like(mask)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    near[y + dy, x + dx] = True
            assert set(np.unique(grid[near & ~mask])) <= {V.EMPTY, V.SYNAPSE}    # neurons do not touch


def test_no_pixel_can_look_xor_up():
    table = np.zeros((engine.RULES, engine.RULE_LEN), dtype=np.int8)
    for r, (a, b, out) in enumerate([(T, T, F), (F, F, F), (T, F, T)]):
        table[r] = [a, 0, 0, 0, V.OUTPUT_NEURON, 0, b, 0, 0, out]
    assert list(engine.legal_rules(table)) == [0, 1]        # the rule that would complete XOR is inert


def test_ignore_is_a_wildcard_only_in_local_rules():
    grid = np.full((5, 5), int(V.EMPTY))
    grid[2, 1], grid[2, 2] = T, V.SYNAPSE
    pattern, out = np.zeros((3, 3), dtype=int), np.zeros((3, 3), dtype=int)
    pattern[1, 0], pattern[1, 1], out[1, 1] = T, V.SYNAPSE, T
    changed = LocalRule("", "", pattern, out).apply(grid)
    assert [tuple(p) for p in np.argwhere(changed != grid)] == [(2, 2)] and changed[2, 2] == T
    np.testing.assert_array_equal(Rule("", "", pattern, out).apply(grid), grid)
    exact = Rule("", "", grid[1:4, 1:4].copy(), np.full((3, 3), F))
    assert (exact.apply(grid)[1:4, 1:4] == F).all()
    maps = RuleSet([exact, LocalRule("", "", pattern, out)]).all_match_maps(grid)
    assert [tuple(p) for p in np.argwhere(maps)] == [(0, 1, 1), (1, 1, 1)]


def test_evolution_solves_xor_reproducibly():
    cfg = EvolutionConfig(workers=1, polish_evals=4000)
    for seed in range(105, 165):                            # 105 works with the random generator of numba 0.60+
        res = run_attempt(seed, cfg)
        if res.solved:
            break
    assert res.solved
    grid, rules = decode(res.genome, N)
    rep = check(grid, rules)
    assert rep.correct == 4 and rep.problems == [] and len(rep.features) >= 2
    assert len(rules) <= 64 and rep.steps <= 16
    np.testing.assert_array_equal(run_attempt(res.seed, cfg).genome, res.genome)
