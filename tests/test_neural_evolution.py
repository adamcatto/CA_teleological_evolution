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
from backend.neural.solution import (  # noqa: E402
    CARRIERS, CASES, F, T, cases_of, check, decode, explicit_rules, neurons, rule_problems, run, run_problems,
)
from backend.rule import AtomicRuleSet, LocalRule, Rule, RuleSet  # noqa: E402
from backend.vocabulary import ParticleVocabulary as V  # noqa: E402

N, SIZE = 24, 4


@pytest.fixture(scope="module")
def genomes():
    """Genomes from the middle of a run: working, half-working and broken grids."""
    engine.seed_rng(5)
    ar = engine.new_archive(N)
    best, stats = np.zeros(N * N + engine.RULES * engine.GENE, dtype=np.int8), np.array([-9.0, 0, 0])
    engine.init_archive(*ar, N, SIZE, 3, 300)
    engine.evolve_chunk(*ar, best, stats, N, SIZE, 3, 40_000, 0.6)
    rng = np.random.default_rng(5)
    return [ar[0][q, rng.integers(0, ar[2][q])].copy() for q in rng.permutation(np.nonzero(ar[2])[0])[:40]]


def test_compiled_simulator_matches_the_automaton(genomes):
    moved = merged = answered = 0
    for g in genomes:
        grid, genes = engine.split(g, N)
        ca = run(grid.astype(int), explicit_rules(genes))
        for t in range(0, len(ca.history), 3):
            for c, (a, b) in enumerate(CASES):
                fast, _, _, merges, _, _ = engine.simulate(grid, genes, N, a, b, t)
                np.testing.assert_array_equal(fast, cases_of(ca.history[t], N)[c])
                moved += t > 0 and (fast == V.SYNAPSE_RECOVERING).any()
                merged += merges
                answered += np.isin(fast[grid == V.OUTPUT_NEURON], (T, F)).any()
    assert moved > 300 and merged > 100 and answered > 100      # the comparison covered real activity


def test_truth_values_never_multiply(genomes):
    """For every rule evolution can produce, and in every frame of the runs."""
    for g in genomes:
        grid, genes = engine.split(g, N)
        rules = explicit_rules(genes)
        assert rule_problems(rules) == []
        assert run_problems(run(grid.astype(int), rules), grid) == []


def test_the_checks_notice_broken_physics():
    def rule(centre, right, new_centre, new_right):
        pattern, out = np.zeros((3, 3), dtype=int), np.zeros((3, 3), dtype=int)
        pattern[1, 1:], out[1, 1:] = (centre, right), (new_centre, new_right)
        return LocalRule("r", "", pattern, out, V)

    p, q, axon, trail = V.PARTICLE_1, V.PARTICLE_2, V.SYNAPSE, V.SYNAPSE_RECOVERING
    assert rule_problems([rule(p, axon, trail, p)]) == []
    assert "creates" in rule_problems([rule(p, axon, p, p)])[0]
    assert "without a hidden neuron" in rule_problems([rule(p, axon, trail, q)])[0]
    assert "outside the axon" in rule_problems([rule(p, V.EMPTY, trail, p)])[0]
    assert "outside the output" in rule_problems([rule(p, axon, trail, T)])[0]
    copying = [rule(T, axon, 0, T)]                             # the old kind of rule: truth values spread
    engine.seed_rng(0)
    grid = engine.split(engine.random_genome(N, SIZE), N)[0].astype(int)
    r, ca, _ = engine.seed_cells(N)
    grid[r, ca + 1:ca + 3] = axon
    assert run_problems(run(grid, copying), grid)


def test_an_update_happens_as_a_whole_or_not_at_all():
    """Two particles want the same axon pixel: one gets it, the other stays."""
    p, axon, trail = int(V.PARTICLE_1), int(V.SYNAPSE), int(V.SYNAPSE_RECOVERING)
    right = LocalRule("right", "", np.array([[0, 0, 0], [0, p, axon], [0, 0, 0]]), np.array([[0, 0, 0], [0, trail, p], [0, 0, 0]]))
    left = LocalRule("left", "", np.fliplr(right.input_grid), np.fliplr(right.output_grid))
    grid = np.full((5, 7), int(V.EMPTY))
    grid[2, 2:5] = p, axon, p
    rules = AtomicRuleSet([right, left])
    after = rules.apply(grid)
    assert after[2, 2:5].tolist() == [trail, p, p]
    assert [u[:3] for u in rules.updates[0]] == [[0, 2, 2]]


def test_recorded_updates_explain_every_change(genomes):
    for g in genomes[:15]:
        grid, rules = decode(g, N)
        ca = run(grid, rules)
        assert len(ca.updates) == len(ca.history) - 1
        for before, after, step in zip(ca.history, list(ca.history)[1:], ca.updates):
            replay = before.copy()
            for k, row, col, window in step:
                np.testing.assert_array_equal(before[row - 1:row + 2, col - 1:col + 2].reshape(-1), window)
                out = rules[k].output_grid
                replay[row - 1:row + 2, col - 1:col + 2][out != 0] = out[out != 0]
            np.testing.assert_array_equal(replay, after)


def test_grids_respect_the_limits(genomes):
    for g in genomes:
        grid = engine.split(g, N)[0]
        assert not np.isin(grid, CARRIERS).any()                # the two inputs are written by the automaton
        assert (grid == V.OUTPUT_NEURON).sum() == 1 and (grid == V.INPUT_NEURON).sum() == 2
        bodies = neurons(grid)
        for i, (_, mask) in enumerate(bodies):
            assert mask.sum() == SIZE * SIZE - 4
            for _, other in bodies[:i]:
                gap = np.abs(np.argwhere(mask)[:, None] - np.argwhere(other)[None]).max(axis=2).min()
                assert gap > 2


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
    for seed in range(211, 240):                            # 211 works with numba 0.68
        res = run_attempt(seed, cfg)
        if res.solved:
            break
    assert res.solved
    grid, rules = decode(res.genome, N)
    rep = check(grid, rules)
    assert rep.correct == 4 and rep.problems == [] and rep.needed >= 2
    np.testing.assert_array_equal(run_attempt(res.seed, cfg).genome, res.genome)
