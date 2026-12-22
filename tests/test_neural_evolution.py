"""
python -m pytest tests -q      (needs requirements-evolve.txt and pytest)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.neural import engine  # noqa: E402
from backend.neural.physics import CASES, SIGNALS, NeuralAutomaton, physics_violations  # noqa: E402
from backend.neural.search import EvolutionConfig, check, decode, run_attempt  # noqa: E402

T, F = SIGNALS
N = 16


def _evolved_genomes(count, seed=5):
    """Genomes from the middle of a run: working, half-working and broken networks."""
    engine.seed_rng(seed)
    ar = engine.new_archive()
    best, stats = np.zeros(engine.GENOME, dtype=np.int16), np.array([-9.0, 0, 0])
    engine.init_archive(*ar, N, 2, 300)
    engine.evolve_chunk(*ar, best, stats, N, 2, 20_000)
    rng = np.random.default_rng(seed)
    niches = rng.integers(0, ar[3][-1], count)
    return [ar[0][q, rng.integers(0, ar[2][q])].copy() for q in niches]


def test_compiled_simulator_matches_reference():
    signals = 0
    for g in _evolved_genomes(60):
        net = decode(g, N)
        rules = engine.legal_rules(g)
        tissue = [a.astype(np.int16) for a in (net.anatomy, net.owner, net.body)]
        for a, b, _ in CASES:
            for frozen in [None] + [(i, v) for i in net.hidden_ids for v in SIGNALS]:
                ref = NeuralAutomaton(net, a, b, frozen).run()
                k = (-1, 0) if frozen is None else frozen
                fast, steps = engine.simulate(g, rules, *tissue, a, b, *k, 500)
                assert steps == len(ref.history) - 1
                np.testing.assert_array_equal(fast, ref.grid)
                half, _ = engine.simulate(g, rules, *tissue, a, b, *k, steps // 2)
                np.testing.assert_array_equal(half, ref.history[steps // 2])
                signals += int(np.isin(ref.grid, SIGNALS).sum())
    assert signals > 10_000     # the comparison covered real activity


def test_evolved_rules_obey_the_physics():
    for g in _evolved_genomes(60, seed=6):
        assert physics_violations(decode(g, N).rules) == []


def test_a_single_neuron_cannot_be_given_xor():
    g = np.zeros(engine.GENOME, dtype=np.int16)
    for i, (nt, nf, out) in enumerate([(2, 0, F), (1, 1, T), (0, 2, F)]):
        o = engine.RULE_OFF + 10 * i
        g[o:o + 9] = engine.count_pattern(engine.OUT, nt, nf)
        g[o + 9] = out
    assert list(engine.legal_rules(g)) == [0, 1]    # the rule that would complete XOR is inert


def test_axons_of_different_neurons_never_touch():
    for g in _evolved_genomes(60, seed=7):
        net = decode(g, N)
        for y, x in np.argwhere(net.anatomy == engine.SYN):
            around = (slice(max(0, y - 1), y + 2), slice(max(0, x - 1), x + 2))
            others = (net.anatomy[around] == engine.SYN) & (net.owner[around] != net.owner[y, x])
            assert not others.any()


def test_contacts_shown_in_the_viewer_are_the_inputs_the_neurons_count():
    for g in _evolved_genomes(60, seed=8):
        net = decode(g, N)
        contacts = net.contacts()
        assert len(set(contacts)) == len(contacts)
        for i in net.names:
            inputs = [(y, x) for y, x, j in contacts if j == i and net.owner[y, x] != i]
            assert sorted(inputs) == (sorted(net.terminals(i)) if i > 1 else [])


def test_evolution_finds_a_neural_xor_reproducibly():
    cfg = EvolutionConfig(workers=1, polish_evals=4000)
    for seed in range(1, 6):
        res = run_attempt(seed, cfg)
        if res.solved:
            break
    assert res.solved
    rep = check(decode(res.genome, cfg.grid_size))
    assert rep.correct == 4 and rep.violations == []
    assert len(rep.causal) >= 2                     # no constant can stand in for a hidden neuron
    np.testing.assert_array_equal(run_attempt(res.seed, cfg).genome, res.genome)
