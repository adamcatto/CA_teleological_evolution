"""
python -m pytest tests -q      (needs requirements-evolve.txt and pytest)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.neural import engine, rl  # noqa: E402
from backend.neural.solution import OUT, check, correct_cases, decode, explicit_rules, rule_problems, run  # noqa: E402
from backend.rule import AtomicRuleSet  # noqa: E402

N, SIZE = 16, 4


def episodes(theta, amount, win_only=False):
    """(genome, correct cases, decisions, reward) of sampled episodes."""
    buf = rl._part(rl.new_buffer(rl.CHUNKS * rl.most_decisions(N)), 0)
    engine.seed_rng(1)
    for _ in range(amount):
        genome = np.zeros(N * N + engine.RULES * engine.GENE, dtype=np.int8)
        buf[7][0] = 0
        correct = rl.play(theta, N, SIZE, buf, genome, False, win_only)
        yield genome, correct, int(buf[7][0]), buf[6][:buf[7][0]].copy()


@pytest.fixture(scope="module")
def trained():
    """(solved, episodes, network, genome, updates); seed 0 works with numba 0.68, others nearly always too."""
    updates = []
    return (*rl.train(rl.LearningConfig(grid_size=N), updates.append), updates)


def test_starts_from_nothing(trained):
    """No axon, neuron, output or rule before the first decision, and an untrained policy that is near uniform."""
    theta = rl.new_network(N, 0)
    buf = rl._part(rl.new_buffer(rl.CHUNKS * rl.most_decisions(N)), 0)
    rl.play(theta, N, SIZE, buf, np.zeros(N * N + engine.RULES * engine.GENE, dtype=np.int8), False, False)
    options = [bin(m).count("1") for m in buf[2][:buf[7][0]]]
    np.testing.assert_allclose(buf[4][:buf[7][0]], 1 / np.array(options), rtol=0.2)
    assert trained[4][0].solved == 0


def test_reward_is_the_outcome_in_the_automaton(trained):
    """The reward of all decisions of an episode is what ``NeuralXORAutomaton`` finds for its grid and rules."""
    seen = set()
    for win_only in (False, True):
        for theta in (rl.new_network(N, 0), trained[2]):
            for genome, correct, _, rewards in episodes(theta, 25, win_only):
                grid, genes = engine.split(genome, N)
                if (grid == OUT).any():
                    ca = run(grid.astype(int), explicit_rules(genes))
                    if len(ca.updates) < ca.max_steps:
                        assert correct == correct_cases(ca, grid)
                    else:                                   # one case never settles; the stacked grid then counts none
                        assert correct < 4
                else:
                    assert correct == 0
                assert (rewards == (correct == 4 if win_only else correct / 4)).all()
                seen.add(correct)
    assert {0, 4} <= seen


def test_every_episode_obeys_the_physics(trained):
    for theta in (rl.new_network(N, 3), trained[2]):
        for genome, _, decisions, _ in episodes(theta, 200):
            grid, genes = engine.split(genome, N)
            assert decisions <= rl.most_decisions(N)
            assert rule_problems(explicit_rules(genes)) == []
            if (grid == OUT).any() and genes.any():
                assert engine.viable(grid, N)


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    theta = rl.new_network(N, 0).astype(np.float64)
    buf = rl._part(rl.new_buffer(rl.CHUNKS * 5000), 0)
    engine.seed_rng(0)
    genome = np.zeros(N * N + engine.RULES * engine.GENE, dtype=np.int8)
    for _ in range(100):
        rl.play(theta.astype(np.float32), N, SIZE, buf, genome, False, False)
    total = buf[7][0]
    buf[6][:total] = rng.random(total)                      # returns that give every decision an advantage
    rows = np.arange(total)
    args = (N, buf, rows, 1.0, 0.2, 0.01, 0.5)
    grad = np.zeros_like(theta)
    rl.gradient(theta, *args, grad)
    big = np.argsort(-np.abs(grad))[:300]
    for i in rng.choice(big, 40, replace=False):
        up, down = theta.copy(), theta.copy()
        up[i] += 1e-3
        down[i] -= 1e-3
        numeric = (rl.gradient(up, *args, grad * 0) - rl.gradient(down, *args, grad * 0)) / 2e-3
        assert numeric == pytest.approx(grad[i], rel=0.05, abs=1e-5)


def test_learning_solves_xor(trained):
    solved, played, _, genome, updates = trained
    assert solved and updates[-1].solved >= 0.95
    grid, rules = decode(genome, N)
    rep = check(grid, rules)
    assert rep.correct == 4 and rep.problems == [] and rep.needed >= 1


def test_results_do_not_depend_on_threads():
    import numba

    cfg = rl.LearningConfig(grid_size=N, batch=512, max_episodes=1024)
    before = numba.get_num_threads()
    a = rl.train(cfg)[2]
    numba.set_num_threads(1)
    b = rl.train(cfg)[2]
    numba.set_num_threads(before)
    np.testing.assert_array_equal(a, b)


def test_fast_matching_finds_what_the_rules_match(trained):
    grid, rules = decode(trained[3], N)
    for frame in run(grid, rules).history:
        for rule in rules:
            expected = [tuple(p) for p in np.argwhere(rule.matches(frame))]
            assert AtomicRuleSet._matches(rule, frame) == expected
