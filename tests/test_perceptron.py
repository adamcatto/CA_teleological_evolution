import itertools

import numpy as np

from backend.neural import perceptron as P
from backend.neural.engine import CASE_A, CASE_B, TARGET
from backend.neural.perceptron_solution import check
from backend.neural.ppo import gradient, new_buffer, new_network, part

N = 24


def episodes(hidden, seed, count, layers=()):
    """Grids, laws and wirings made by an untrained network, those with some wiring."""
    sizes = P.head_sizes(N)
    level = P.PerceptronConfig(hidden=hidden, layers=layers).level
    theta = new_network(P.num_features(N), sizes, seed)
    buf = part(new_buffer(8 * 4000, P.ACTIVE), 0)
    made = 0
    while made < count:
        buf[7][0] = 0
        out = P.blank(N)
        correct, share = P.play(theta, N, hidden, level, sizes, buf, *out, False, 0.2, 0.5, 0.25)
        if share > 0:
            made += 1
            yield correct, out


def test_wiring_and_automaton_agree():
    """The shortcut used while learning gives the answers that the pixels give."""
    kinds = set()
    for hidden in (1, 3, 4, 6):
        for correct, (grid, laws, types, wires) in episodes(hidden, hidden, 150):
            right = 0
            for c in range(4):
                g, _, settled = P.simulate(grid, laws, N, CASE_A[c], CASE_B[c], 20 * N)
                right += settled and bool((grid == P.OUT).any()) and g[grid == P.OUT][0] == TARGET[c]
            assert right == correct
            kinds.add(correct)
    assert {0, 2} <= kinds


def test_rules_reproduce_the_physics():
    """Explicit 3x3 rules in NeuralXORAutomaton: same frames, no stray particles, truth values do not multiply."""
    checked = 0
    for correct, solution in episodes(4, 7, 60):
        if not (solution[0] == P.OUT).any():
            continue
        _, _, rep = check(solution, 4)
        assert rep.correct == correct
        assert [p for p in rep.problems if p != "something is left over after the answer"] == []
        checked += 1
    assert checked > 5


def test_anatomy():
    """Exactly the specified neurons, all of the same shape, and no direct way from an input to the output neuron."""
    for _, (grid, _, types, wires) in episodes(4, 3, 60):
        nuclei = np.argwhere(grid == P.NUCLEUS)
        assert len(nuclei) == 5
        for y, x in nuclei:
            ring = np.delete(grid[y - 1:y + 2, x - 1:x + 2].reshape(-1), 4)
            assert np.isin(ring, [P.BODY, P.BODY + 1, P.BODY + 2, P.EXC, P.INH, P.HILL]).all()
        assert (wires[:2, 4] == 0).all()


def test_strict_layers():
    """With layers 2, 2 every synapse leads to the next layer. Without them, some do not."""
    allowed = np.zeros((P.SOURCES, P.MOST_BODIES), dtype=bool)
    allowed[0:2, 0:2] = allowed[2:4, 2:4] = allowed[4:6, 4] = True
    astray = {layers: sum((wires[~allowed] != 0).sum() for _, (_, _, _, wires) in episodes(4, 5, 60, layers))
              for layers in ((2, 2), ())}
    assert astray[2, 2] == 0 and astray[()] > 0


def test_one_layer_is_not_enough():
    """No choice of synapses, thresholds and laws computes XOR with one hidden neuron, but some do with two."""
    found = {1: 0, 2: 0}
    for hidden in found:
        links = [(s, j) for j in range(hidden) for s in range(2 + j)] + [(2 + j, hidden) for j in range(hidden)]
        types = np.arange(P.MOST_BODIES) % P.TYPES
        for signs in itertools.product((-1, 0, 1), repeat=len(links)):
            wires = np.zeros((P.SOURCES, P.MOST_BODIES), dtype=np.int8)
            for (s, j), w in zip(links, signs):
                wires[s, j] = w
            for thresholds in itertools.product(range(3), repeat=hidden + 1):
                for ends in itertools.product((0, 1), repeat=4):
                    laws = np.array(ends[:2] + thresholds + (0,) * (2 - hidden) + ends[2:])
                    found[hidden] += P.answers(laws, types, wires, hidden, True) == 4
    assert found[1] == 0 and found[2] > 0


def test_gradient():
    sizes = P.head_sizes(N)
    f = P.num_features(N)
    theta = new_network(f, sizes, 0)
    buf = part(new_buffer(8 * 4000, P.ACTIVE), 0)
    P.play(theta, N, 4, np.zeros(0, dtype=np.int64), sizes, buf, *P.blank(N), False, 0.2, 0.5, 0.25)
    rows = np.arange(buf[7][0])
    buf[6][rows] = np.linspace(0, 1, len(rows))
    entropy = np.linspace(0.01, 0.1, len(sizes))
    rng = np.random.default_rng(0)
    theta = theta + rng.normal(0, 0.02, len(theta)).astype(np.float32)
    args = (f, sizes, buf, rows, 1.0, 0.2, entropy, 0.5)
    grad = np.zeros_like(theta)
    gradient(theta, *args, grad)
    way = grad / np.sqrt((grad * grad).sum())
    step = 1e-2
    up, down = (gradient(theta + s * step * way, *args, np.zeros_like(theta)) for s in (1, -1))
    assert np.isclose((up - down) / (2 * step), np.sqrt((grad * grad).sum()), rtol=0.05)
