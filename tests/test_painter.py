import numpy as np

from backend.neural import painter as Q
from backend.neural import perceptron as P
from backend.neural.painter_net import CHUNKS, MOST_OPTIONS, WIDTH, forward, gradient, policy, views
from backend.neural.painter_solution import check

# A grid that a trained network painted, with its laws
PAINTED = """
........................
...11eI++........I......
...1@eT..++111..+F......
...h11.....e@i+++.......
....+......h11...+......
...+.......++.....+.....
....+.....++.......+....
.....+...+..+.....+.....
.....ee1+....+111+......
.....1@i......i@i.......
.....h11......h33.......
.....++........+........
.......+......+.........
........+....+..........
.........e11+...........
.........1@e............
.........h11............
.........+..............
..........+.............
...........+............
............+...........
............O...........
........................
........................
"""
SYMBOLS = {".": P.EMPTY, "T": P.TRUE, "F": P.TRUE, "I": P.INPUT, "+": P.AXON, "O": P.OUT, "@": P.NUCLEUS, "e": P.EXC,
           "i": P.INH, "h": P.HILL, "1": P.BODY, "2": P.BODY + 1, "3": P.BODY + 2}
GRID = np.array([[SYMBOLS[c] for c in row] for row in PAINTED.split()], dtype=np.int8)
LAWS = np.array([0, 1, 1, 0, 0, 1, 0])


def read(grid, laws):
    facts = np.zeros(Q.FACTS)
    Q.read(grid, laws, Q.Rewards(), Q.new_reading(), facts)
    return facts


def test_painted_grid_computes_xor():
    """In NeuralXORAutomaton with explicit 3x3 rules, and by reading the wiring."""
    _, _, rep = check(GRID, LAWS)
    assert rep.correct == 4 and not rep.problems
    assert len(rep.hidden) == 5 and sum(h["necessary"] for h in rep.hidden) >= 3
    assert read(GRID, LAWS)[Q.RIGHT] == 4


def test_reading_never_claims_too_much():
    """If the wiring says that XOR is solved, the pixels agree, also after random changes to the grid."""
    rng, claimed, refuted = np.random.default_rng(0), 0, 0
    for _ in range(150):
        grid = GRID.copy()
        for y, x in rng.integers(0, Q.N, (3, 2)):
            if grid[y, x] not in (P.TRUE, P.OUT):
                grid[y, x] = rng.choice(Q.PALETTE)
        right = check(grid, LAWS, examine=False)[2].correct
        if read(grid, LAWS)[Q.RIGHT] == 4:
            claimed += 1
            assert right == 4
        else:
            refuted += right < 4
    assert claimed > 30 and refuted > 10


def test_starts_blank_and_keeps_the_fixed_pixels():
    grids, laws, facts, buf = Q.play(Q.untrained(0), 16, 0, Q.PainterConfig())
    fixed = [(2, 6), (2, 17), Q.OUTPUT]
    for grid in grids:
        assert [int(grid[at]) for at in fixed] == [P.TRUE, P.TRUE, P.OUT]
        assert (grid == P.OUT).sum() == 1 and (grid == P.TRUE).sum() == 2
    assert ((buf[1] == Q.PAINT) & (np.arange(Q.LONGEST) < buf[6][:, None])).sum() == 16 * 300
    assert not (facts[:, Q.RIGHT] == 4).any()


def test_rewards_add_up_to_the_score():
    """What an episode earns is the score of its final grid minus that of the blank one."""
    cfg = Q.PainterConfig(discount=1.0, trace=1.0)
    _, laws, facts, buf = Q.play(Q.untrained(1), 8, 5, cfg)
    r, ca, cb = P.seed_cells(Q.N)
    blank = np.full((Q.N, Q.N), P.EMPTY, dtype=np.int8)
    blank[r, [ca, cb]], blank[Q.OUTPUT] = P.TRUE, P.OUT
    for e in range(8):
        assert np.isclose(buf[5][e, 0], facts[e, Q.SCORE] - read(blank, laws[e])[Q.SCORE], atol=1e-2)


def test_same_seed_same_grids():
    cfg = Q.PainterConfig(batch=8, max_episodes=24)
    runs = []
    for _ in range(2):
        seen = []
        Q.train(cfg, lambda u: seen.append(u.grids.copy()))
        runs.append(np.stack(seen))
    assert runs[0].shape == (3, 8, Q.N, Q.N) and (runs[0] == runs[1]).all()


def test_grpo_compares_within_groups():
    """Groups begin alike. Advantages have mean 0 in each group; as published, they are the same for a whole episode."""
    shape = (64, Q.LONGEST)
    grids, laws = np.empty((64, Q.N, Q.N), dtype=np.int8), np.empty((64, Q.LAWS), dtype=np.int64)
    facts = np.zeros((64, Q.FACTS))
    for steps in (False, True):
        buf = Q.new_buffer(64)
        Q.paint_batch(Q.untrained(0), 7, 32, 300, Q.Rewards(), 1.0, 1.0, Q.NO_HABIT, 0.0, grids, laws, facts, buf)
        assert buf[5].shape == shape and len({g.tobytes() for g in grids}) > 60
        for first in (0, 32):
            place = buf[0][first:first + 32, 0]
            assert all(set(f[(f >= Q.F_ROW) & (f < Q.F_NUCLEUS)]) == set(place[0][(place[0] >= Q.F_ROW) & (place[0] < Q.F_NUCLEUS)])
                       for f in (row[:list(row).index(-1)] for row in place))
        Q.compare(buf, 32, steps)
        assert all((buf[4][e, :m] == 0).all() for e, m in enumerate(buf[6]))
        for first in (0, 32):
            score = facts[first:first + 32, Q.SCORE]
            if steps:                                       # all have the same number of paint decisions and the laws
                assert np.allclose(buf[5][first:first + 32, 0].mean(), 0, atol=1e-4)
                every = np.concatenate([buf[5][e, :buf[6][e]] for e in range(first, first + 32)])
                assert np.isclose((every ** 2).mean(), 1, atol=1e-3)
            else:
                for i in range(32):
                    row = buf[5][first + i, :buf[6][first + i]]
                    assert np.allclose(row, (score[i] - score.mean()) / score.std(), atol=1e-2)


def test_structure_penalty_is_the_distance_to_the_last_batch():
    """What an episode earns in addition is how much nearer to the last batch its grid is than a blank one."""
    grids, laws = np.empty((16, Q.N, Q.N), dtype=np.int8), np.empty((16, Q.LAWS), dtype=np.int64)
    facts, earned = np.zeros((16, Q.FACTS)), []
    habit = Q.habits(Q.play(Q.untrained(0), 64, 0, Q.PainterConfig())[0])
    assert habit.min() >= 0 and habit.sum(axis=2).max() < 1 + 1e-5
    for stay in (0.0, 0.5):
        buf = Q.new_buffer(16)
        Q.paint_batch(Q.untrained(0), 7, 1, 300, Q.Rewards(), 1.0, 1.0, habit, stay, grids, laws, facts, buf)
        earned.append(buf[5][:, 0].copy())
    for e, grid in enumerate(grids):
        nearer = sum(habit[y, x, list(Q.PALETTE).index(grid[y, x])] - habit[y, x, 0]
                     for y, x in np.ndindex(Q.N, Q.N) if grid[y, x] in Q.PALETTE)
        assert np.isclose(earned[1][e] - earned[0][e], 0.5 * nearer, atol=1e-2)


def test_every_algorithm_learns_from_a_batch():
    for options in (dict(algorithm="grpo"), dict(algorithm="grpo-steps"), dict(algorithm="ppo-total"), dict(kl=0.5), dict(structure=0.1), dict(algorithm="grpo", kl=0.5)):
        cfg = Q.PainterConfig(batch=32, group=8, max_episodes=96, **options)
        theta = Q.train(cfg)[2]
        assert np.isfinite(theta).all() and not np.array_equal(theta, Q.untrained(0))


def test_gradient():
    """Against finite differences of the loss."""
    cfg = Q.PainterConfig()
    rng = np.random.default_rng(0)
    old = Q.untrained(0)
    buf = Q.play(old, 8, 0, cfg)[3]
    theta = old + rng.normal(0, 0.02, len(old)).astype(np.float32)
    rows = np.concatenate([e * Q.LONGEST + np.arange(m) for e, m in enumerate(buf[6])])[:512]
    scale, clip, value_weight = np.float32(0.1), np.float32(0.2), np.float32(0.5)
    entropy = np.full(len(Q.SIZES), 0.05, dtype=np.float32)

    kl, anchor = np.float32(0.3), np.zeros((8, Q.LONGEST, MOST_OPTIONS), dtype=np.float32)
    policy(old + rng.normal(0, 0.02, len(old)).astype(np.float32), Q.SHAPE, Q.SIZES, Q.START, buf, anchor)

    def loss(t):
        net = views(t, *Q.SHAPE)
        h, p, total = np.empty(WIDTH, dtype=np.float32), np.empty(MOST_OPTIONS, dtype=np.float32), 0.0
        for e, k in zip(rows // Q.LONGEST, rows % Q.LONGEST):
            head, a = buf[1][e, k], buf[2][e, k]
            value = forward(net, buf[0][e, k], Q.START[head], Q.SIZES[head], h, p)
            q = p[:Q.SIZES[head]].astype(float)
            advantage = (buf[5][e, k] - buf[4][e, k]) * scale
            ratio = q[a] / buf[3][e, k]
            total -= min(ratio * advantage, np.clip(ratio, 1 - clip, 1 + clip) * advantage)
            total += kl * (q * np.log(q / anchor[e, k][:len(q)])).sum()
            total += entropy[head] * (q * np.log(q)).sum() + value_weight / 2 * ((value - buf[5][e, k]) * scale) ** 2
        return total / len(rows)

    parts = np.empty((CHUNKS, len(theta)), dtype=np.float32)
    gradient(theta, Q.SHAPE, Q.SIZES, Q.START, rows, buf, scale, clip, entropy, value_weight, kl, anchor, parts)
    size = np.sqrt((parts[0] ** 2).sum())
    way, step = parts[0] / size, 3e-3
    slope = (loss(theta + step * way) - loss(theta - step * way)) / (2 * step)
    assert np.isclose(slope, size, rtol=0.05)
