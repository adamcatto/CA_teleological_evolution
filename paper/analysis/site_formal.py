"""
Data for the formal parts of the method pages: docs/method/formal.js. All of it comes from the code of the methods.

  python paper/analysis/site_formal.py train blank         # network of learn.py --seed 0, about a minute
  python paper/analysis/site_formal.py train strict        # network of perceptron.py --layers 2,2 --seed 0, a few minutes
  python paper/analysis/site_formal.py write NETWORK.npz   # the second one is the network that paint.py --seed 41 saves

For every kind of rule it writes the windows before and after, for every method what is fixed on the grid, and for
methods 5 to 7 one episode of the trained network, decision by decision.
"""
import json, os, sys

import numpy as np

from paths import ROOT
sys.path.insert(0, ROOT)
from backend.neural import engine as E, painter as Q, perceptron as P, rl

OUT = os.path.join(ROOT, "outs", "formal")
N = 24


def enc(tokens):
    """Tokens as letters, 'a' + token, as in site_data.py."""
    return "".join(chr(97 + int(v)) for v in np.asarray(tokens).reshape(-1))


def train(name):
    os.makedirs(OUT, exist_ok=True)
    if name == "blank":
        solved, episodes, theta, _ = rl.train(rl.LearningConfig(seed=0))
    else:
        solved, episodes, theta, _ = P.train(P.strict_config(seed=0))
    print(name, solved, episodes)
    assert solved
    np.savez_compressed(os.path.join(OUT, name + ".npz"), parameters=theta)


# ------------------------------------------------------------------------------------ rules


def particle_rules():
    """One window before and after for each kind of rule, and the rules of the solution with seed 211."""
    from measure import load
    P1, B = E.P1, E.HID + 3
    examples = [("EMIT", (E.EMIT, E.TRUE, 0, 0, P1, 3)), ("MOVE", (E.MOVE, P1, 0, 0, P1, 3)),
                ("REACT", (E.REACT, P1, 0, B, P1 + 2, 4)), ("MERGE", (E.MERGE, P1, P1 + 1, B, P1 + 2, 2)),
                ("WAIT", (E.WAIT, P1, 0, B, P1, 0)), ("READ", (E.READ, P1, 0, 0, E.TRUE, 3))]
    kinds = []
    for name, gene in examples:
        genes = np.zeros((E.RULES, E.GENE), dtype=np.int8)
        genes[0] = gene
        before, after, source = E._explicit(genes)
        body = [i for i in range(len(before)) if source[i] == 0 and (gene[0] not in (E.REACT, E.MERGE, E.WAIT) or before[i][6] == B)]
        kinds.append(dict(k=name, p=enc(before[body[0]]), o=enc(after[body[0]]), n=int((source == 0).sum())))
    kinds.append(dict(k="RECOVER", p=enc(before[-1]), o=enc(after[-1]), n=1))
    genome = np.array(load("show211")[0]["genome"], dtype=np.int8)
    return kinds, [g.tolist() for g in E.split(genome, N)[1] if g[0]]


def mutations():
    """For each kind of change to the grid with seed 211, the first viable one of at least four pixels that the search's own code draws."""
    from measure import load
    genome = np.array(load("show211")[0]["genome"], dtype=np.int8)
    kinds = {"draw axon": lambda g: E._random_axon(g, N), "erase axon": lambda g: E._erase_axon(g, N),
             "add neuron": lambda g: E._add_body(g, N, 4, -1), "change neuron": lambda g: E._change_body(g, N, 4)}
    out = {}
    for name, change in kinds.items():
        for seed in range(500):
            E.seed_rng(seed)
            before, after = E.split(genome, N)[0], E.split(genome.copy(), N)[0]
            change(after)
            if (before != after).sum() > 3 and E.viable(after, N):
                out[name] = [enc(before), enc(after)]
                break
    return out


def neuron_run():
    """A neuron with two exciting synapses and one inhibiting, threshold 1: what the physics makes of two excited particles and a quiet one."""
    g = np.full((9, 11), P.EMPTY, dtype=np.int8)
    y, x = 4, 5
    g[y - 1:y + 2, x - 1:x + 2] = P.BODY
    g[y, x], g[y - 1, x - 1], g[y - 1, x + 1], g[y, x - 1] = P.NUCLEUS, P.EXC, P.EXC, P.INH
    g[y + 1, x] = P.HILL
    for c in ((2, 3), (1, 2), (2, 7), (1, 8), (4, 3), (4, 2), (4, 1), (6, 5), (7, 5)):
        g[c] = P.AXON
    g[1, 2], g[1, 8], g[4, 1] = P.EXCITED, P.QUIET, P.QUIET
    laws = np.array([0, 1, 1, 1, 1, 0, 1])
    return run_piece(g, laws)


def fork_run():
    """An axon that forks: each branch gets one copy."""
    g = np.full((7, 9), P.EMPTY, dtype=np.int8)
    for c in ((3, 1), (3, 2), (3, 3), (2, 4), (4, 4), (1, 5), (5, 5), (1, 6), (5, 6), (1, 7), (5, 7)):
        g[c] = P.AXON
    g[3, 1] = P.EXCITED
    return run_piece(g, np.zeros(P.LAWS, dtype=np.int64))


def run_piece(g, laws, steps=12):
    """Frames of a small grid under ``next_state``."""
    frames = [g.copy()]
    for _ in range(steps):
        new = g.copy()
        for y in range(1, g.shape[0] - 1):
            for x in range(1, g.shape[1] - 1):
                new[y, x] = P.next_state(g[y - 1:y + 2, x - 1:x + 2].copy().reshape(-1), laws)
        if (new == g).all():
            break
        frames.append(new)
        g = new
    return dict(w=g.shape[1], h=g.shape[0], f=[enc(f) for f in frames])


# ------------------------------------------------------------------------------------ what is fixed


def fixed():
    """
    For each method the pixels that are given (tokens), and for each pixel what may be there: b nothing (margin), i only
    input neurons, o also the output, u also a nucleus or a neuron, x inputs only in the left half, . anything.
    """
    out = {}

    def add(name, n, tokens, region, **more):
        g = np.full((n, n), E.EMPTY)
        for (y, x), t in tokens.items():
            g[y, x] = t
        out[name] = dict(n=n, g=enc(g), r="".join(region(y, x) for y in range(n) for x in range(n)), **more)

    add("reinforce", 16, {(7, 2): 0, (8, 2): 0}, lambda y, x: ".")
    add("circuits", 20, {}, lambda y, x: "x" if x < 10 else "o" if x >= 20 - 20 // 3 else ".")

    def pixels(y, x):
        if min(y, x) < 1 or max(y, x) > 14:
            return "b"
        return "i" if 6 <= y <= 9 and 1 <= x <= 3 else "o" if x >= 16 - 16 // 4 - 1 else "."
    add("pixels", 16, {(7, 2): 0, (8, 2): 0}, pixels)
    r, a, b = E.seed_cells(N)
    inputs = {(r, a): 0, (r, b): 0, (r - 1, a): E.INPUT, (r - 1, b): E.INPUT}

    def lower(y, x):
        return "b" if min(y, x) < 1 or max(y, x) > N - 2 else "o" if y >= N - N // 4 - 1 else "."
    add("particles", N, inputs, lower)
    add("blank", N, inputs, lower)

    centres = np.zeros((P.MOST_BODIES, 2), dtype=np.int64)
    add("perceptron", N, inputs, lambda y, x: lower(y, x), nuclei="".join("01"[int(P._centre_ok(N, y, x, centres, 0))] for y in range(N) for x in range(N)))
    add("painter", N, {(r, a): 0, (r, b): 0, Q.OUTPUT: E.OUT}, lambda y, x: "e" if min(y, x) < 1 or max(y, x) > N - 2 else ".")
    return out


# ------------------------------------------------------------------------------------ episodes, decision by decision


class Tape:
    """Notes every decision of an episode that is played in plain Python: kind, option, probability, allowed options, pen, grid."""

    def __init__(self, module, decide, grid):
        self.steps, self.grid, self.decide = [], grid, decide
        self.names = module

    def __call__(self, net, buf, head, mask, greedy, h, p):
        a = self.decide(net, buf, head, mask, greedy, h, p)
        at = sys._getframe(1).f_locals
        allowed = bin(int(mask)).count("1")
        pen = [int(at[k]) for k in ("y", "x")] if "y" in at and head in self.names else None
        options = int(np.count_nonzero(p[:self.sizes[head]] > 0))
        assert options <= allowed
        self.steps.append([int(head), int(a), round(float(p[a]), 3), allowed, pen, enc(self.grid)])
        return a


def blank_episode(theta):
    genome = np.zeros(N * N + E.RULES * E.GENE, dtype=np.int8)
    grid, genes = E.split(genome, N)
    tape = Tape((rl.PEN, rl.BODY_TYPE), rl._decide, grid)
    tape.sizes = rl.SIZES
    laws = []

    def law(net, buf, table, n, index, head, *rest):
        new = table[index, int(head == rl.TURN)] == rl.UNDECIDED
        wide = table.astype(np.int64)                       # plain Python would overflow where the compiled code widens
        value = int(plain_law(net, buf, wide, n, int(index), head, *rest))
        table[:] = wide
        if new:
            laws.append([int(index), int(head), int(value)])
        return value
    plain_law = rl._law.py_func
    kept = rl._decide, rl._grow, rl._legislate, rl._law
    rl._decide, rl._grow, rl._legislate, rl._law = tape, rl._grow.py_func, rl._legislate.py_func, law
    buf = rl._part(rl.new_buffer(8 * rl.most_decisions(N)), 0)
    right = rl.play.py_func(theta, N, 4, buf, genome, True, False)
    rl._decide, rl._grow, rl._legislate, rl._law = kept
    assert right == 4
    return dict(steps=tape.steps, laws=laws, final=enc(grid), genes=[g.tolist() for g in genes if g[0]])


def strict_episode(theta):
    cfg = P.strict_config(seed=0)
    out = P.blank(N)
    tape = Tape((P.ROW, P.COLUMN, P.TYPE, P.SIDE, P.CONE, P.SIGN), P.decide, out[0])
    tape.sizes = P.head_sizes(N)
    kept = P.decide, P._axon
    P.decide, P._axon = tape, P._axon.py_func
    buf = P.part(P.new_buffer(8 * 4000, P.ACTIVE), 0)
    P.play.py_func(theta, N, cfg.hidden, cfg.level, P.head_sizes(N), buf, *out, True, cfg.anatomy, cfg.variety, cfg.three)
    P.decide, P._axon = kept
    compiled = P.blank(N)
    right, share = P.play(theta, N, cfg.hidden, cfg.level, P.head_sizes(N), buf, *compiled, True, cfg.anatomy, cfg.variety, cfg.three)
    assert right == 4 and share > .999 and all((a == b).all() for a, b in zip(out, compiled))
    return dict(steps=tape.steps, final=enc(out[0]), laws=out[1].tolist(), types=out[2].tolist()[:5], wires=out[3].tolist()[:6])


def painter_episode(theta, seed=5):
    """One sampled episode with its rewards: the painted grid after each decision follows from the choices."""
    cfg = Q.PainterConfig()
    grid, laws, facts = np.empty((N, N), dtype=np.int8), np.empty(Q.LAWS, dtype=np.int64), np.zeros(Q.FACTS)
    buf = Q.new_buffer(1)
    net = Q.views(theta, Q.FEATURES, Q.OUTPUTS)
    count = Q.paint(net, seed, seed, cfg.moves, cfg.rewards, cfg.discount, cfg.trace, Q.NO_HABIT, 0.0, grid, laws, facts, buf, 0, False)
    assert facts[Q.RIGHT] == 4
    # the same game once more, from the choices alone, to have the scores on the way
    np.random.seed(seed)
    _, heads, acts, probs, _, _, _ = buf
    r, a, b = E.seed_cells(N)
    g = np.full((N, N), P.EMPTY, dtype=np.int8)
    g[r, a] = g[r, b] = P.TRUE
    g[Q.OUTPUT] = P.OUT
    reading, now, table = Q.new_reading(), np.zeros(Q.FACTS), np.full(Q.LAWS, -1, dtype=np.int64)
    pen = [int(v) for v in first_pen(seed)]
    score, start, steps, row = Q.read(g, table, cfg.rewards, reading, now), list(pen), [], 0
    for m in range(count):
        head, act = int(heads[0, m]), int(acts[0, m])
        gain = 0.0
        if head == Q.PAINT and act != Q.KEEP and tuple(pen) not in ((r, a), (r, b), Q.OUTPUT) and g[tuple(pen)] != Q.PALETTE[act]:
            g[tuple(pen)] = Q.PALETTE[act]
            new = Q.read(g, table, cfg.rewards, reading, now)
            gain, score = new - score, new
        elif head == Q.MOVE and act < Q.JUMP:
            pen = [min(max(pen[0] + int(Q.STEP_Y[act]), 0), N - 1), min(max(pen[1] + int(Q.STEP_X[act]), 0), N - 1)]
        elif head == Q.ROW:
            row = act
        elif head == Q.COLUMN:
            pen = [row, act]
        elif head >= Q.LAW:
            table[head - Q.LAW] = act
            new = Q.read(g, table, cfg.rewards, reading, now)
            gain, score = new - score, new
        steps.append([head, act, round(float(probs[0, m]), 3), round(float(gain), 2)])
    assert (g == grid).all() and (table == laws).all()
    return dict(start=start, steps=steps, final=enc(grid), laws=laws.tolist(), score=round(float(score), 2))


def first_pen(seed):
    """Where ``paint`` puts the pen: the first two draws of numba's own generator."""
    from numba import njit

    @njit
    def draw(s):
        np.random.seed(s)
        return np.random.randint(1, N - 1), np.random.randint(1, N - 1)
    return draw(seed)


def write(painter_network):
    from measure import load
    kinds, rules = particle_rules()
    networks = {k: np.load(os.path.join(OUT, k + ".npz"))["parameters"] for k in ("blank", "strict")}
    nets = {}
    for name, runs in load("perceptron_example").items():
        _, laws, types, wires = runs["runs"][0]["solution"]
        nets[name] = dict(laws=np.array(laws).tolist(), types=np.array(types).tolist()[:5], wires=np.array(wires)[:6, :5].tolist())
    data = dict(moves=mutations(), palette=enc(Q.PALETTE), kinds=kinds, particles=rules, neuron=neuron_run(), fork=fork_run(), fixed=fixed(), nets=nets,
                painted=np.array(load("painter")["shown"][0]["solution"][1]).tolist(),
                blank=blank_episode(networks["blank"]), strict=strict_episode(networks["strict"]),
                painter=painter_episode(np.load(painter_network)["parameters"]))
    path = os.path.join(ROOT, "docs", "method", "formal.js")
    with open(path, "w") as f:
        f.write("const FORMAL=" + json.dumps(data, separators=(",", ":")) + ";\n")
    print(path, os.path.getsize(path), {k: len(data[k]["steps"]) for k in ("blank", "strict", "painter")})


if __name__ == "__main__":
    train(sys.argv[2]) if sys.argv[1] == "train" else write(sys.argv[2])
