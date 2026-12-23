"""
Compiled (numba) reinforcement learning: one policy and value network learns, from an untrained start, to draw
the grid and to write the rules that move the particles.

An episode is a game that starts from a grid with nothing on it but the two input places, and no rules:

  1. Growth. A pen leaves input A and paints one axon pixel per move. It may put a hidden neuron beside itself,
     and turns its last pixel into the output. A second pen leaves input B and is done when it touches the first
     axon.
  2. Laws. The four input cases run. Whenever a truth value or particle is in a situation for which there is no
     law yet, the policy decides what happens there. That decision is a rule from then on, for all cases.
  3. Outcome. The finished grid and rules run in ``engine.simulate``. The reward is the fraction of the four cases
     that end with the XOR value at the output and nothing else left. Nothing else is rewarded.

Laws are asked for only when they are needed. That is the same as drawing a law for every possible situation in
advance, except that nothing has to be learned about situations that never come up.

The network sees the 5 x 5 pixels around the pen and its position, or the situation and the laws written so far.
It has one hidden layer; its inputs are sparse 0/1 features, which makes it fast on a CPU. Training is PPO.
Grid and rules of an episode form the same genome as in ``engine.py``, so everything downstream is shared.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numba import njit, prange

from .engine import (
    CASE_A, CASE_B, DX, DY, EMIT, EMPTY, FALSE, GENE, HID, INPUT, MERGE, MOVE, OUT, P1, REACT, READ, RULES, SYN,
    TRAIL, TRUE, TYPES, WAIT, _direction, _fits, _output, _right, _stamp, is_hidden, is_particle, seed_cells,
    simulate, split,
)

# Decisions, each a softmax over its own outputs of the network
PEN, BODY_TYPE, LEAVE_AS, AT_OUTPUT, ON_MEETING, AT_BODY, FREE, TURN = range(8)
SIZES = np.array([17, TYPES, TYPES, 3, 1 + TYPES, 2 + TYPES, 2, 16])
START = np.concatenate((np.array([0]), np.cumsum(SIZES)))
OUTPUTS = int(START[-1])
# PEN: 0-7 move, 8-15 hidden neuron on that side, 16 the pixel becomes the output
FINISH = 16

MAX_BODIES = 4
VIEW = 2                                    # the pen sees 2 pixels in each direction
WIDTH = 64                                  # units in the hidden layer
CHUNKS = 8                                  # parts of a batch that run in parallel
ACTIVE = 48                                 # most features that are 1 at once
UNDECIDED = -1

# Laws: index = place in the final rule order
L_READ = 0
L_MERGE = L_READ + TYPES
L_BODY = L_MERGE + TYPES * TYPES * TYPES
L_FREE = L_BODY + TYPES * TYPES
L_EMIT = L_FREE + TYPES
LAWS = L_EMIT + 2


@njit(cache=True)
def features(n):
    """Number of 0/1 features on an n x n grid."""
    return 8 + 2 + 2 * n + 9 + 5 * (2 * VIEW + 1) ** 2 + (MAX_BODIES + 1) + LAWS + 2 * TYPES + 3 * TYPES \
        + TYPES * TYPES * (TYPES + 1)


def num_params(n):
    return (features(n) + 1) * WIDTH + (WIDTH + 1) * (OUTPUTS + 1)


def new_network(n, seed):
    """Untrained: every decision starts out (almost) uniformly random."""
    rng = np.random.default_rng(seed)
    f = features(n)
    theta = np.zeros(num_params(n), dtype=np.float32)
    theta[:f * WIDTH] = rng.normal(0, 0.25, f * WIDTH)
    at = (f + 1) * WIDTH
    theta[at:at + WIDTH * (OUTPUTS + 1)] = rng.normal(0, 0.01, WIDTH * (OUTPUTS + 1))
    return theta


@njit(cache=True)
def _unpack(theta, f):
    """Views: input weights, hidden bias, output weights (the last output is the value), output bias."""
    a, b, c = f * WIDTH, (f + 1) * WIDTH, (f + 1) * WIDTH + WIDTH * (OUTPUTS + 1)
    return theta[:a].reshape((f, WIDTH)), theta[a:b], theta[b:c].reshape((OUTPUTS + 1, WIDTH)), theta[c:]


@njit(cache=True, fastmath=True)
def _forward(net, x, head, mask, h, p):
    """Fills ``h`` (hidden layer) and ``p`` (probabilities of the head's options); returns the value."""
    w, bias, v, out_bias = net
    h[:] = bias
    for i in x:
        if i < 0:
            break
        for k in range(WIDTH):
            h[k] += w[i, k]
    for k in range(WIDTH):
        h[k] = max(h[k], np.float32(0))
    top = np.float32(-1e30)
    for o in range(SIZES[head]):
        if mask >> o & 1:
            s = out_bias[START[head] + o]
            for k in range(WIDTH):
                s += v[START[head] + o, k] * h[k]
            p[o] = s
            top = max(top, s)
    total = np.float32(0)
    for o in range(SIZES[head]):
        p[o] = np.exp(p[o] - top) if mask >> o & 1 else np.float32(0)
        total += p[o]
    for o in range(SIZES[head]):
        p[o] /= total
    value = out_bias[OUTPUTS]
    for k in range(WIDTH):
        value += v[OUTPUTS, k] * h[k]
    return value


# ------------------------------------------------------------------------------------ playing


def new_buffer(size):
    """Decisions: (features, head, allowed options, choice, probability, value estimate, return), and their number,
    counted per chunk (see ``_part``)."""
    return (np.full((size, ACTIVE), -1, dtype=np.int32), np.zeros(size, dtype=np.int64),
            np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.float32),
            np.zeros(size, dtype=np.float32), np.zeros(size, dtype=np.float32), np.zeros(CHUNKS, dtype=np.int64))


@njit(cache=True)
def _decide(net, buf, head, mask, greedy, h, p):
    """Choose for the decision whose features are in the buffer's next row, and keep it."""
    xs, heads, masks, acts, probs, values, _, count = buf
    m = count[0]
    values[m] = _forward(net, xs[m], head, mask, h, p)
    a = 0
    if greedy:
        a = np.argmax(p[:SIZES[head]])
    else:
        u = np.random.random()
        for o in range(SIZES[head]):
            if mask >> o & 1:
                a = o
                u -= p[o]
                if u < 0:
                    break
    heads[m], masks[m], acts[m], probs[m] = head, mask, a, p[a]
    count[0] = m + 1
    return a


@njit(cache=True)
def _corner(y, x, d, size):
    """Top left pixel of the hidden neuron on side d of a pixel."""
    dy, dx = DY[d], DX[d]
    y0 = y + 1 if dy > 0 else (y - size if dy < 0 else y - size // 2)
    if dy != 0 and dx != 0:                                 # corners are cut, so shift until it touches
        return y0, x if dx > 0 else x - size + 1
    return y0, x + 1 if dx > 0 else (x - size if dx < 0 else x - size // 2)


@njit(cache=True)
def _touches(grid, n, y, x, fy, fx):
    """Axon or output pixels next to (y, x) that are not also next to, or at, (fy, fx), where the pen comes from."""
    for k in range(8):
        yy, xx = y + DY[k], x + DX[k]
        if (grid[yy, xx] == SYN or grid[yy, xx] == OUT) and max(abs(yy - fy), abs(xx - fx)) > 1:
            return True
    return False


@njit(cache=True)
def _pen_options(grid, n, size, pen, y, x, own, bodies):
    """Allowed PEN choices as bits. ``own[y, x]`` = painted by this pen."""
    r, ca, cb = seed_cells(n)
    other = cb if pen == 0 else ca
    mask = 0
    for d in range(8):
        yy, xx = y + DY[d], x + DX[d]
        if yy < 1 or xx < 1 or yy > n - 2 or xx > n - 2 or grid[yy, xx] != EMPTY:
            continue
        if max(abs(yy - r), abs(xx - other)) <= 1 or (yy == r and xx == (ca if pen == 0 else cb)):
            continue
        ok = True                                           # axons stay thin: clear of what this pen drew before
        for k in range(8):
            y2, x2 = yy + DY[k], xx + DX[k]
            if own[y2, x2] and max(abs(y2 - y), abs(x2 - x)) > 0:
                ok = False
        if ok:
            mask |= 1 << d
    if bodies < MAX_BODIES and grid[y, x] == SYN:
        for d in range(8):
            y0, x0 = _corner(y, x, d, size)
            if _fits(grid, n, size, y0, x0):
                mask |= 1 << (8 + d)
    if pen == 0 and grid[y, x] == SYN and y >= n - n // 4 - 1:
        mask |= 1 << FINISH
    return mask


@njit(cache=True)
def _see(x, grid, n, head, pen, y, c, last, bodies):
    """Features of the pen's decisions."""
    r, ca, cb = seed_cells(n)
    x[:] = -1
    x[0], x[1], x[2], x[3], x[4] = head, 8 + pen, 10 + y, 10 + n + c, 10 + 2 * n + last
    base = 19 + 2 * n
    side = 2 * VIEW + 1
    x[5] = base + 5 * side * side + bodies
    m = 6
    for i in range(side):
        for j in range(side):
            yy, xx = y + i - VIEW, c + j - VIEW
            if yy < 1 or xx < 1 or yy > n - 2 or xx > n - 2:
                t = 0
            elif yy <= r and yy >= r - 1 and (xx == ca or xx == cb):
                t = 1
            elif is_hidden(grid[yy, xx]):
                t = 2
            elif grid[yy, xx] == SYN:
                t = 3
            elif grid[yy, xx] == OUT:
                t = 4
            else:
                continue
            x[m] = base + 5 * (side * i + j) + t
            m += 1


@njit(cache=True)
def _grow(net, buf, grid, n, size, greedy, h, p):
    """Both pens. True if they made a connection between the inputs and the output."""
    r, ca, cb = seed_cells(n)
    bodies = 0
    for pen in range(2):
        own = np.zeros((n, n), dtype=np.bool_)
        y, x = r, ca if pen == 0 else cb
        last = 8
        while True:
            mask = _pen_options(grid, n, size, pen, y, x, own, bodies)
            if mask == 0:
                return False                                # stuck
            _see(buf[0][buf[7][0]], grid, n, PEN, pen, y, x, last, bodies)
            a = _decide(net, buf, PEN, mask, greedy, h, p)
            if a == FINISH:
                grid[y, x] = OUT
                break
            if a >= 8:
                _see(buf[0][buf[7][0]], grid, n, BODY_TYPE, pen, y, x, last, bodies)
                t = _decide(net, buf, BODY_TYPE, (1 << TYPES) - 1, greedy, h, p)
                y0, x0 = _corner(y, x, a - 8, size)
                _stamp(grid, n, size, y0, x0, HID + t)
                bodies += 1
                continue
            fy, fx = y, x
            y, x, last = y + DY[a], x + DX[a], a
            grid[y, x] = SYN
            own[y, x] = True
            if pen == 1 and _touches(grid, n, y, x, fy, fx):
                break
    return True


@njit(cache=True)
def _law(net, buf, laws, n, index, head, mask, greedy, h, p):
    """The law for a situation, decided now if this is the first time the situation comes up."""
    turn = head == TURN
    if laws[index, int(turn)] != UNDECIDED:
        return laws[index, int(turn)]
    x = buf[0][buf[7][0]]
    base = 19 + 2 * n + 5 * (2 * VIEW + 1) ** 2 + MAX_BODIES + 1
    x[:] = -1
    x[0], x[1] = head, base + index
    m = 2
    base += LAWS
    for v in range(2):                                      # the laws so far: inputs, output, meetings
        if laws[L_EMIT + v, 0] != UNDECIDED:
            x[m] = base + v * TYPES + laws[L_EMIT + v, 0]
            m += 1
    base += 2 * TYPES
    for k in range(TYPES):
        if laws[L_READ + k, 0] != UNDECIDED:
            x[m] = base + 3 * k + laws[L_READ + k, 0]
            m += 1
    base += 3 * TYPES
    for k in range(TYPES * TYPES):
        for b in range(TYPES):
            if laws[L_MERGE + k * TYPES + b, 0] != UNDECIDED:
                x[m] = base + k * (TYPES + 1) + laws[L_MERGE + k * TYPES + b, 0]
                m += 1
                break
    laws[index, int(turn)] = _decide(net, buf, head, mask, greedy, h, p)
    return laws[index, int(turn)]


@njit(cache=True)
def _legislate(net, buf, laws, grid, n, a, b, greedy, h, p):
    """
    Run one input case and decide the laws it needs. The two carriers act one after the other; the outcome of
    the episode does not depend on that, because ``simulate`` runs the finished rules again.
    """
    g = grid.copy()
    r, ca, cb = seed_cells(n)
    g[r, ca], g[r, cb] = a, b
    pos = np.array([r * n + ca, r * n + cb])
    count = 2
    trail = np.full(4, -1)
    for _ in range(3 * n):
        old = trail.copy()
        trail[:] = -1
        changed = False
        i = 0
        while i < count:
            y, x = pos[i] // n, pos[i] % n
            t = g[y, x]
            if t == TRUE or t == FALSE:
                if g[y - 1, x] != INPUT:                    # the answer
                    i += 1
                    continue
                law, k = L_EMIT + (t == FALSE), 0
            else:
                law, k = L_FREE + t - P1, t - P1
            exits, first, goal, mate = 0, -1, -1, -1
            for d in range(8):
                s = g[y + DY[d], x + DX[d]]
                if s == SYN:
                    exits += 1
                    first = d
                elif s == OUT:
                    goal = d
                elif is_particle(s):
                    mate = d
            becomes = -1
            if t == TRUE or t == FALSE:
                if exits:
                    becomes = P1 + _law(net, buf, laws, n, law, LEAVE_AS, (1 << TYPES) - 1, greedy, h, p)
            else:
                if goal >= 0:
                    c = _law(net, buf, laws, n, L_READ + k, AT_OUTPUT, 7, greedy, h, p)
                    if c > 0:
                        g[y, x] = TRAIL
                        trail[i] = pos[i]
                        pos[i] = (y + DY[goal]) * n + x + DX[goal]
                        g[pos[i] // n, pos[i] % n] = TRUE if c == 1 else FALSE
                        changed = True
                        i += 1
                        continue
                done = False
                for q in range(TYPES):                      # hidden neurons next to the particle
                    near = False
                    for d in range(8):
                        near |= g[y + DY[d], x + DX[d]] == HID + q
                    if not near:
                        continue
                    if mate >= 0:
                        yy, xx = y + DY[mate], x + DX[mate]
                        j = L_MERGE + (k * TYPES + g[yy, xx] - P1) * TYPES + q
                        c = _law(net, buf, laws, n, j, ON_MEETING, (1 << (1 + TYPES)) - 1, greedy, h, p)
                        if c > 0:
                            g[y, x] = P1 + c - 1
                            g[yy, xx] = TRAIL
                            trail[2] = yy * n + xx
                            pos[0] = y * n + x
                            count = 1
                            changed = done = True
                            break
                    j = L_BODY + k * TYPES + q
                    c = _law(net, buf, laws, n, j, AT_BODY, (1 << (2 + TYPES)) - 1 - (1 << (2 + k)), greedy, h, p)
                    if c == 1:
                        done = True
                        break
                    if c > 1 and exits:
                        law, becomes = j, P1 + c - 2
                        break
                if done:
                    i += 1
                    continue
                if becomes < 0 and exits and _law(net, buf, laws, n, law, FREE, 3, greedy, h, p):
                    becomes = t
            if becomes >= 0:
                if exits > 1:
                    turn = _law(net, buf, laws, n, law, TURN, (1 << 16) - 1, greedy, h, p)
                    for q in range(8):
                        first = _direction(turn, q)
                        if g[y + DY[first], x + DX[first]] == SYN:
                            break
                if t == TRUE or t == FALSE:
                    g[y, x] = INPUT
                else:
                    g[y, x] = TRAIL
                    trail[i] = pos[i]
                pos[i] = (y + DY[first]) * n + x + DX[first]
                g[pos[i] // n, pos[i] % n] = becomes
                changed = True
            i += 1
        for c in old:
            if c >= 0:
                g[c // n, c % n] = SYN
                changed = True
        if not changed:
            return


@njit(cache=True)
def _write_genes(laws, genes):
    """The laws as rules, in their order. False if they do not fit."""
    m = 0
    for i in range(LAWS):
        c = laws[i, 0]
        if c <= 0 and not (i >= L_EMIT and c == 0):         # never came up, or "nothing special happens"
            continue
        if m == RULES:
            return False
        turn = max(laws[i, 1], 0)
        if i < L_MERGE:
            gene = (READ, P1 + i, 0, 0, TRUE if c == 1 else FALSE, 0)
        elif i < L_BODY:
            k = i - L_MERGE
            gene = (MERGE, P1 + k // (TYPES * TYPES), P1 + k // TYPES % TYPES, HID + k % TYPES, P1 + c - 1, 0)
        elif i < L_FREE:
            a, body = P1 + (i - L_BODY) // TYPES, HID + (i - L_BODY) % TYPES
            gene = (WAIT, a, 0, body, a, 0) if c == 1 else (REACT, a, 0, body, P1 + c - 2, turn)
        elif i < L_EMIT:
            gene = (MOVE, P1 + i - L_FREE, 0, 0, P1 + i - L_FREE, turn)
        else:
            gene = (EMIT, TRUE if i == L_EMIT else FALSE, 0, 0, P1 + c, turn)
        for j in range(GENE):
            genes[m, j] = gene[j]
        m += 1
    return True


@njit(cache=True)
def play(theta, n, size, buf, genome, greedy, win_only):
    """
    One episode; adds its decisions to ``buf`` and leaves grid and rules in ``genome``. Returns correct cases.
    ``greedy``: always the most probable choice. ``win_only``: reward 1 for four correct cases, otherwise 0.
    """
    net = _unpack(theta, features(n))
    h, p = np.empty(WIDTH, dtype=np.float32), np.empty(17, dtype=np.float32)
    start = buf[7][0]
    genome[:n * n] = EMPTY
    genome[n * n:] = 0
    grid, genes = split(genome, n)
    r, ca, cb = seed_cells(n)
    grid[r - 1, ca] = grid[r - 1, cb] = INPUT
    correct = 0
    if _grow(net, buf, grid, n, size, greedy, h, p):
        laws = np.full((LAWS, 2), UNDECIDED)
        for c in range(4):
            _legislate(net, buf, laws, grid, n, CASE_A[c], CASE_B[c], greedy, h, p)
        if _write_genes(laws, genes):
            oy, ox = _output(grid, n)
            for c in range(4):
                g, _, settled, _, _, _ = simulate(grid, genes, n, CASE_A[c], CASE_B[c], 3 * n)
                correct += _right(g, n, c, oy, ox, settled)
    buf[6][start:buf[7][0]] = (correct == 4) * 1.0 if win_only else correct / 4.0
    return correct


def most_decisions(n):
    """In one episode: axon pixels of two thin wires, hidden neurons, and two choices per law."""
    return n * n // 2 + 2 * MAX_BODIES + 2 * LAWS + 2


@njit(cache=True)
def _part(buf, c):
    """The share of the buffer that chunk ``c`` fills, itself a buffer."""
    size = len(buf[1]) // CHUNKS
    a, b = c * size, (c + 1) * size
    return (buf[0][a:b], buf[1][a:b], buf[2][a:b], buf[3][a:b], buf[4][a:b], buf[5][a:b], buf[6][a:b], buf[7][c:c + 1])


@njit(cache=True, parallel=True)
def play_batch(theta, n, size, buf, episodes, longest, genome, win_only, seed):
    """
    Refills ``buf`` with ``episodes`` sampled episodes, fewer if it could overflow (``longest`` = most decisions
    in one). Returns how many had 0..4 correct cases; ``genome`` receives grid and rules of one of them.
    """
    tally = np.zeros((CHUNKS, 5), dtype=np.int64)
    genomes = np.empty((CHUNKS, len(genome)), dtype=np.int8)
    for c in prange(CHUNKS):
        np.random.seed(seed * CHUNKS + c)                   # results do not depend on the number of threads
        part = _part(buf, c)
        part[7][0] = 0
        for _ in range(episodes // CHUNKS):
            if part[7][0] + longest > len(part[1]):
                break
            tally[c, play(theta, n, size, part, genomes[c], False, win_only)] += 1
    genome[:] = genomes[0]
    return tally.sum(axis=0)


@njit(cache=True)
def filled(buf):
    """Rows of the buffer that hold a decision."""
    size = len(buf[1]) // CHUNKS
    rows = np.empty(buf[7].sum(), dtype=np.int64)
    m = 0
    for c in range(CHUNKS):
        for i in range(buf[7][c]):
            rows[m] = c * size + i
            m += 1
    return rows


# ------------------------------------------------------------------------------------ learning


@njit(cache=True, fastmath=True)
def gradient(theta, n, buf, rows, scale, clip, entropy, value_weight, grad):
    """Gradient of the PPO loss over the given decisions, added to ``grad``. Returns the loss."""
    f = features(n)
    net = _unpack(theta, f)
    gw, gb, gv, go = _unpack(grad, f)
    xs, heads, masks, acts, probs, values, returns, _ = buf
    v = net[2]
    h, p, back = np.empty(WIDTH, dtype=np.float32), np.empty(17, dtype=np.float32), np.empty(WIDTH, dtype=np.float32)
    k_rows = np.float32(1.0 / len(rows))
    loss = 0.0
    for m in rows:
        head, mask, a = heads[m], masks[m], acts[m]
        value = _forward(net, xs[m], head, mask, h, p)
        advantage = (returns[m] - values[m]) * scale
        ratio = p[a] / probs[m]
        clipped = min(max(ratio, 1 - clip), 1 + clip)
        ent = 0.0
        for o in range(SIZES[head]):
            if p[o] > 0:
                ent -= p[o] * np.log(p[o])
        miss = value - returns[m]
        loss += -min(ratio * advantage, clipped * advantage) - entropy * ent + 0.5 * value_weight * miss * miss
        push = ratio * advantage if ratio * advantage <= clipped * advantage else np.float32(0)
        back[:] = 0
        for o in range(SIZES[head]):
            if not mask >> o & 1:
                continue
            # d loss / d logit
            q = -push * ((o == a) - p[o])
            if p[o] > 0:
                q += entropy * p[o] * (np.log(p[o]) + ent)
            q = np.float32(q * k_rows)
            i = START[head] + o
            go[i] += q
            for k in range(WIDTH):
                gv[i, k] += q * h[k]
                back[k] += q * v[i, k]
        q = np.float32(value_weight * miss * k_rows)
        go[OUTPUTS] += q
        for k in range(WIDTH):
            gv[OUTPUTS, k] += q * h[k]
            back[k] += q * v[OUTPUTS, k]
        for k in range(WIDTH):
            if h[k] <= 0:
                back[k] = 0
            gb[k] += back[k]
        for i in xs[m]:
            if i < 0:
                break
            for k in range(WIDTH):
                gw[i, k] += back[k]
    return loss / len(rows)


@njit(cache=True, parallel=True)
def _gradient_parallel(theta, n, buf, rows, scale, clip, entropy, value_weight, parts):
    """Mean gradient over the rows, in ``parts[0]``."""
    size = len(rows) // CHUNKS
    for c in prange(CHUNKS):
        parts[c] = 0
        gradient(theta, n, buf, rows[c * size:(c + 1) * size], scale, clip, entropy, value_weight, parts[c])
    for c in range(1, CHUNKS):
        parts[0] += parts[c]
    parts[0] /= np.float32(CHUNKS)


@njit(cache=True)
def learn(theta, n, moments, buf, epochs, minibatch, rate, clip, entropy, value_weight, seed):
    """PPO on the decisions in ``buf`` with Adam. ``moments`` = (first, second, steps taken)."""
    first, second, steps = moments
    np.random.seed(seed)
    rows = filled(buf)
    miss = buf[6][rows] - buf[5][rows]
    scale = np.float32(1.0 / (np.sqrt((miss * miss).mean()) + 1e-3))
    parts = np.empty((CHUNKS, len(theta)), dtype=np.float32)
    grad = parts[0]
    for _ in range(epochs):
        order = np.random.permutation(rows)
        for i in range(0, max(1, len(rows) - minibatch + 1), minibatch):
            _gradient_parallel(theta, n, buf, order[i:i + minibatch], scale, clip, entropy, value_weight, parts)
            norm = np.sqrt((grad * grad).sum())
            shrink = min(1.0, 0.5 / (norm + 1e-9))
            steps[0] += 1
            r1, r2 = 1 - 0.9 ** steps[0], 1 - 0.999 ** steps[0]
            for j in range(len(theta)):
                d = grad[j] * shrink
                first[j] = 0.9 * first[j] + 0.1 * d
                second[j] = 0.999 * second[j] + 0.001 * d * d
                theta[j] -= rate * (first[j] / r1) / (np.sqrt(second[j] / r2) + 1e-5)


@dataclass
class LearningConfig:
    grid_size: int = 24
    neuron_size: int = 4            # side length of a hidden neuron (from 4 up without the corners)
    seed: int = 0
    reward: str = "cases"           # "cases": fraction of correct cases; "win": 1 only if all four are correct
    batch: int = 4096               # episodes between updates, a multiple of 8
    epochs: int = 3
    minibatch: int = 2048           # decisions per gradient step
    rate: float = 1e-3
    clip: float = 0.2
    entropy: float = 0.01
    value_weight: float = 0.5
    target: float = 0.95            # done when this fraction of the sampled episodes solves XOR
    max_episodes: int = 600_000

    def __post_init__(self):
        if not 16 <= self.grid_size <= 48:
            raise ValueError("grid_size must be between 16 and 48")
        if not 2 <= self.neuron_size <= 6:
            raise ValueError("neuron_size must be between 2 and 6")
        if self.reward not in ("cases", "win"):
            raise ValueError("reward must be cases or win")


@dataclass
class Update:
    """State after a batch of episodes, before the network learns from it."""
    episodes: int
    tally: np.ndarray               # episodes of this batch with 0..4 correct cases
    genome: np.ndarray              # grid and rules of one sampled episode

    @property
    def solved(self) -> float:
        return self.tally[4] / self.tally.sum()

    @property
    def mean_correct(self) -> float:
        return float(self.tally @ np.arange(5)) / self.tally.sum()


def train(cfg: LearningConfig, report: Optional[Callable[[Update], None]] = None):
    """
    Learn from an untrained network. Returns (solved, episodes played, network, genome): the genome is the
    episode in which the network always takes its most probable choice.
    """
    n, size, win_only = cfg.grid_size, cfg.neuron_size, cfg.reward == "win"
    theta = new_network(n, cfg.seed)
    moments = np.zeros_like(theta), np.zeros_like(theta), np.zeros(1)
    longest = most_decisions(n)
    buf = new_buffer(100 * cfg.batch + CHUNKS * longest)
    genome = np.zeros(n * n + RULES * GENE, dtype=np.int8)
    episodes = 0
    seeds = np.random.default_rng(cfg.seed)
    while True:
        tally = play_batch(theta, n, size, buf, cfg.batch, longest, genome, win_only, seeds.integers(1 << 24))
        episodes += int(tally.sum())
        update = Update(episodes, tally, genome.copy())
        if report is not None:
            report(update)
        if update.solved >= cfg.target or episodes >= cfg.max_episodes:
            break
        learn(theta, n, moments, buf, cfg.epochs, cfg.minibatch, cfg.rate, cfg.clip, cfg.entropy, cfg.value_weight,
              seeds.integers(1 << 24))
    buf[7][0] = 0
    correct = play(theta, n, size, _part(buf, 0), genome, True, win_only)
    return correct == 4, episodes, theta, genome
