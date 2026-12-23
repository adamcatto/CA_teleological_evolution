"""
A multilayer perceptron as a cellular automaton, and the game in which a network learns to grow it (numba).

Physics. In every step each pixel looks at its 3 x 3 window and takes its next state from it (``next_state``).
  * An input pixel turns its truth value into a particle: excited or quiet.
  * An axon pixel next to a particle takes it over, then recovers for one step. Where an axon forks, each branch
    gets one copy. This is the only way in which particles multiply.
  * A neuron is a 3 x 3 body around a nucleus. A particle that arrives at a synapse is held there. Once no
    synapse is waiting any more, the nucleus fires: excited if at least ``threshold`` exciting synapses hold an
    excited particle and no inhibiting one does, otherwise quiet. The hillock passes that on to the neuron's axon.
  * The output pixel turns the particle that reaches it into TRUE or FALSE.
So a neuron is a McCulloch-Pitts unit. Such a unit cannot compute XOR by itself; it takes a hidden layer.

The game. It starts from a grid with nothing on it but the two input places:
  1. Bodies. The network places the given number of hidden neurons and one output neuron, one after the other.
  2. Axons. With strict layers an axon can reach only neurons of the next layer. A growth cone leaves each input and each hidden neuron and paints one pixel per move. It may leave
     buds, from which further branches grow. Where a cone touches a neuron it makes a synapse and stops. The axon
     of the output neuron ends in the output pixel.
  3. Laws. The network decides which particle TRUE and FALSE become, the threshold of each type of neuron, and
     what each particle means at the output.
  4. Outcome. The reward has three parts: how much of the specified anatomy is there (does each neuron have an
     input and an output), how many different things the hidden neurons tell, and whether the right answer comes
     out. Two right cases of four earn nothing, since always giving the same answer achieves that.
While learning, the outcome is worked out on the wiring (``answers``) because that is fast. The tests compare it
with the automaton, and every reported grid runs in the automaton.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numba import njit, prange

from ..vocabulary import PerceptronVocabulary as V
from .engine import CASE_A, CASE_B, DX, DY, TARGET, seed_cells, seed_rng
from .ppo import CHUNKS, MOST_OPTIONS, appraise, decide, learn, new_buffer, new_network, part, unpack

EMPTY, TRUE, FALSE = int(V.EMPTY), int(V.TRUE), int(V.FALSE)
EXCITED, QUIET = int(V.PARTICLE_1), int(V.PARTICLE_2)
INPUT, AXON, TRAIL, OUT = int(V.INPUT_NEURON), int(V.SYNAPSE), int(V.SYNAPSE_RECOVERING), int(V.OUTPUT_NEURON)
BODY, NUCLEUS = int(V.HIDDEN_NEURON_1), int(V.NUCLEUS)
EXC, INH, HILL = int(V.EXCITING), int(V.INHIBITING), int(V.HILLOCK)
# NUCLEUS, EXC, INH and HILL are followed by the tokens that hold an excited (+1) and a quiet (+2) particle

TYPES = 3                                   # types of neuron
MOST_HIDDEN = 6
MOST_BODIES = MOST_HIDDEN + 1               # and the output neuron
SOURCES = 2 + MOST_BODIES                   # axons: input A, input B, then the bodies
BRANCHES = 4                                # most branches of an axon
SPACING = 6                                 # least distance between two nuclei

# Laws, as indices into one vector
L_EMIT, L_THRESHOLD, L_READ = 0, 2, 2 + TYPES
LAWS = L_READ + 2

# Kinds of decisions. CONE: 0-7 move, 8 leave a bud, 9 this pixel becomes the output
ROW, COLUMN, TYPE, SIDE, CONE, SIGN, EMIT_AS, THRESHOLD, READ_AS = range(9)
BUD, FINISH = 8, 9
VIEW = 2                                    # a cone sees 2 pixels in each direction
ACTIVE = 96



def head_sizes(n):
    return np.array([n, n, TYPES, 4, 10, 2, 2, 3, 2])


# ------------------------------------------------------------------------------------ physics


@njit(cache=True)
def _is_particle(t):
    return t == EXCITED or t == QUIET


@njit(cache=True)
def next_state(w, laws):
    """The next state of a pixel from its 3 x 3 window ``w`` (9 tokens, row by row). This is all the physics."""
    t = w[4]
    if t == EMPTY or t == INPUT:
        return t
    if t == TRUE or t == FALSE:                             # an input value leaves, the answer stays
        return EXCITED + laws[L_EMIT + (t == FALSE)] if w[1] == INPUT else t
    if _is_particle(t):
        return TRAIL
    if t == TRAIL:
        return AXON
    if t == AXON or t == OUT or t == EXC or t == INH:       # something may arrive
        for v in w:
            if v == HILL + 1 or v == HILL + 2:
                v = EXCITED + v - HILL - 1
                if t != AXON:
                    continue
            if _is_particle(v):
                if t == AXON:
                    return v
                if t == OUT:
                    return TRUE + laws[L_READ + v - EXCITED]
                return t + 1 + v - EXCITED
        return t
    if t == NUCLEUS:
        excited, vetoes, held, kind = 0, 0, 0, 0
        for v in w:
            if v == EXC or v == INH:
                return t                                    # still waiting
            if BODY <= v < BODY + TYPES:
                kind = v - BODY
            held += v == EXC + 1 or v == EXC + 2 or v == INH + 1 or v == INH + 2
            excited += v == EXC + 1
            vetoes += v == INH + 1
        if held == 0:
            return t
        return NUCLEUS + 1 if excited >= laws[L_THRESHOLD + kind] and vetoes == 0 else NUCLEUS + 2
    if t == NUCLEUS + 1 or t == NUCLEUS + 2:
        return NUCLEUS
    if HILL < t <= HILL + 2:
        return HILL
    for v in w:                                             # body, hillock, or a synapse that holds a particle
        if v == NUCLEUS + 1 or v == NUCLEUS + 2:
            if t == HILL:
                return HILL + v - NUCLEUS
            if EXC < t <= EXC + 2:
                return EXC
            if INH < t <= INH + 2:
                return INH
    return t


@njit(cache=True)
def simulate(grid, laws, n, a, b, max_steps):
    """One input case until nothing changes: (final grid, steps, settled)."""
    r, ca, cb = seed_cells(n)
    g = grid.copy()
    g[r, ca], g[r, cb] = a, b
    new = g.copy()
    w = np.empty(9, dtype=np.int8)
    for step in range(max_steps):
        changed = False
        for y in range(1, n - 1):
            for x in range(1, n - 1):
                if g[y, x] == EMPTY:
                    continue
                for i in range(3):
                    for j in range(3):
                        w[3 * i + j] = g[y + i - 1, x + j - 1]
                new[y, x] = next_state(w, laws)
                changed |= new[y, x] != g[y, x]
        if not changed:
            return g, step, True
        g[:] = new
    return g, max_steps, False


# ------------------------------------------------------------------------------------ wiring


@njit(cache=True)
def fire(inputs, thresholds, types, wires, hidden, forced=-1, value=0):
    """
    What each source sends: 1 excited, 0 quiet, -1 nothing. ``wires[s, j]``: +1 exciting, -1 inhibiting synapse of
    source s on body j. ``forced``: a body that always sends ``value`` whatever arrives (for lesions).
    """
    sent = np.full(SOURCES, -1)
    sent[0], sent[1] = inputs[0], inputs[1]
    for _ in range(hidden + 1):
        for j in range(hidden + 1):
            if sent[2 + j] >= 0:
                continue
            excited, vetoes, count, waiting = 0, 0, 0, False
            for s in range(3 + hidden):
                if wires[s, j] == 0:
                    continue
                count += 1
                waiting |= sent[s] < 0
                excited += wires[s, j] > 0 and sent[s] == 1
                vetoes += wires[s, j] < 0 and sent[s] == 1
            if count and not waiting:
                sent[2 + j] = value if j == forced else (excited >= thresholds[types[j]] and vetoes == 0)
    return sent


@njit(cache=True)
def answers(laws, types, wires, hidden, finished, forced=-1, value=0):
    """Right answers among the four cases."""
    correct = 0
    inputs = np.zeros(2, dtype=np.int64)
    for c in range(4):
        # EMIT and READ laws: 0 = excited / TRUE, 1 = quiet / FALSE
        inputs[0] = 1 - laws[L_EMIT + (CASE_A[c] == FALSE)]
        inputs[1] = 1 - laws[L_EMIT + (CASE_B[c] == FALSE)]
        out = fire(inputs, laws[L_THRESHOLD:L_READ], types, wires, hidden, forced, value)[2 + hidden]
        correct += finished and out >= 0 and TRUE + laws[L_READ + 1 - out] == TARGET[c]
    return correct


@njit(cache=True)
def different(laws, types, wires, hidden):
    """
    How many different things the hidden neurons tell: their distinct responses to the four cases. A neuron that
    always sends the same tells nothing, and a response and its opposite count as one.
    """
    seen = np.zeros(8, dtype=np.bool_)
    codes = np.zeros(hidden, dtype=np.int64)
    inputs = np.zeros(2, dtype=np.int64)
    for c in range(4):
        inputs[0] = 1 - laws[L_EMIT + (CASE_A[c] == FALSE)]
        inputs[1] = 1 - laws[L_EMIT + (CASE_B[c] == FALSE)]
        sent = fire(inputs, laws[L_THRESHOLD:L_READ], types, wires, hidden)
        for j in range(hidden):
            if sent[2 + j] < 0:
                codes[j] = -1000
            codes[j] += sent[2 + j] << c
    for j in range(hidden):
        if codes[j] >= 0:
            seen[codes[j] if codes[j] < 8 else 15 - codes[j]] = True
    return seen[1:].sum()


# ------------------------------------------------------------------------------------ growth


@njit(cache=True)
def _centre_ok(n, y, x, centres, placed):
    r = seed_cells(n)[0]
    if y < r + 4 or y > n - 5 or x < 3 or x > n - 4:
        return False
    for k in range(placed):
        if max(abs(centres[k, 0] - y), abs(centres[k, 1] - x)) < SPACING:
            return False
    return True


@njit(cache=True)
def _landing(grid, tree, body, y, x):
    """
    What a new axon pixel at (y, x) would touch: (body, synapse row, synapse column). Body -1: nothing;
    -2: something it must not touch.
    """
    j, py, px, diagonal = -1, 0, 0, True
    for k in range(8):
        yy, xx = y + DY[k], x + DX[k]
        if body[yy, xx] == 0:
            continue
        if not BODY <= grid[yy, xx] < BODY + TYPES or (j >= 0 and j != body[yy, xx] - 1):
            return -2, 0, 0                                 # next to a synapse or hillock, or two bodies
        j = body[yy, xx] - 1
        if diagonal:
            py, px = yy, xx
            diagonal = DY[k] != 0 and DX[k] != 0
    if j >= 0:
        for k in range(8):                                  # another axon there would be heard too
            yy, xx = py + DY[k], px + DX[k]
            if tree[yy, xx] and not (yy == y and xx == x):
                return -2, 0, 0
    return j, py, px


@njit(cache=True)
def _may_connect(s, j, wires, hidden, level):
    """
    An input reaches the output neuron only through hidden neurons, and no axon reaches a neuron twice. With strict
    layers a source also reaches only the next ``level`` (one entry for each source; empty if there are none).
    """
    if len(level) and level[2 + j] != level[s] + 1:
        return False
    return s != 2 + j and s != 2 + hidden and wires[s, j] == 0 and not (s < 2 and j == hidden)


@njit(cache=True)
def _cone_options(grid, tree, body, wires, n, s, y, x, fork, hidden, level, buds, length):
    """Allowed CONE choices as bits."""
    r, ca, cb = seed_cells(n)
    mask = 0
    for d in range(8):
        yy, xx = y + DY[d], x + DX[d]
        if yy < 1 or xx < 1 or yy > n - 2 or xx > n - 2 or grid[yy, xx] != EMPTY:
            continue
        ok = not (yy == r and (xx == ca or xx == cb))
        for k in range(8):
            y2, x2 = yy + DY[k], xx + DX[k]
            if y2 == y and x2 == x:
                continue
            if (y2 == r and x2 == ca and s != 0) or (y2 == r and x2 == cb and s != 1) or grid[y2, x2] == INPUT:
                ok = False
            # clear of all axons; only a new branch may touch what is right beside the fork
            if tree[y2, x2] and not (fork and tree[y2, x2] == s + 1 and max(abs(y2 - y), abs(x2 - x)) == 1):
                ok = False
        if not ok:
            continue
        j = _landing(grid, tree, body, yy, xx)[0]
        if j == -1 or (j >= 0 and _may_connect(s, j, wires, hidden, level)):
            mask |= 1 << d
    if s < 2 + hidden and buds < BRANCHES - 1 and length > 0 and not fork:
        mask |= 1 << BUD
    if s == 2 + hidden and length > 1 and y >= n - n // 4 - 1:
        mask |= 1 << FINISH
    return mask


@njit(cache=True)
def num_features(n):
    return 9 + 2 * n + SOURCES + MOST_BODIES + 9 + BRANCHES + 2 * SOURCES * MOST_BODIES + 16 * MOST_BODIES \
        + 4 * (2 * VIEW + 1) ** 2 + MOST_BODIES * TYPES + LAWS * 3 + TYPES


@njit(cache=True)
def _see(buf, n, head, grid, tree, body, centres, placed, types, wires, laws, s, y, x, last, branch, item):
    """
    Features of a decision: its kind, the place, the axon, the wiring so far, where the neurons are from here,
    the pixels around, types and laws. ``item`` = the body, or the type, that a decision is about.
    """
    f = buf[0][buf[7][0]]
    f[:] = -1
    f[0] = head
    m, base = 1, 9
    if y >= 0:
        f[m] = base + y
        m += 1
    if x >= 0:
        f[m] = base + n + x
        m += 1
    base += 2 * n
    if s >= 0:
        f[m] = base + s
        m += 1
    base += SOURCES
    if item >= 0:
        f[m] = base + item
        m += 1
    base += MOST_BODIES
    f[m] = base + last
    base += 9
    f[m + 1] = base + min(branch, BRANCHES - 1)
    m += 2
    base += BRANCHES
    for i in range(SOURCES):
        for j in range(MOST_BODIES):
            if wires[i, j] != 0:
                f[m] = base + 2 * (i * MOST_BODIES + j) + (wires[i, j] < 0)
                m += 1
    base += 2 * SOURCES * MOST_BODIES
    if head == CONE or head == SIDE or head == SIGN:
        for j in range(placed):                             # direction, coarse; and whether it is near
            dy, dx = centres[j, 0] - y, centres[j, 1] - x
            if dy == 0 and dx == 0:
                continue
            sector = int(np.floor(np.arctan2(dx, -dy) / (np.pi / 4) + 0.5)) % 8
            f[m] = base + 16 * j + sector + 8 * (max(abs(dy), abs(dx)) <= 5)
            m += 1
    base += 16 * MOST_BODIES
    if head == CONE:
        side = 2 * VIEW + 1
        for i in range(side):
            for j in range(side):
                yy, xx = y + i - VIEW, x + j - VIEW
                if yy < 1 or xx < 1 or yy > n - 2 or xx > n - 2:
                    t = 0
                elif tree[yy, xx]:
                    t = 1 + (tree[yy, xx] == s + 1)
                elif body[yy, xx]:
                    t = 3
                else:
                    continue
                f[m] = base + 4 * (side * i + j) + t
                m += 1
    base += 4 * (2 * VIEW + 1) ** 2
    for j in range(placed):
        f[m] = base + j * TYPES + types[j]
        m += 1
    base += MOST_BODIES * TYPES
    if head >= SIGN:
        for i in range(LAWS):
            if laws[i] >= 0:
                f[m] = base + 3 * i + laws[i]
                m += 1


@njit(cache=True)
def _axon(net, buf, grid, tree, body, centres, types, wires, laws, n, s, hidden, level, greedy, h, p):
    """Grow the axon of source s with its branches. True if the output pixel was made."""
    placed = hidden + 1
    r, ca, cb = seed_cells(n)
    if s < 2:
        y, x = r, ca if s == 0 else cb
        tree[y, x] = s + 1
    else:
        cy, cx = centres[s - 2, 0], centres[s - 2, 1]
        mask = 0
        for d in range(4):                                  # up, right, down, left
            y, x = cy + 2 * DY[2 * d], cx + 2 * DX[2 * d]
            ok = 0 < y < n - 1 and 0 < x < n - 1 and grid[y, x] == EMPTY and _landing(grid, tree, body, y, x)[0] == s - 2
            for k in range(8):
                ok = ok and tree[y + DY[k], x + DX[k]] == 0 and grid[y + DY[k], x + DX[k]] != INPUT
            mask |= ok << d
        if mask == 0:
            return False
        _see(buf, n, SIDE, grid, tree, body, centres, placed, types, wires, laws, s, cy, cx, 8, 0, -1)
        d = 2 * decide(net, buf, SIDE, mask, greedy, h, p)
        grid[cy + DY[d], cx + DX[d]] = HILL
        y, x = cy + 2 * DY[d], cx + 2 * DX[d]
        grid[y, x] = AXON
        tree[y, x] = s + 1
    root = y * n + x
    parent = np.full(n * n, -1)
    keep = np.zeros(n * n, dtype=np.bool_)
    buds = np.zeros(BRANCHES, dtype=np.int64)
    count, branch, finished = 0, 0, False
    buds[0] = root
    while True:
        fork, last, length = branch > 0, 8, 0
        while length < 2 * n:
            mask = _cone_options(grid, tree, body, wires, n, s, y, x, fork, hidden, level, count, length)
            if branch and length and mask >> BUD & 1 and count >= BRANCHES - 1:
                mask &= ~(1 << BUD)
            if mask == 0 or mask == 1 << BUD:
                break                                       # stuck
            _see(buf, n, CONE, grid, tree, body, centres, placed, types, wires, laws, s, y, x, last, branch, -1)
            a = decide(net, buf, CONE, mask, greedy, h, p)
            if a == BUD:
                count += 1
                buds[count] = y * n + x
                # go on from here; not a second bud at the same pixel
                mask &= ~(1 << BUD)
                _see(buf, n, CONE, grid, tree, body, centres, placed, types, wires, laws, s, y, x, last, branch, 0)
                a = decide(net, buf, CONE, mask, greedy, h, p)
            if a == FINISH:
                grid[y, x] = OUT
                finished = True
                c = y * n + x
                while c >= 0:
                    keep[c] = True
                    c = parent[c]
                break
            yy, xx = y + DY[a], x + DX[a]
            parent[yy * n + xx] = y * n + x
            y, x, last, fork = yy, xx, a, False
            length += 1
            j, py, px = _landing(grid, tree, body, y, x)
            grid[y, x] = AXON
            tree[y, x] = s + 1
            if j >= 0:
                _see(buf, n, SIGN, grid, tree, body, centres, placed, types, wires, laws, s, y, x, last, branch, j)
                veto = decide(net, buf, SIGN, 3, greedy, h, p)
                grid[py, px] = INH if veto else EXC
                wires[s, j] = -1 if veto else 1
                c = y * n + x
                while c >= 0:
                    keep[c] = True
                    c = parent[c]
                break
        branch += 1
        if branch > count or finished:
            break
        y, x = buds[branch] // n, buds[branch] % n
    for y in range(n):                                      # branches that led nowhere withdraw
        for x in range(n):
            c = y * n + x
            if tree[y, x] == s + 1 and not keep[c] and c != root:
                grid[y, x] = EMPTY
                tree[y, x] = 0
    if not keep[root] and s >= 2:
        grid[root // n, root % n] = EMPTY
        tree[root // n, root % n] = 0
        grid[cy + DY[d], cx + DX[d]] = BODY + types[s - 2]
    return finished


@njit(cache=True)
def play(theta, n, hidden, level, sizes, buf, grid, laws, types, wires, greedy, anatomy, variety, three):
    """
    One episode; adds its decisions to ``buf`` and leaves the initial grid, the laws and the wiring in the other
    arrays. Returns (right answers, share of the anatomy that is there). ``anatomy`` = its weight in the reward.
    """
    net = unpack(theta, num_features(n), sizes)
    h, p = np.empty(len(net[1]), dtype=np.float32), np.empty(MOST_OPTIONS, dtype=np.float32)
    start = buf[7][0]
    r, ca, cb = seed_cells(n)
    grid[:] = EMPTY
    grid[r - 1, ca] = grid[r - 1, cb] = INPUT
    laws[:] = -1
    types[:] = 0
    wires[:] = 0
    tree, body = np.zeros((n, n), dtype=np.int8), np.zeros((n, n), dtype=np.int8)
    centres = np.zeros((MOST_BODIES, 2), dtype=np.int64)
    placed = 0
    while placed <= hidden:
        rows = 0
        for y in range(n):
            for x in range(n):
                if _centre_ok(n, y, x, centres, placed):
                    rows |= 1 << y
        if rows == 0:
            break
        j = placed
        _see(buf, n, ROW, grid, tree, body, centres, j, types, wires, laws, -1, -1, -1, 8, 0, j)
        # where the earlier ones are, as features of the place of the last one
        if j:
            _place_features(buf, n, centres[j - 1])
        y = decide(net, buf, ROW, rows, greedy, h, p)
        columns = 0
        for x in range(n):
            if _centre_ok(n, y, x, centres, placed):
                columns |= 1 << x
        _see(buf, n, COLUMN, grid, tree, body, centres, j, types, wires, laws, -1, y, -1, 8, 0, j)
        x = decide(net, buf, COLUMN, columns, greedy, h, p)
        _see(buf, n, TYPE, grid, tree, body, centres, j, types, wires, laws, -1, -1, -1, 8, 0, j)
        types[j] = decide(net, buf, TYPE, (1 << TYPES) - 1, greedy, h, p)
        centres[j] = y, x
        grid[y - 1:y + 2, x - 1:x + 2] = BODY + types[j]
        body[y - 1:y + 2, x - 1:x + 2] = j + 1
        grid[y, x] = NUCLEUS
        placed += 1
    correct, share, told = 0, 0.0, 0
    if placed == hidden + 1:
        finished = False
        for s in range(3 + hidden):
            finished = _axon(net, buf, grid, tree, body, centres, types, wires, laws, n, s, hidden, level, greedy, h, p)
        for i in range(LAWS):
            head = EMIT_AS if i < L_THRESHOLD else (THRESHOLD if i < L_READ else READ_AS)
            _see(buf, n, head, grid, tree, body, centres, placed, types, wires, laws, -1, i, -1, 8, 0, -1)
            laws[i] = decide(net, buf, head, (1 << sizes[head]) - 1, greedy, h, p)
        for j in range(hidden + 1):
            has_in = has_out = False
            for k in range(3 + hidden):
                has_in |= wires[k, j] != 0
                has_out |= k <= hidden and wires[2 + j, k] != 0
            share += (has_in + (has_out or (j == hidden and finished))) / (2.0 * (hidden + 1))
        correct = answers(laws, types, wires, hidden, finished)
        told = different(laws, types, wires, hidden)
    # four right answers count in full only if every neuron is connected
    right = (1.0 if share > 0.999 else 0.5) if correct == 4 else (three if correct == 3 else 0.0)
    buf[6][start:buf[7][0]] = anatomy * share + variety * told / hidden \
        + (1 - anatomy - variety) * right
    return correct, share


@njit(cache=True)
def _place_features(buf, n, centre):
    f = buf[0][buf[7][0]]
    m = 0
    while f[m] >= 0:
        m += 1
    f[m], f[m + 1] = 9 + centre[0], 9 + n + centre[1]


@njit(cache=True, parallel=True)
def play_batch(theta, n, hidden, level, sizes, buf, episodes, longest, keep, anatomy, variety, three, seed):
    """
    Refills ``buf`` with sampled episodes. Returns how many had 0..4 right answers, by whether the anatomy was
    complete, the mean share of the anatomy, and (first row, end, reward) of the best episode of each chunk.
    ``keep`` = (grid, laws, types, wires) of one episode.
    """
    best = np.zeros((CHUNKS, 2), dtype=np.int64)
    rewards = np.full(CHUNKS, -1.0)
    tally = np.zeros((CHUNKS, 2, 5), dtype=np.int64)
    shares = np.zeros(CHUNKS)
    for c in prange(CHUNKS):
        np.random.seed(seed * CHUNKS + c)                   # results do not depend on the number of threads
        mine = part(buf, c)
        mine[7][0] = 0
        grid, laws = np.empty((n, n), dtype=np.int8), np.empty(LAWS, dtype=np.int64)
        types, wires = np.empty(MOST_BODIES, dtype=np.int64), np.empty((SOURCES, MOST_BODIES), dtype=np.int8)
        for _ in range(episodes // CHUNKS):
            if mine[7][0] + longest > len(mine[1]):
                break
            first = mine[7][0]
            correct, share = play(theta, n, hidden, level, sizes, mine, grid, laws, types, wires, False, anatomy, variety, three)
            tally[c, int(share > 0.999), correct] += 1
            shares[c] += share
            if mine[6][first] > rewards[c]:
                rewards[c] = mine[6][first]
                best[c, 0], best[c, 1] = first, mine[7][0]
        if c == 0:
            keep[0][:], keep[1][:], keep[2][:], keep[3][:] = grid, laws, types, wires
    total = tally.sum(axis=0)
    return total, shares.sum() / total.sum(), best, rewards


class Memory:
    """
    The best episodes so far. Some of them are learned from again with every batch, so that a rare success is
    not forgotten before it can be repeated.
    """
    def __init__(self, size: int):
        self.size, self.episodes, self.count = size, [], 0

    def add(self, buf, best, rewards):
        for c, (first, end) in enumerate(best):
            worst = self.episodes[-1][0] if len(self.episodes) >= self.size else -1.0
            if self.size and end > first and rewards[c] >= worst:
                mine = part(buf, c)
                self.count += 1
                self.episodes.append((float(rewards[c]), self.count, [a[first:end].copy() for a in mine[:4]]))
                self.episodes.sort(key=lambda e: (-e[0], -e[1]))    # the best first, of equals the newest
                del self.episodes[self.size:]

    def replay(self, buf, count, net, rng):
        """Add ``count`` remembered episodes to a batch, as if they had just been played."""
        if not self.episodes:
            return
        for i, u in enumerate(rng.random(count)):             # the better, the more often
            reward, _, rows = self.episodes[int(len(self.episodes) * u ** 3)]
            mine = part(buf, i % CHUNKS)
            first = mine[7][0]
            end = first + len(rows[1])
            if end > len(mine[1]):
                continue
            for to, a in zip(mine, rows):
                to[first:end] = a
            mine[6][first:end] = reward
            mine[7][0] = end
            appraise(net, mine, first, end)


def blank(n):
    return (np.zeros((n, n), dtype=np.int8), np.zeros(LAWS, dtype=np.int64), np.zeros(MOST_BODIES, dtype=np.int64),
            np.zeros((SOURCES, MOST_BODIES), dtype=np.int8))


@dataclass
class PerceptronConfig:
    grid_size: int = 24
    hidden: int = 4                 # hidden neurons; the output neuron comes on top
    layers: tuple = ()              # strict layers, e.g. (2, 2): each feeds only the next. Empty: hidden neurons
                                    # may feed each other in any way
    seed: int = 0
    anatomy: float = 0.2            # weight of the anatomy in the reward; the rest is for right answers
    variety: float = 0.5            # weight of the hidden neurons telling different things
    batch: int = 1024               # episodes between updates, a multiple of 8
    three: float = 0.25             # reward for three right cases, as a fraction of that for four
    memory: int = 128               # best episodes that are remembered
    replay: float = 0.05            # remembered episodes learned from again, as a fraction of the batch
    epochs: int = 3
    minibatch: int = 1024           # decisions per gradient step
    rate: float = 1e-3
    clip: float = 0.2
    entropy: float = 0.02           # bonus for staying random: where neurons and axons go
    entropy_laws: float = 0.1       # the same for types, signs of synapses and laws
    value_weight: float = 0.5
    target: float = 0.8             # done when this fraction of the sampled episodes meets the specification
    max_episodes: int = 200_000     # then it is better to start again with another seed

    def __post_init__(self):
        if not 20 <= self.grid_size <= 48:
            raise ValueError("grid_size must be between 20 and 48")
        if not 1 <= self.hidden <= MOST_HIDDEN:
            raise ValueError(f"hidden must be between 1 and {MOST_HIDDEN}")
        if self.layers and (min(self.layers) < 1 or sum(self.layers) != self.hidden):
            raise ValueError("layers must add up to the number of hidden neurons")
        if self.layers and self.layers[-1] > 3:
            raise ValueError("the last layer can have at most 3 neurons: there is no room for more synapses on a body")

    @property
    def level(self) -> np.ndarray:
        """Layer of each source: 0 for the inputs, then the hidden layers, then the output neuron."""
        if not self.layers:
            return np.zeros(0, dtype=np.int64)
        hidden = [k + 1 for k, count in enumerate(self.layers) for _ in range(count)]
        return np.array([0, 0] + hidden + [len(self.layers) + 1])


def strict_config(layers=(2, 2), **options) -> PerceptronConfig:
    """
    Strict layers. The reward then puts more weight on the anatomy and less on three right cases: with the weights
    above, learning settled on AND or OR with one neuron unconnected.
    """
    return PerceptronConfig(**{"layers": tuple(layers), "hidden": sum(layers), "anatomy": 0.5, "variety": 0.3,
                               "three": 0.1, **options})


@dataclass
class Update:
    """State after a batch of episodes, before the network learns from it."""
    episodes: int
    tally: np.ndarray               # episodes with 0..4 right answers: [anatomy incomplete, complete]
    share: float                    # of the anatomy that is there, on average
    sample: tuple                   # grid, laws, types and wires of one sampled episode

    @property
    def solved(self) -> float:
        return self.tally[1, 4] / self.tally.sum()


def train(cfg: PerceptronConfig, report: Optional[Callable[[Update], None]] = None):
    """
    Learn from an untrained network. Returns (solved, episodes played, network, (grid, laws, types, wires)): the
    last is the episode in which the network always takes its most probable choice.
    """
    n, sizes = cfg.grid_size, head_sizes(cfg.grid_size)
    features = num_features(n)
    theta = new_network(features, sizes, cfg.seed)
    moments = np.zeros_like(theta), np.zeros_like(theta), np.zeros(1)
    longest = 3 * MOST_BODIES + LAWS + SOURCES * (2 * BRANCHES + 2) + n * n // 2 + 200
    buf = new_buffer(260 * cfg.batch + CHUNKS * longest, ACTIVE)
    sample = blank(n)
    memory = Memory(cfg.memory)
    entropy = np.full(len(sizes), cfg.entropy)
    entropy[[TYPE, SIGN, EMIT_AS, THRESHOLD, READ_AS]] = cfg.entropy_laws
    episodes = 0
    seeds = np.random.default_rng(cfg.seed)
    while True:
        tally, share, best, rewards = play_batch(theta, n, cfg.hidden, cfg.level, sizes, buf, cfg.batch, longest, sample, cfg.anatomy,
                                  cfg.variety, cfg.three, seeds.integers(1 << 24))
        episodes += int(tally.sum())
        update = Update(episodes, tally, share, tuple(a.copy() for a in sample))
        if report is not None:
            report(update)
        if update.solved >= cfg.target or episodes >= cfg.max_episodes:
            break
        memory.add(buf, best, rewards)
        memory.replay(buf, int(cfg.replay * cfg.batch), unpack(theta, features, sizes), seeds)
        learn(theta, features, sizes, moments, buf, cfg.epochs, cfg.minibatch, cfg.rate, cfg.clip, entropy,
              cfg.value_weight, seeds.integers(1 << 24))
    best = most_probable(theta, cfg)
    return best is not None, episodes, theta, best


def most_probable(theta, cfg):
    """(grid, laws, types, wires) of the network's most probable choices, or None if they miss the specification."""
    n, sizes = cfg.grid_size, head_sizes(cfg.grid_size)
    out = blank(n)
    correct, share = play(theta, n, cfg.hidden, cfg.level, sizes, part(new_buffer(8 * 4000, ACTIVE), 0), *out, True, cfg.anatomy, cfg.variety, cfg.three)
    return out if correct == 4 and share > 0.999 else None
