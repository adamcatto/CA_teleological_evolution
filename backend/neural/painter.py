"""
A network that paints a whole grid, pixel by pixel, until it holds a perceptron that computes XOR (numba).

Nothing is stamped or routed for it, unlike in ``perceptron.py``. The grid is blank except for three fixed pixels: the
two inputs and the output. The network has a pen and a number of moves. In each move it paints the pixel under the pen with
any of ten kinds of pixel, or leaves it, and then moves the pen to a neighbouring pixel or makes it jump anywhere. In the
end it chooses the laws. The four input cases run on the same finished grid with the same laws.

What a pixel does to its neighbours is the physics of ``perceptron.py`` (``next_state``): each looks only at its 3 x 3
window. A nucleus with synapses and a hillock around it works as a neuron wherever it was painted, and a grid without
them does nothing.

Rewards. A random grid is never near XOR, so the network is paid for steps on the way (``Rewards``): after each painted
pixel it gets the change of a score, which is made of
  * shape: a nucleus with a complete ring, neurons at a distance from each other, no stray pixels, thin axons
  * wiring: neurons that hear something, that hear two things they can combine, that have an axon; and, as long as something is
    missing, how near the next axon is to where it is needed
  * function: neurons that combine A and B, in two ways from which XOR can be made, both heard by one neuron
  * the answer at the output pixel
As long as laws are open, the score is the one with the best laws for the grid, so choosing a law can only keep it or lower it.
This is a good deal of advice about what a perceptron looks like. It is all in the reward and none of it in the moves.

The score comes from reading the wiring off the grid (``read``), which is fast. Every reported grid is also run in the
automaton (``painter_solution.py``).
"""
import struct
import zlib
from dataclasses import dataclass, field
from typing import Callable, Iterator, NamedTuple, Optional

import numpy as np
from numba import njit, prange

from . import perceptron as P
from .engine import seed_cells
from .painter_net import CHUNKS, MOST_OPTIONS, WIDTH, adam, forward, gradient, new_net, policy, views

N = 24
OUTPUT = (21, 12)
NEURONS = 6                                 # that the reward asks for
PALETTE = np.array([P.EMPTY, P.BODY, P.BODY + 1, P.BODY + 2, P.NUCLEUS, P.EXC, P.INH, P.HILL, P.AXON, P.INPUT], dtype=np.int8)
KEEP = len(PALETTE)                         # option that leaves the pixel as it is
LAWS = P.LAWS

# Kinds of decisions. MOVE: 0-7 to a neighbour, 8 jump (then ROW and COLUMN), 9 stay. From LAW on: one for each law
PAINT, MOVE, ROW, COLUMN, LAW = range(5)
JUMP = 8
SIZES = np.array([KEEP + 1, 10, N, N] + [2] * 2 + [3] * P.TYPES + [2] * 2)
START = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(SIZES)))
OUTPUTS = int(SIZES.sum()) + 1
STEP_Y, STEP_X = np.array([-1, -1, -1, 0, 0, 1, 1, 1]), np.array([-1, 0, 1, -1, 1, -1, 0, 1])

# Features: where each group starts
CELLS = 25                                  # the pen sees 5 x 5 pixels
CODES = KEEP + 2                            # palette, then: outside the grid, one of the three fixed pixels
OUTSIDE, FIXED = KEEP, KEEP + 1
F_CELL = len(SIZES)
F_LIVE = F_CELL + CELLS * CODES
F_ROW = F_LIVE + 4 * CELLS
F_COLUMN = F_ROW + N
F_NUCLEUS = F_COLUMN + N
F_NEAREST = F_NUCLEUS + N * N
F_OUTPUT = F_NEAREST + 50
F_USEFUL = F_OUTPUT + 50
F_STATE = F_USEFUL + 50
F_TARGET = F_STATE + 40
F_LAWS = F_TARGET + N
F_TYPES = F_LAWS + 3 * LAWS
F_WIRES = F_TYPES + 3 * NEURONS
F_ANSWER = F_WIRES + 2 * NEURONS * (3 + NEURONS)
FEATURES = F_ANSWER + NEURONS + 2
SHAPE = (FEATURES, OUTPUTS)
ACTIVE = 100                                 # most features that are on at the same time
LONGEST = 1210                              # most decisions in an episode

# What a neuron says depends on: only A, only B, both, nothing
ONLY_A, ONLY_B, BOTH, NOTHING = range(4)
MOST_NUCLEI = 64
OPEN = 2 + NEURONS                          # in ``wires``: a synapse that nothing useful reaches
# What is said in the four cases (TF, FT, TT, FF), as bits: excited = 1
IS_A, IS_B, XOR, SAME, ALWAYS = 10, 6, 12, 3, 15


class Rewards(NamedTuple):
    """Weights in the score."""
    marker: float = 0.5                     # input marker above an input: without it the input stays where it is
    fed: float = 5.0                        # a neuron that hears two things it can combine, and nothing that never comes
    dead: float = 1.0                       # taken away for a synapse at which nothing arrives
    axon: float = 1.0                       # a neuron with an axon of its own, at least 4 pixels long
    combines: float = 4.4                   # a neuron that depends on A and on B; a second one counts only with ``pair``
    distinct: float = 1.0                   # each different thing that is said
    three: float = 1.0                      # the best neuron is right in 3 cases (up to swapping TRUE and FALSE)
    pair: float = 8.0                       # two neurons from which one more could make XOR
    join: float = 20.0                      # a neuron that hears these two and nothing else
    xor: float = 14.0                       # a neuron that says XOR
    reach: float = 4.0                      # the output pixel hears a neuron
    right_3: float = 1.0                    # 3 right answers there
    right_4: float = 20.0                   # 4; half of it while a synapse somewhere still waits


class Reading(NamedTuple):
    """What the grid does, read off its wiring. Arrays that are used again for each pixel."""
    lab: np.ndarray                         # which axon a pixel belongs to, 0 = none
    source: np.ndarray                      # of each axon: 0 A, 1 B, 2 + j neuron j, -1 nothing, -2 several
    fired: np.ndarray                       # by source: it sends something
    kinds: np.ndarray                       # by source: ONLY_A ... NOTHING
    says: np.ndarray                        # by source: what it says in the four cases, as bits, or -1
    want: np.ndarray                        # synapses that wait: 4 + neuron + 100 * (1 + the source it already hears)
    shape: np.ndarray                       # shape score of each pixel
    wires: np.ndarray                       # of the first neurons: [neuron, source (or OPEN), inhibiting] = there is a synapse
    types: np.ndarray                       # and their types, -1 if there are fewer


# Numbers about a grid
MARKERS, FORMED, FED, DISTINCT, BEST, RIGHT, REACH, SCORE, SHAPE_SCORE, BLOCKED, COMBINE, PAIR, JOIN, AXONS = range(14)
FACTS = 14
RIGHT_IF_FED = 5                            # RIGHT: all four, if it were not for a synapse that waits


@njit(cache=True)
def new_reading():
    return Reading(np.zeros((N, N), dtype=np.int64), np.zeros(N * N + 1, dtype=np.int64), np.zeros(MOST_NUCLEI + 2, dtype=np.bool_),
                   np.zeros(MOST_NUCLEI + 2, dtype=np.int64), np.zeros(MOST_NUCLEI + 2, dtype=np.int64),
                   np.zeros((N, N), dtype=np.int64), np.zeros((N, N), dtype=np.float32),
                   np.zeros((NEURONS, OPEN + 1, 2), dtype=np.bool_), np.zeros(NEURONS, dtype=np.int64))


# ------------------------------------------------------------------------------------ score


@njit(cache=True)
def _shape(grid, out):
    """Shape score of every pixel, from its surroundings."""
    r, ca, cb = seed_cells(N)
    out[:] = 0
    count = 0
    for y in range(N):
        for x in range(N):
            t = grid[y, x]
            if t == P.EMPTY or t == P.OUT or t == P.TRUE:
                continue
            if y == 0 or x == 0 or y == N - 1 or x == N - 1:
                out[y, x] = -0.3                            # pixels at the edge do nothing
                continue
            nuclei = axons = hillocks = synapses = body = mixed = 0
            kind = -1
            for i in range(-1, 2):
                for j in range(-1, 2):
                    if i == 0 and j == 0:
                        continue
                    v = grid[y + i, x + j]
                    nuclei += v == P.NUCLEUS
                    axons += v == P.AXON or v == P.TRUE or v == P.OUT
                    hillocks += v == P.HILL
                    synapses += v == P.EXC or v == P.INH
                    if P.BODY <= v < P.BODY + P.TYPES:
                        body += 1
                        if kind >= 0 and v != kind:
                            mixed = 1
                        kind = v
            if t == P.NUCLEUS:
                near = 0
                for i in range(max(0, y - 5), min(N, y + 6)):
                    for j in range(max(0, x - 5), min(N, x + 6)):
                        near += grid[i, j] == P.NUCLEUS and (i != y or j != x)
                ring = (min(hillocks, 1) + min(synapses, 3) + body) / 8
                s = 0.4 + 1.2 * ring + 0.2 * (hillocks >= 1) + 0.2 * (synapses >= 1)
                if hillocks >= 1 and synapses >= 1 and ring == 1:
                    s += 1
                if hillocks > 1:
                    s -= 0.2 * (hillocks - 1)
                out[y, x] = 2 * (s - 0.1 * mixed - near)
                count += 1
            elif t == P.AXON:
                blob = 0                                    # 2 x 2 blocks
                for i in (-1, 1):
                    for j in (-1, 1):
                        blob += grid[y + i, x] == P.AXON and grid[y, x + j] == P.AXON and grid[y + i, x + j] == P.AXON
                out[y, x] = -0.005 - 0.1 * (axons + hillocks + synapses == 0) - 0.1 * blob
            elif t == P.INPUT:
                out[y, x] = 0 if y + 1 == r and (x == ca or x == cb) else -0.2
            else:
                out[y, x] = -0.2 * (nuclei != 1)
                if nuclei == 1 and t >= P.EXC:
                    out[y, x] -= 0.05 * (axons == 0)
    if count > NEURONS:
        for y in range(1, N - 1):
            for x in range(1, N - 1):
                if grid[y, x] == P.NUCLEUS:
                    out[y, x] -= 6 * (count - NEURONS) / count + 1


@njit(cache=True)
def _label(conducts, lab, size):
    """Number the connected axons, 8 neighbours. Returns how many there are."""
    lab[:] = 0
    count = 0
    todo = np.empty((N * N, 2), dtype=np.int64)
    for y in range(1, N - 1):
        for x in range(1, N - 1):
            if not conducts[y, x] or lab[y, x]:
                continue
            count += 1
            lab[y, x] = count
            size[count] = 0
            todo[0, 0], todo[0, 1], m = y, x, 1
            while m:
                m -= 1
                a, b = todo[m, 0], todo[m, 1]
                size[count] += 1
                for i in range(a - 1, a + 2):
                    for j in range(b - 1, b + 2):
                        if conducts[i, j] and lab[i, j] == 0:
                            lab[i, j] = count
                            todo[m, 0], todo[m, 1] = i, j
                            m += 1
    return count


@njit(cache=True)
def _distance(lab, source, wanted, y, x):
    """From a pixel to the nearest one of the axons of a source; 99 if it has none."""
    d = 99
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            if lab[i, j] and source[lab[i, j]] == wanted:
                d = min(d, max(abs(i - y), abs(j - x)))
    return d


@njit(cache=True)
def _right(code):
    """In how many cases this agrees with XOR."""
    same = ALWAYS - (code ^ XOR)
    return (same & 1) + (same >> 1 & 1) + (same >> 2 & 1) + (same >> 3 & 1)


@njit(cache=True)
def _translate(code, if_true, if_false):
    """What becomes of a signal under two laws, each 0 = excited or TRUE, 1 = quiet or FALSE."""
    return (code if if_true == 0 else 0) | (ALWAYS - code if if_false == 0 else 0)


@njit(cache=True)
def _makes_xor(f, g):
    """One more neuron that hears f and g can make XOR or its opposite."""
    for code in (f | g, f & (ALWAYS - g), g & (ALWAYS - f), f & g):
        if code == XOR or code == SAME:
            return True
    return False


@njit(cache=True)
def _speak(laws, turns, heard, synapses, source, kind, fired, says):
    """What every source says, for neurons that fire in the order ``turns``."""
    says[0], says[1] = _translate(IS_A, laws[0], laws[1]), _translate(IS_B, laws[0], laws[1])
    for j in turns:
        once = twice = veto = 0
        for s in range(heard[j]):
            l = synapses[j, s, 0]
            if l <= 0 or source[l] < 0 or not fired[source[l]] or says[source[l]] < 0:
                continue
            code = says[source[l]]
            if synapses[j, s, 1] > 0:
                twice |= once & code
                once |= code
            else:
                veto |= code
        threshold = laws[P.L_THRESHOLD + kind[j]]
        says[2 + j] = (ALWAYS if threshold == 0 else once if threshold == 1 else twice) & (ALWAYS - veto)


@njit(cache=True)
def _function(says, count, w, codes, who):
    """Score for what the neurons compute: (score, different things said, neurons combining, best, best neuron, pair)."""
    said = 0
    distinct, combine, best, best_neuron = 0, 0, 0, -1
    for j in range(count):
        code = says[2 + j]
        if code < 0:
            continue
        right = max(_right(code), 4 - _right(code))         # the output may read it the other way round
        if right >= best:
            best, best_neuron = right, j
        if code == 0 or code == ALWAYS or said >> code & 1:
            continue
        said |= 1 << code
        distinct += 1
        if _kind(code) == BOTH and right < 4:
            codes[combine], who[combine] = code, j
            combine += 1
    pair = False
    for a in range(combine):
        for b in range(a):
            pair |= _makes_xor(codes[a], codes[b])
    parts = 3 if best == 4 else 2 if pair else min(combine, 1)
    score = w.combines * parts + w.distinct * distinct
    if best == 3:
        score += w.three + w.pair * pair
    elif best == 4:
        score += w.pair + w.xor
    return score, distinct, combine, parts, best, best_neuron, pair


@njit(cache=True)
def _kind(code):
    tf, ft, tt, ff = code >> 3 & 1, code >> 2 & 1, code >> 1 & 1, code & 1
    by_a, by_b = tf != ff or ft != tt, tf != tt or ft != ff
    return BOTH if by_a and by_b else ONLY_A if by_a else ONLY_B if by_b else NOTHING


@njit(cache=True)
def _adds(first, other):
    """A neuron gains by hearing these two: from them it can say something new, or XOR if each depends on A and B."""
    if first < 0 or other < 0:
        return False
    a, b = _kind(first), _kind(other)
    if a == NOTHING or b == NOTHING:
        return False
    return _makes_xor(first, other) if a == BOTH and b == BOTH else a != b


@njit(cache=True)
def _complete(laws, turns, heard, synapses, source, kind, fired, says, count, output, w):
    """Fill open laws (-1) in the way that is best for this wiring. ``output``: the source that the output hears or -1."""
    codes, who = np.empty(NEURONS, dtype=np.int64), np.empty(NEURONS, dtype=np.int64)
    best, best_score, try_ = laws.copy(), -1.0, laws.copy()
    options = [SIZES[LAW + i] if laws[i] < 0 else 1 for i in range(LAWS)]
    used = np.zeros(P.TYPES, dtype=np.bool_)
    for j in turns:
        used[kind[j]] = True
    for i in range(P.TYPES):
        if not used[i]:                                     # makes no difference
            options[P.L_THRESHOLD + i] = 1
    if output < 0:
        options[P.L_READ] = options[P.L_READ + 1] = 1
    total = 1
    for o in options:
        total *= o
    for number in range(total):
        rest = number
        for i in range(LAWS):
            if laws[i] < 0:
                try_[i] = rest % options[i]
                if i == 1 or i == P.L_READ + 1:
                    try_[i] = 1 - try_[i]                   # begin with TRUE = excited, FALSE = quiet
                elif i >= P.L_THRESHOLD and i < P.L_READ:
                    try_[i] = (1 + try_[i]) % 3             # and with a threshold of 1
            rest //= options[i]
        _speak(try_, turns, heard, synapses, source, kind, fired, says)
        score = _function(says, count, w, codes, who)[0]
        if output >= 0:
            right = _right(_translate(says[output], try_[P.L_READ], try_[P.L_READ + 1]))
            score += w.right_3 if right == 3 else w.right_4 if right == 4 else 0.0
        if score > best_score + 1e-9:
            best_score = score
            best[:] = try_
    return best


@njit(cache=True)
def read(grid, laws, w, reading, facts):
    """
    The score of a grid with its laws, for the weights ``w``. Laws of -1 are open. An axon carries a signal if exactly one source feeds it.
    Neurons then fire one after the other. A neuron with a synapse that nothing reaches is blocked for good; for the
    rewards it is taken to fire without that synapse (``BLOCKED`` counts these).
    """
    lab, source, fired, kinds, says, want, shape, wires, types = reading
    r, ca, cb = seed_cells(N)
    _shape(grid, shape)
    want[:] = 0

    # axons, and what feeds them
    count = 0
    ny, nx = np.empty(MOST_NUCLEI, dtype=np.int64), np.empty(MOST_NUCLEI, dtype=np.int64)
    conducts = np.zeros((N, N), dtype=np.bool_)
    for y in range(1, N - 1):
        for x in range(1, N - 1):
            if grid[y, x] == P.NUCLEUS and count < MOST_NUCLEI:
                ny[count], nx[count] = y, x
                count += 1
            conducts[y, x] = grid[y, x] == P.AXON
    has_a, has_b = grid[r - 1, ca] == P.INPUT, grid[r - 1, cb] == P.INPUT
    conducts[r, ca], conducts[r, cb] = has_a, has_b         # an input that has left is an axon pixel
    size = np.zeros(N * N + 1, dtype=np.int64)
    axons = _label(conducts, lab, size)
    source[:axons + 1] = -1
    source[0] = -2
    if has_a:
        source[lab[r, ca]] = 0
    if has_b:
        source[lab[r, cb]] = 1 if source[lab[r, cb]] == -1 else -2

    # neurons: synapses[j, s] = (axon that ends there or -1 for several, +1 or -1, pixel)
    synapses, heard = np.zeros((MOST_NUCLEI, 8, 3), dtype=np.int64), np.zeros(MOST_NUCLEI, dtype=np.int64)
    good, kind = np.ones(MOST_NUCLEI, dtype=np.bool_), np.zeros(MOST_NUCLEI, dtype=np.int64)
    for j in range(count):
        hillocks = 0
        for y in range(ny[j] - 1, ny[j] + 2):
            for x in range(nx[j] - 1, nx[j] + 2):
                t = grid[y, x]
                if P.BODY <= t < P.BODY + P.TYPES:
                    kind[j] = t - P.BODY
                if t != P.EXC and t != P.INH and t != P.HILL:
                    continue
                if y == 0 or x == 0 or y == N - 1 or x == N - 1:
                    good[j] = False
                    continue
                nuclei = axon = 0
                for a in range(y - 1, y + 2):
                    for b in range(x - 1, x + 2):
                        nuclei += grid[a, b] == P.NUCLEUS
                        l = lab[a, b]
                        if l and t == P.HILL:
                            source[l] = 2 + j if source[l] == -1 or source[l] == 2 + j else -2
                        elif l:
                            axon = l if axon == 0 or axon == l else -1
                if nuclei != 1:                             # shared with another neuron
                    good[j] = False
                if t == P.HILL:
                    hillocks += 1
                else:
                    s = heard[j]
                    synapses[j, s, 0], synapses[j, s, 1], synapses[j, s, 2] = axon, 1 if t == P.EXC else -1, y * N + x
                    heard[j] += 1
        good[j] &= heard[j] > 0 and hillocks > 0

    # who fires, in which order. This does not depend on the laws
    fired[:] = False
    fired[0], fired[1] = has_a, has_b
    blocked = np.zeros(MOST_NUCLEI, dtype=np.bool_)
    order = np.full(MOST_NUCLEI + 2, 999)
    order[0] = order[1] = 0
    turns = np.empty(count, dtype=np.int64)
    clock, more, lenient = 0, True, False
    while more or not lenient:                              # lenient: nothing else can fire, so let one that is blocked
        lenient = not more
        more = False
        for j in range(count):
            if fired[2 + j] or not good[j]:
                continue
            arrived = 0
            for s in range(heard[j]):
                l = synapses[j, s, 0]
                arrived += l > 0 and source[l] >= 0 and fired[source[l]]
            if arrived < heard[j] and not (lenient and arrived):
                continue
            blocked[j] = arrived < heard[j]
            turns[clock] = j
            clock += 1
            order[2 + j] = clock
            fired[2 + j] = more = True
            if lenient:
                break
    turns = turns[:clock]
    axon = 0
    for y in range(OUTPUT[0] - 1, OUTPUT[0] + 2):
        for x in range(OUTPUT[1] - 1, OUTPUT[1] + 2):
            l = lab[y, x]
            if l:
                axon = l if axon == 0 or axon == l else -1
    output = source[axon] if axon > 0 and source[axon] >= 2 and fired[source[axon]] else -1

    # what each source says
    says[:] = -1
    if laws.min() < 0:
        laws = _complete(laws, turns, heard, synapses, source, kind, fired, says, min(count, NEURONS), output, w)
        says[:] = -1
    _speak(laws, turns, heard, synapses, source, kind, fired, says)
    kinds[0], kinds[1] = ONLY_A, ONLY_B
    for j in turns:
        kinds[2 + j] = _kind(says[2 + j])

    # wiring score
    fed, dead, own_axon, working = 0.0, 0, 0.0, 0
    first_five = min(count, NEURONS)
    wires[:] = False
    types[:] = -1
    for j in range(first_five):
        types[j] = kind[j]
        for s in range(heard[j]):
            l = synapses[j, s, 0]
            wires[j, source[l] if l > 0 and 0 <= source[l] < OPEN else OPEN, int(synapses[j, s, 1] < 0)] = True
        if good[j]:
            first, other, waiting = -1, -1, 0
            for s in range(heard[j]):
                l = synapses[j, s, 0]
                if not (l > 0 and source[l] >= 0 and order[source[l]] < order[2 + j]):
                    waiting += 1
                    continue
                q = source[l]
                if first < 0 or kinds[first] == NOTHING:
                    first = q
                elif q != first and _adds(says[first], says[q]):
                    other = q
            near = 99
            if other < 0:                                   # how near is something new to a synapse that waits
                for s in range(heard[j]):
                    l = synapses[j, s, 0]
                    if l > 0 and source[l] >= 0 and order[source[l]] < order[2 + j]:
                        continue
                    sy, sx = synapses[j, s, 2] // N, synapses[j, s, 2] % N
                    want[sy, sx] = 4 + j + 100 * (first + 1)
                    for y in range(1, N - 1):
                        for x in range(1, N - 1):
                            if lab[y, x] == 0:
                                continue
                            q = source[lab[y, x]]
                            if q >= 0 and q != 2 + j and q != first and fired[q] and kinds[q] != NOTHING \
                                    and (first < 0 or _adds(says[first], says[q])):
                                near = min(near, max(abs(y - sy), abs(x - sx)))
            part = 0.0 if near == 99 else 0.7 * (1 - near / N)
            fed += 0.25 * (1.0 if first >= 0 else part) + 0.55 * (1.0 if other >= 0 else part if first >= 0 else 0.0)
            dead += waiting if other >= 0 else max(0, waiting - 1)
            most = 0
            for l in range(1, axons + 1):
                if source[l] == 2 + j:
                    most = max(most, size[l])
            own_axon += min(most, 4) / 4
        if fired[2 + j] and not blocked[j]:
            fed += 0.2
            working += 1

    # function score
    codes, who = np.zeros(NEURONS, dtype=np.int64), np.zeros(NEURONS, dtype=np.int64)
    function, distinct, combine, parts, best, best_neuron, pair = _function(says, first_five, w, codes, who)
    join = 0.0
    for a in range(combine):
        for b in range(a):
            if not _makes_xor(codes[a], codes[b]):
                continue
            for j in range(first_five):                     # how near is a neuron to hearing these two and nothing else
                if j == who[a] or j == who[b] or not good[j]:
                    continue
                q = 0.0
                for wanted in (2 + who[a], 2 + who[b]):
                    hears = False
                    for s in range(heard[j]):
                        l = synapses[j, s, 0]
                        hears |= l > 0 and source[l] == wanted
                    if hears:
                        q += 0.5
                    else:
                        d = _distance(lab, source, wanted, ny[j], nx[j])
                        q += 0.0 if d == 99 else 0.35 * (1 - d / N)
                for s in range(heard[j]):
                    l = synapses[j, s, 0]
                    q -= 0.1 * (l > 0 and source[l] >= 0 and source[l] != 2 + who[a] and source[l] != 2 + who[b])
                join = max(join, q)
    if best == 4:
        join = 1.0

    # the output pixel
    right, reach = 0, 0.0
    if output >= 0:
        reach = 1.0
        right = _right(_translate(says[output], laws[P.L_READ], laws[P.L_READ + 1]))
    elif best_neuron >= 0:
        reach = 0.7 * (1 - min(_distance(lab, source, 2 + best_neuron, OUTPUT[0], OUTPUT[1]), N) / N)
    stuck = blocked[:count].sum()

    score = shape.sum() + w.marker * (int(has_a) + int(has_b)) + w.fed * fed - w.dead * dead + w.axon * own_axon \
        + function + w.join * join + w.reach * reach
    if right == 3:
        score += w.right_3
    elif right == 4:
        score += w.right_4 * (0.5 if stuck else 1.0)
    facts[MARKERS], facts[FORMED], facts[FED] = int(has_a) + int(has_b), good[:count].sum(), working
    facts[DISTINCT], facts[BEST], facts[REACH] = distinct, best, reach
    facts[RIGHT] = RIGHT_IF_FED if right == 4 and stuck else right
    facts[SCORE], facts[SHAPE_SCORE], facts[BLOCKED] = score, shape.sum(), stuck
    facts[COMBINE], facts[PAIR], facts[JOIN], facts[AXONS] = parts, pair, join, own_axon
    return score


# ------------------------------------------------------------------------------------ the game


@njit(cache=True)
def _span(d):
    return 0 if d < -4 else 1 if d < -1 else 2 if d == -1 else 3 if d == 0 else 4 if d == 1 else 5 if d < 5 else 6


@njit(cache=True)
def _towards(dy, dx):
    """Direction and rough distance, one of 49."""
    return _span(dy) * 7 + _span(dx)


@njit(cache=True)
def _see(head, y, x, codes, grid, reading, facts, last, row, left, laws, f):
    """
    What the network knows at a decision: the pixels around the pen and what they carry, the place of the pen and of
    the nuclei, the way to the nearest synapse that waits, to the nearest one that could use what the pixel under the pen
    carries, and to the output; and how far things have come. When it chooses a law: how the neurons are wired, and the
    laws so far.
    """
    lab, source, fired, kinds, says, want, _, wires, types = reading
    f[0] = head
    m = 1
    if head >= LAW:
        for i in range(head - LAW):
            f[m] = F_LAWS + 3 * i + laws[i]
            m += 1
        for j in range(NEURONS):
            if types[j] >= 0:
                f[m] = F_TYPES + 3 * j + types[j]
                m += 1
            for q in range(OPEN + 1):
                for sign in range(2):
                    if wires[j, q, sign]:
                        f[m] = F_WIRES + 2 * (j * (OPEN + 1) + q) + sign
                        m += 1
        for a in range(OUTPUT[0] - 1, OUTPUT[0] + 2):
            for b in range(OUTPUT[1] - 1, OUTPUT[1] + 2):
                q = source[lab[a, b]] if lab[a, b] else -1
                if 2 <= q < OPEN:
                    f[m] = F_ANSWER + q
                    m += 1
        f[m] = -1
        return
    for i in range(5):
        for j in range(5):
            a, b, k = y + i - 2, x + j - 2, 5 * i + j
            if a < 0 or b < 0 or a >= N or b >= N:
                f[m] = F_CELL + k * CODES + OUTSIDE
                m += 1
                continue
            if codes[a, b]:
                f[m] = F_CELL + k * CODES + codes[a, b]
                m += 1
            q = source[lab[a, b]] if lab[a, b] else -1
            if q >= 0 and fired[q]:
                f[m] = F_LIVE + 4 * k + kinds[q]
                m += 1
    f[m], f[m + 1] = F_ROW + y, F_COLUMN + x
    m += 2
    carried = -1
    for a in range(max(0, y - 1), min(N, y + 2)):
        for b in range(max(0, x - 1), min(N, x + 2)):
            q = source[lab[a, b]] if lab[a, b] else -1
            if q >= 0 and fired[q] and (carried < 0 or (a == y and b == x)):
                carried = q
    nuclei, near, nearest, near_useful, useful = 0, 99, 49, 99, 49
    for a in range(N):
        for b in range(N):
            if grid[a, b] == P.NUCLEUS and nuclei < 8:
                f[m] = F_NUCLEUS + a * N + b
                m += 1
                nuclei += 1
            if want[a, b]:
                d = max(abs(a - y), abs(b - x))
                if d < near:
                    near, nearest = d, _towards(a - y, b - x)
                hears, neuron = want[a, b] // 100 - 1, want[a, b] % 100 - 4
                if carried >= 0 and d < near_useful and neuron + 2 != carried and (
                        hears < 0 or (hears != carried and _adds(says[hears], says[carried]))):
                    near_useful, useful = d, _towards(a - y, b - x)
    f[m], f[m + 1], f[m + 2] = F_NEAREST + nearest, F_USEFUL + useful, F_OUTPUT + _towards(OUTPUT[0] - y, OUTPUT[1] - x)
    m += 3
    f[m] = F_STATE + last
    f[m + 1] = F_STATE + 10 + int(min(facts[FORMED], 5))
    f[m + 2] = F_STATE + 16 + int(min(facts[FED], 5))
    f[m + 3] = F_STATE + 22 + int(facts[BEST])
    f[m + 4] = F_STATE + 27 + int(facts[MARKERS])
    f[m + 5] = F_STATE + 30 + min(left // 50, 5)
    f[m + 6] = F_STATE + 36 + int(nuclei < NEURONS)
    m += 7
    if head == COLUMN:
        f[m] = F_TARGET + row
        m += 1
    f[m] = -1


@njit(cache=True)
def paint(net, seed, start, moves, w, discount, trace, habit, stay, grid, laws, facts, buf, e, greedy):
    """
    One episode, as episode ``e`` of the buffer. Returns the number of decisions. Episodes with the same ``start`` begin
    with the pen at the same place, and ``seed`` decides everything else. ``stay`` = the reward for each pixel that is painted as in
    earlier grids, times how common that was there (``habit``, see ``habits``).
    """
    seen, heads, acts, probs, values, returns, _ = buf
    np.random.seed(start)
    r, ca, cb = seed_cells(N)
    grid[:] = P.EMPTY
    grid[r, ca] = grid[r, cb] = P.TRUE                      # stands for either truth value
    grid[OUTPUT[0], OUTPUT[1]] = P.OUT
    codes = np.zeros((N, N), dtype=np.int64)
    codes[r, ca] = codes[r, cb] = codes[OUTPUT[0], OUTPUT[1]] = FIXED
    reading = new_reading()
    h, p = np.empty(WIDTH, dtype=np.float32), np.empty(MOST_OPTIONS, dtype=np.float32)
    rewards = np.zeros(LONGEST, dtype=np.float32)
    facts[:] = 0
    y, x = np.random.randint(1, N - 1), np.random.randint(1, N - 1)
    if start != seed:
        np.random.seed(seed)
    laws[:] = -1
    score = read(grid, laws, w, reading, facts)
    head, last, row, left, m = PAINT, 9, 0, moves, 0
    while head < LAW + LAWS:
        if head == PAINT and left == 0:
            head = LAW
        _see(head, y, x, codes, grid, reading, facts, last, row, left, laws, seen[e, m])
        values[e, m] = forward(net, seen[e, m], START[head], SIZES[head], h, p)
        if greedy:
            a = int(p[:SIZES[head]].argmax())
        else:
            u, a, total = np.random.random(), 0, p[0]
            while total < u and a < SIZES[head] - 1:
                a += 1
                total += p[a]
        heads[e, m], acts[e, m], probs[e, m] = head, a, max(p[a], np.float32(1e-6))
        if head >= LAW:
            laws[head - LAW] = a
            head += 1
            new = read(grid, laws, w, reading, facts)
            rewards[m] = new - score
            score = new
        elif head == PAINT:
            left -= 1
            if a != KEEP and codes[y, x] != FIXED and codes[y, x] != a:
                was = codes[y, x]
                codes[y, x], grid[y, x] = a, PALETTE[a]
                new = read(grid, laws, w, reading, facts)
                rewards[m] = new - score
                if stay > 0:
                    rewards[m] += stay * (habit[y, x, a] - habit[y, x, was])
                score = new
            head = MOVE
        elif head == MOVE:
            head, last = PAINT, a
            if a < JUMP:
                y, x = min(max(y + STEP_Y[a], 0), N - 1), min(max(x + STEP_X[a], 0), N - 1)
            elif a == JUMP:
                head = ROW
        elif head == ROW:
            row, head = a, COLUMN
        else:
            y, x, head = row, a, PAINT
        m += 1
    advantage = after = 0.0                                 # generalized advantage estimation
    for k in range(m - 1, -1, -1):
        advantage = rewards[k] + discount * after - values[e, k] + discount * trace * advantage
        after = values[e, k]
        returns[e, k] = advantage + values[e, k]
    return m


@njit(cache=True, parallel=True)
def paint_batch(theta, seed, group, moves, w, discount, trace, habit, stay, grids, laws, facts, buf):
    """A batch of episodes. ``group`` of them, one after the other, begin at the same place."""
    net = views(theta, FEATURES, OUTPUTS)
    for e in prange(len(grids)):
        buf[6][e] = paint(net, seed + e, seed + e // group * group, moves, w, discount, trace, habit, stay, grids[e], laws[e],
                          facts[e], buf, e, False)


NO_HABIT = np.zeros((N, N, KEEP), dtype=np.float32)


def habits(grids):
    """
    How common each kind of pixel is at and around each place, in a batch of grids: its share there, averaged over the
    3 x 3 window with weights 1 2 1 in each direction. So a structure that has moved by one pixel still counts in part.
    With s = ``habits`` of the last batch, a grid g differs from that batch by the sum of 1 - s[c, g(c)] over the places c.
    """
    share = np.pad(np.stack([(grids == t).mean(axis=0) for t in PALETTE], axis=-1), ((1, 1), (1, 1), (0, 0)), mode="edge")
    for _ in range(2):
        share = ((share[:-2] + 2 * share[1:-1] + share[2:]) / 4).swapaxes(0, 1)
    return share.astype(np.float32)


# ------------------------------------------------------------------------------------ learning


ALGORITHMS = ("ppo", "ppo-total", "grpo", "grpo-steps")


@njit(cache=True)
def compare(buf, group, steps):
    """
    GRPO: advantages from comparing the episodes of a group with each other instead of with a value estimate. They replace
    the returns in the buffer, which must be sums of rewards (``trace`` = 1), and the value estimates become 0.
      steps False: as published. Every decision of an episode gets its total reward, minus the mean of the group,
                   divided by the standard deviation of the group.
      steps True:  a decision gets the reward from there on, minus the mean of the group at the same move, divided by the
                   root mean square of these differences in the group.
    """
    _, heads, _, _, values, returns, count = buf
    for first in range(0, len(count), group):
        episodes = range(first, min(first + group, len(count)))
        if not steps:
            total = np.array([float(returns[e, 0]) for e in episodes])
            for i, e in enumerate(episodes):
                returns[e, :count[e]] = (total[i] - total.mean()) / (total.std() + 1e-6)
        else:
            mean, seen = np.zeros(LONGEST), np.zeros(LONGEST)
            size = 1.0
            for turn in range(3):                           # add up, subtract, divide
                square, decisions = 0.0, 0
                for e in episodes:
                    moment = -1                             # painting, then moving; a jump belongs to its move
                    for k in range(count[e]):
                        head = heads[e, k]
                        moment += head != ROW and head != COLUMN
                        if turn == 0 and head != ROW and head != COLUMN:
                            mean[moment] += returns[e, k]
                            seen[moment] += 1
                        elif turn == 1:
                            returns[e, k] -= mean[moment] / seen[moment]
                            square += float(returns[e, k]) ** 2
                            decisions += 1
                        elif turn == 2:
                            returns[e, k] /= size
                if turn == 1:
                    size = np.sqrt(square / decisions) + 1e-6
        for e in episodes:
            values[e, :count[e]] = 0


@dataclass
class PainterConfig:
    seed: int = 0
    moves: int = 300                        # of the pen, in each episode
    batch: int = 256                        # episodes between updates
    epochs: int = 3
    minibatch: int = 4096                   # decisions per gradient step
    rate: float = 1e-3
    clip: float = 0.2
    discount: float = 0.99
    trace: float = 0.92
    value_weight: float = 1.0
    entropy: float = 0.08                   # bonus for staying random, at first
    entropy_end: float = 0.02               # and later
    explore: int = 300                      # updates before it goes down, within 100 updates
    entropy_jump: float = 2.5               # times this for where the pen jumps to
    entropy_laws: float = 0.5               # and this for the laws
    target: float = 0.95                    # done when this share of the painted grids is right, five times in a row
    max_episodes: int = 256_000
    algorithm: str = "ppo"                  # or "ppo-total": every decision is credited with the total reward of its grid;
                                            # or "grpo", "grpo-steps", which have no value estimate, see ``compare``
    group: int = 32                         # GRPO: episodes that begin alike and are compared with each other
    kl: float = 0.0                         # penalty for moving away from a slowly following copy of the network
    kl_memory: float = 0.95                 # of this copy: the share of it that stays in each update
    structure: float = 0.0                  # penalty for each pixel in which a grid differs from the last batch, see ``habits``
    rewards: Rewards = field(default_factory=Rewards)

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError("algorithm must be one of " + ", ".join(ALGORITHMS))
        if self.algorithm.startswith("grpo") and (self.group < 2 or self.batch % self.group):
            raise ValueError("group must be at least 2 and divide batch")
        if min(self.kl, self.structure) < 0 or not 0 <= self.kl_memory < 1:
            raise ValueError("kl and structure must not be negative, and kl_memory must be from 0 to below 1")


@dataclass
class Update:
    """State after a batch of episodes, before the network learns from it."""
    episodes: int
    grids: np.ndarray                       # of all episodes of the batch, and the same for the others
    laws: np.ndarray
    facts: np.ndarray

    @property
    def solved(self) -> float:
        return float((self.facts[:, RIGHT] == 4).mean())


class EpisodeFile:
    """Every painted grid of a run with its laws and facts, compressed, one record for each batch."""

    def __init__(self, path, mode="rb"):
        self.file = open(path, mode)

    def write(self, u: Update) -> None:
        data = zlib.compress(u.grids.tobytes() + u.laws.astype(np.int8).tobytes() + u.facts.astype(np.float32).tobytes())
        self.file.write(struct.pack("<II", len(u.grids), len(data)) + data)
        self.file.flush()

    def __iter__(self) -> Iterator[Update]:
        episodes = 0
        while head := self.file.read(8):
            count, size = struct.unpack("<II", head)
            data = zlib.decompress(self.file.read(size))
            a, b = count * N * N, count * (N * N + LAWS)
            episodes += count
            yield Update(episodes, np.frombuffer(data[:a], np.int8).reshape(count, N, N),
                         np.frombuffer(data[a:b], np.int8).reshape(count, LAWS),
                         np.frombuffer(data[b:], np.float32).reshape(count, FACTS))


def new_buffer(batch):
    """Features, kind, choice, its probability, value estimate and return of each decision; decisions per episode."""
    shape = (batch, LONGEST)
    return (np.empty(shape + (ACTIVE,), dtype=np.int32), np.empty(shape, dtype=np.int64), np.empty(shape, dtype=np.int64),
            np.empty(shape, dtype=np.float32), np.empty(shape, dtype=np.float32), np.empty(shape, dtype=np.float32),
            np.zeros(batch, dtype=np.int64))


def play(theta, count, seed, cfg):
    """Grids, laws and facts of ``count`` episodes, and their decisions."""
    grids, laws = np.empty((count, N, N), dtype=np.int8), np.empty((count, LAWS), dtype=np.int64)
    facts, buf = np.zeros((count, FACTS)), new_buffer(count)
    paint_batch(theta, seed, 1, cfg.moves, cfg.rewards, cfg.discount, cfg.trace, NO_HABIT, 0.0, grids, laws, facts, buf)
    return grids, laws, facts, buf


def untrained(seed):
    return new_net(FEATURES, OUTPUTS, seed)


def train(cfg: PainterConfig, report: Optional[Callable[[Update], None]] = None):
    """Learn from an untrained network. Returns (solved, episodes, network, (grid, laws) of a solution or None)."""
    theta = untrained(cfg.seed)
    first, second, steps = np.zeros_like(theta), np.zeros_like(theta), 0
    parts = np.empty((CHUNKS, len(theta)), dtype=np.float32)
    grids, laws = np.empty((cfg.batch, N, N), dtype=np.int8), np.empty((cfg.batch, LAWS), dtype=np.int64)
    facts, buf = np.zeros((cfg.batch, FACTS)), new_buffer(cfg.batch)
    entropy = np.ones(len(SIZES), dtype=np.float32)
    entropy[[ROW, COLUMN]] = cfg.entropy_jump
    entropy[LAW:] = cfg.entropy_laws
    rng = np.random.default_rng(cfg.seed)
    grpo, total = cfg.algorithm.startswith("grpo"), cfg.algorithm in ("grpo", "ppo-total")
    group = cfg.group if grpo else 1
    trace = cfg.trace if cfg.algorithm == "ppo" else 1.0
    discount = 1.0 if total else cfg.discount
    slow, habit = theta.copy(), NO_HABIT
    anchor = np.zeros((cfg.batch, LONGEST, MOST_OPTIONS) if cfg.kl else (1, 1, 1), dtype=np.float32)
    streak = update = 0
    while True:
        paint_batch(theta, int(rng.integers(1 << 30)), group, cfg.moves, cfg.rewards, discount, trace, habit,
                    cfg.structure if update else 0.0, grids, laws, facts, buf)
        state = Update(cfg.batch * (update + 1), grids, laws, facts)
        if report is not None:
            report(state)
        streak = streak + 1 if state.solved >= cfg.target else 0
        if streak == 5 or state.episodes >= cfg.max_episodes:
            break
        if cfg.structure:
            habit = habits(grids)
        rows = np.concatenate([e * LONGEST + np.arange(m) for e, m in enumerate(buf[6])])
        if cfg.algorithm == "ppo-total":
            buf[5][:] = buf[5][:, :1]                       # the sum of all rewards, for every decision
        if grpo:
            compare(buf, cfg.group, cfg.algorithm == "grpo-steps")
            scale, value_weight = np.float32(1), np.float32(0)
        else:
            miss = buf[5].reshape(-1)[rows] - buf[4].reshape(-1)[rows]
            scale, value_weight = np.float32(1 / (np.sqrt(np.mean(miss ** 2)) + 1e-3)), np.float32(cfg.value_weight)
        if cfg.kl:
            policy(slow, SHAPE, SIZES, START, buf, anchor)
        late = max(0, update - cfg.explore)
        bonus = max(cfg.entropy_end, cfg.entropy - (cfg.entropy - cfg.entropy_end) * late / 100)
        bonus = np.float32(bonus * max(0.1, 1 - state.solved))
        for _ in range(cfg.epochs):
            rng.shuffle(rows)
            for i in range(0, max(1, len(rows) - cfg.minibatch + 1), cfg.minibatch):
                steps += 1
                gradient(theta, SHAPE, SIZES, START, rows[i:i + cfg.minibatch], buf, scale, np.float32(cfg.clip), bonus * entropy,
                         value_weight, np.float32(cfg.kl), anchor, parts)
                adam(theta, parts[0], first, second, steps, cfg.rate)
        if cfg.kl:
            slow += np.float32(1 - cfg.kl_memory) * (theta - slow)
        update += 1
    right = np.flatnonzero(facts[:, RIGHT] == 4)
    solution = (grids[right[0]].copy(), laws[right[0]].copy()) if len(right) else None
    return streak == 5, state.episodes, theta, solution
