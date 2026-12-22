"""
Compiled (numba) search: evolves an initial pixel grid together with 3x3 local update rules.

Genome: flat ``int8`` vector = the n x n initial grid, cell by cell, then RULES x 10 rule entries
(3x3 input pattern, value written to the centre pixel); centre 0 = unused slot. Every mutation edits
pixels or rules, nothing else is stored.

The dynamics are those of ``NeuralXORAutomaton`` with ``LocalRule`` (see ``backend/rule.py``): in every
step the rules are applied one after the other, each to every 3x3 window of the grid. ``simulate`` is a
fast version of it for one input case; ``tests/test_neural_evolution.py`` compares the two pixel by pixel.

In the genome a rule stands for all its rotations and reflections. ``expand`` lists them; these explicit
rules are what the automaton runs.
"""
import numpy as np
from numba import njit

from ..vocabulary import NeuralCellularAutomatonVocabulary as V

WILD = int(V.IGNORE)
EMPTY = int(V.EMPTY)
TRUE = int(V.TRUE)
FALSE = int(V.FALSE)
INPUT = int(V.INPUT_NEURON)
HID = int(V.HIDDEN_NEURON_1)
HID_LAST = int(V.HIDDEN_NEURON_4)
SYN = int(V.SYNAPSE)
OUT = int(V.OUTPUT_NEURON)

RULES = 32
RULE_LEN = 10
SEED_COL = 2                # where NeuralXORAutomaton puts the two inputs

# Input cases in the automaton's order: T F, F T, T T, F F
CASE_A = np.array([TRUE, FALSE, TRUE, FALSE], dtype=np.int8)
CASE_B = np.array([FALSE, TRUE, TRUE, FALSE], dtype=np.int8)
TARGET = np.array([TRUE, TRUE, FALSE, FALSE], dtype=np.int8)
HAS_XOR = 1 << 0b1100 | 1 << 0b0011     # truth tables of XOR and its negation, one bit per case

_base = np.arange(9).reshape(3, 3)
SYMMETRIES = np.array(
    [np.rot90(m, k).reshape(-1) for m in (_base, _base.T) for k in range(4)], dtype=np.int64
)

# Archive niche = (set of functions of A and B on wires and output of the settled grid, cases solved). The
# set is a bit mask over the 16 truth tables. Only niches that are reached get a slot.
KEYS = 5 << 16
MAX_NICHES = 3000


@njit(cache=True)
def seed_rows(n):
    """Rows of the inputs A and B, as in NeuralXORAutomaton."""
    lo = min((31 * n) // 64, n - 2)
    hi = min((33 * n) // 64, n - 1)
    return lo, (hi if hi > lo else lo + 1)


@njit(cache=True)
def is_hidden(t):
    return HID <= t <= HID_LAST


@njit(cache=True)
def is_neuron(t):
    return t == INPUT or t == OUT or is_hidden(t)


@njit(cache=True)
def viable(grid, n, block):
    """
    Layout limits on the initial grid.
      * tissue stays one pixel away from the border (border pixels have no full 3x3 window)
      * at least 4 INPUT_NEURON pixels, all of them next to the two input values, where nothing else is
      * hidden neurons are solid: every pixel lies in a block x block square of its own token
      * different neuron types never touch, so signals have to travel along SYNAPSE pixels
      * one OUTPUT_NEURON pixel, in the right quarter
    """
    ra, rb = seed_rows(n)
    outs = 0
    inputs = 0
    for y in range(n):
        for x in range(n):
            t = grid[y, x]
            if t == EMPTY:
                continue
            inputs += t == INPUT
            if y < 1 or x < 1 or y > n - 2 or x > n - 2 or (x == SEED_COL and (y == ra or y == rb)):
                return False
            if (abs(x - SEED_COL) <= 1 and ra - 1 <= y <= rb + 1) != (t == INPUT):
                return False
            if t == OUT:
                outs += 1
                if x < n - n // 4 - 1:
                    return False
            if is_neuron(t):
                for yy in range(y - 1, y + 2):
                    for xx in range(x - 1, x + 2):
                        if grid[yy, xx] != t and is_neuron(grid[yy, xx]):
                            return False
            if is_hidden(t) and block > 1:
                solid = False
                for y0 in range(max(1, y - block + 1), min(y, n - 1 - block) + 1):
                    for x0 in range(max(1, x - block + 1), min(x, n - 1 - block) + 1):
                        full = True
                        for yy in range(y0, y0 + block):
                            for xx in range(x0, x0 + block):
                                if grid[yy, xx] != t:
                                    full = False
                        solid |= full
                if not solid:
                    return False
    return outs == 1 and inputs >= 4


@njit(cache=True)
def components(grid, n):
    """(labels, count): connected neurons (8-neighbourhood, same token) numbered from 1; 0 elsewhere."""
    lab = np.zeros((n, n), dtype=np.int32)
    count = 0
    stack = np.empty(n * n, dtype=np.int32)
    for y in range(n):
        for x in range(n):
            if lab[y, x] or not is_neuron(grid[y, x]):
                continue
            count += 1
            lab[y, x] = count
            stack[0] = y * n + x
            m = 1
            while m:
                m -= 1
                cy, cx = stack[m] // n, stack[m] % n
                for yy in range(max(0, cy - 1), min(n, cy + 2)):
                    for xx in range(max(0, cx - 1), min(n, cx + 2)):
                        if lab[yy, xx] == 0 and grid[yy, xx] == grid[y, x]:
                            lab[yy, xx] = count
                            stack[m] = yy * n + xx
                            m += 1
    return lab, count


# ------------------------------------------------------------------------------------ rules


@njit(cache=True)
def legal_rules(rules):
    """
    Rows of the rules that respect the roles of the vocabulary, in order.
      * a truth value is only written where a truth value is seen
      * INPUT_NEURON and SYNAPSE pixels conduct: they copy the one value in their pattern
      * HIDDEN_NEURON_* and OUTPUT_NEURON pixels are threshold units: over all rules of a type, the
        value written is monotone in #TRUE - #FALSE. XOR is not, so no pixel can look it up from two
        wires. A rule that breaks this given the earlier ones is dropped.
    """
    keep = np.empty(RULES, dtype=np.int64)
    m = 0
    lim = np.empty((13, 4), dtype=np.int64)     # min/max drive that gives TRUE, min/max that gives FALSE
    lim[:, 0] = 99
    lim[:, 1] = -99
    lim[:, 2] = 99
    lim[:, 3] = -99
    for r in range(RULES):
        c, out = rules[r, 4], rules[r, 9]
        if c == 0:
            continue
        nt = 0
        nf = 0
        for k in range(9):
            nt += rules[r, k] == TRUE
            nf += rules[r, k] == FALSE
        if nt + nf == 0:
            continue
        if c == SYN or c == INPUT:
            if (out == TRUE and nf > 0) or (out == FALSE and nt > 0):
                continue
        else:
            net = nt - nf
            a, b, d, e = lim[c, 0], lim[c, 1], lim[c, 2], lim[c, 3]
            if out == TRUE:
                a, b = min(a, net), max(b, net)
            else:
                d, e = min(d, net), max(e, net)
            if not (a > e or b < d):
                continue
            lim[c, 0], lim[c, 1], lim[c, 2], lim[c, 3] = a, b, d, e
        keep[m] = r
        m += 1
    return keep[:m]


@njit(cache=True)
def expand(rules):
    """The explicit rules, (E, 10): every distinct rotation / reflection of every legal rule, in order."""
    keep = legal_rules(rules)
    out = np.empty((len(keep) * 8, RULE_LEN), dtype=np.int8)
    m = 0
    for r in keep:
        first = m
        for s in range(8):
            for k in range(9):
                out[m, k] = rules[r, SYMMETRIES[s, k]]
            out[m, 9] = rules[r, 9]
            dup = False
            for q in range(first, m):
                same = True
                for k in range(9):
                    if out[q, k] != out[m, k]:
                        same = False
                        break
                if same:
                    dup = True
                    break
            if not dup:
                m += 1
    return out[:m]


@njit(cache=True)
def pack(erules):
    """(E, 4) rows (mask, value, centre, output): a window w, 4 bits per pixel, matches if w & mask == value."""
    p = np.zeros((len(erules), 4), dtype=np.int64)
    for e in range(len(erules)):
        for k in range(9):
            if erules[e, k] != WILD:
                p[e, 0] |= 15 << (4 * k)
                p[e, 1] |= int(erules[e, k]) << (4 * k)
        p[e, 2] = erules[e, 4]
        p[e, 3] = erules[e, 9]
    return p


@njit(cache=True)
def simulate(grid, packed, n, a, b, max_steps, lab, stuck, value):
    """
    One input case as the automaton runs it: (settled grid, steps, order). ``order`` counts the updates:
    1 for the first pixel that fired, 2 for the next, 0 for pixels without an update. A pixel that carries a truth value
    keeps it, because no rule has TRUE or FALSE in its centre, so every run settles.
    If ``stuck`` > 0, all pixels of the neuron with that label in ``lab`` write ``value`` when they fire.
    """
    g = grid.copy()
    ra, rb = seed_rows(n)
    g[ra, SEED_COL] = a
    g[rb, SEED_COL] = b
    order = np.zeros((n, n), dtype=np.int32)
    fired = 0
    window = np.zeros(n * n, dtype=np.int64)        # packed 3x3 window of the pixels in ``front``
    front = np.empty(n * n, dtype=np.int32)         # tissue without a value that sees at least one value
    queued = np.zeros(n * n, dtype=np.bool_)
    waiting = np.zeros(16, dtype=np.int32)          # pixels in ``front`` per token
    hits = np.empty(n * n, dtype=np.int32)
    m = 0
    for y in range(ra - 1, rb + 2):
        for x in range(SEED_COL - 1, SEED_COL + 2):
            if g[y, x] > FALSE:
                q = y * n + x
                queued[q] = True
                for k in range(9):
                    window[q] |= int(g[y + k // 3 - 1, x + k % 3 - 1]) << (4 * k)
                waiting[g[y, x]] += 1
                front[m] = q
                m += 1
    steps = 0
    while steps < max_steps and m:
        changed = False
        for e in range(len(packed)):
            centre = packed[e, 2]
            if waiting[centre] == 0:
                continue
            mask, want = packed[e, 0], packed[e, 1]
            h = 0
            for i in range(m):
                if window[front[i]] & mask == want:
                    hits[h] = front[i]
                    h += 1
            for i in range(h):
                y, x = hits[i] // n, hits[i] % n
                v = value if stuck > 0 and lab[y, x] == stuck else packed[e, 3]
                g[y, x] = v
                fired += 1
                order[y, x] = fired
                waiting[centre] -= 1
                changed = True
                for k in range(9):                  # (y, x) is pixel k in the window of (yy, xx)
                    yy, xx = y + 1 - k // 3, x + 1 - k % 3
                    q = yy * n + xx
                    if queued[q]:
                        window[q] += (v - centre) << (4 * k)
                    elif g[yy, xx] > FALSE:
                        queued[q] = True
                        for j in range(9):
                            window[q] |= int(g[yy + j // 3 - 1, xx + j % 3 - 1]) << (4 * j)
                        waiting[g[yy, xx]] += 1
                        front[m] = q
                        m += 1
        if not changed:
            break
        w = 0
        for i in range(m):
            if g[front[i] // n, front[i] % n] > FALSE:
                front[w] = front[i]
                w += 1
        m = w
        steps += 1
    return g, steps, order


@njit(cache=True)
def split(genome, n):
    return genome[:n * n].reshape((n, n)), genome[n * n:].reshape((RULES, RULE_LEN))


@njit(cache=True)
def necessary(grid, packed, n, lab, label, oy, ox):
    """True if XOR breaks both when neuron ``label`` always fires TRUE and when it always fires FALSE."""
    for value in (TRUE, FALSE):
        ok = 0
        for c in range(4):
            g, _, _ = simulate(grid, packed, n, CASE_A[c], CASE_B[c], n, lab, label, value)
            ok += g[oy, ox] == TARGET[c]
        if ok == 4:
            return False
    return True


@njit(cache=True)
def _backward(grid, order, n):
    """Pixels that got their signal from the right: the neighbours that fired before them have a larger x."""
    count = 0
    for y in range(1, n - 1):
        for x in range(SEED_COL + 2, n - 1):
            if order[y, x]:
                side = 0
                for yy in range(y - 1, y + 2):
                    for xx in range(x - 1, x + 2):
                        if 0 < order[yy, xx] < order[y, x]:
                            side += xx - x
                count += side > 0
    return count


@njit(cache=True)
def _combines(settled, order, y, x, inverted):
    """
    True if pixel (y, x) has a value in all cases that no single neighbour determined: none had the same
    value (or, with ``inverted``, always the opposite one) before it in all four cases.
    """
    for c in range(4):
        if order[c, y, x] == 0:
            return False
    for yy in range(y - 1, y + 2):
        for xx in range(x - 1, x + 2):
            same = True
            opposite = inverted
            for c in range(4):
                before = order[c, yy, xx] < order[c, y, x]
                same &= before and settled[c, yy, xx] == settled[c, y, x]
                opposite &= before and settled[c, yy, xx] == TRUE + FALSE - settled[c, y, x]
            if same or opposite:
                return False
    return True


@njit(cache=True)
def evaluate(genome, n, min_hidden):
    """
    (fitness, niche key, correct, needed, mixed). The automaton gets n steps.
      correct  cases (0..4) in which the output pixel settles on the XOR value
      needed   hidden neurons of a 4/4 solution that are necessary (see ``necessary``) and compute: signals
               combine in them into a new function of A and B, which is not yet XOR itself
      mixed    INPUT_NEURON and SYNAPSE pixels that compute instead of conduct: where signals meet, the
               order of rules or arrival can turn two values into a third function of A and B
    """
    grid, rules = split(genome, n)
    packed = pack(expand(rules))
    lab, count = components(grid, n)
    oy, ox = 0, 0
    tissue = 0
    extra = 0
    hidden = np.zeros(count + 1, dtype=np.bool_)
    for y in range(n):
        for x in range(n):
            tissue += grid[y, x] != EMPTY
            extra += grid[y, x] == SYN or is_hidden(grid[y, x])
            if is_hidden(grid[y, x]):
                hidden[lab[y, x]] = True
            if grid[y, x] == OUT:
                oy, ox = y, x
    settled = np.empty((4, n, n), dtype=np.int8)
    order = np.empty((4, n, n), dtype=np.int32)
    correct = 0
    backward = 0
    for c in range(4):
        settled[c], _, order[c] = simulate(grid, packed, n, CASE_A[c], CASE_B[c], n, lab, 0, 0)
        correct += settled[c, oy, ox] == TARGET[c]
        backward += _backward(grid, order[c], n)
    functions = 0
    lit = 0
    computes = np.zeros(count + 1, dtype=np.bool_)
    finished = np.zeros(count + 1, dtype=np.bool_)
    for y in range(1, n - 1):
        for x in range(1, n - 1):
            if grid[y, x] == EMPTY:
                continue
            table = 0
            values = 0
            for c in range(4):
                v = settled[c, y, x]
                values += v == TRUE or v == FALSE
                table = table * 2 + (v == TRUE)
            lit += values
            if values == 4 and 0 < table < 15:
                if grid[y, x] == SYN or grid[y, x] == OUT:
                    functions |= 1 << table
                if HAS_XOR >> table & 1:
                    finished[lab[y, x]] = True
                elif is_hidden(grid[y, x]) and _combines(settled, order, y, x, True):
                    computes[lab[y, x]] = True
    mixed = 0
    for y in range(1, n - 1):
        for x in range(1, n - 1):
            if grid[y, x] == SYN or grid[y, x] == INPUT:
                mixed += _combines(settled, order, y, x, False)
    fitness = correct / 4.0 + 0.3 * lit / (4.0 * tissue)
    if functions & HAS_XOR:                                 # some pixel has it, the output may follow
        fitness += 0.3
    needed = 0
    if correct == 4:
        for i in range(1, count + 1):
            if hidden[i]:
                needed += computes[i] and not finished[i] and necessary(grid, packed, n, lab, i, oy, ox)
        fitness += 0.25 * min(needed, min_hidden) - 0.05 * (hidden.sum() - needed)
    # Tidy layouts: little tissue, few rules, signals running from left to right. Only a tie-breaker until
    # XOR is solved, otherwise grids shrink to nothing.
    tidy = 0.003 * extra + 0.002 * len(legal_rules(rules)) + 0.004 * backward / 4.0
    fitness -= tidy if correct == 4 else 0.1 * tidy
    return fitness, functions * 5 + correct, correct, needed, mixed


# ------------------------------------------------------------------------------------ pixel mutations


@njit(cache=True)
def seed_rng(seed):
    np.random.seed(seed)


@njit(cache=True)
def _ri(k):
    return np.random.randint(0, k)


ANY, TARGETS, NEURONS, SYNAPSES, HIDDEN = 0, 1, 2, 3, 4


@njit(cache=True)
def _pick(grid, n, what):
    """Random pixel (as y * n + x) of a kind, or -1. TARGETS = hidden and output."""
    chosen = -1
    seen = 0
    for y in range(n):
        for x in range(n):
            t = grid[y, x]
            if t == EMPTY:
                continue
            if what == ANY or (what == SYNAPSES and t == SYN) or (what == NEURONS and is_neuron(t)) \
                    or (what == TARGETS and is_neuron(t) and t != INPUT) or (what == HIDDEN and is_hidden(t)):
                seen += 1
                if _ri(seen) == 0:
                    chosen = y * n + x
    return chosen


@njit(cache=True)
def _pick_neuron(grid, n, what):
    """Random pixel of a random neuron of a kind, so that a block counts as much as a single pixel."""
    lab, count = components(grid, n)
    for _ in range(20):
        c = _pick(grid, n, what)
        if c < 0:
            return -1
        size = 0
        for y in range(n):
            for x in range(n):
                size += lab[y, x] == lab[c // n, c % n]
        if _ri(size) == 0:
            return c
    return c


@njit(cache=True)
def _draw_wire(grid, n, src, dst, diagonal):
    """
    Paint SYNAPSE pixels along a shortest path of EMPTY pixels from tissue pixel ``src`` to the neuron of
    pixel ``dst``. The path touches no other tissue on its way.
    """
    ra, rb = seed_rows(n)
    lab, _ = components(grid, n)
    goal = lab[dst // n, dst % n]
    sy, sx = src // n, src % n
    if goal == 0 or goal == lab[sy, sx]:
        return False
    prev = np.full(n * n, -2, dtype=np.int32)
    queue = np.empty(n * n, dtype=np.int32)
    prev[src] = -1
    queue[0] = src
    head = 0
    tail = 1
    dirs = np.array([[0, 1], [1, 0], [0, -1], [-1, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]])
    order = np.random.permutation(4)
    while head < tail:
        c = queue[head]
        head += 1
        cy, cx = c // n, c % n
        for d in range(8 if diagonal else 4):
            k = order[d] if d < 4 else d
            y, x = cy + dirs[k, 0], cx + dirs[k, 1]
            q = y * n + x
            if y < 1 or x < 1 or y > n - 2 or x > n - 2 or grid[y, x] != EMPTY or prev[q] != -2:
                continue
            if abs(x - SEED_COL) <= 1 and ra - 1 <= y <= rb + 1:
                continue
            ok = True
            arrived = False
            for yy in range(y - 1, y + 2):
                for xx in range(x - 1, x + 2):
                    if grid[yy, xx] == EMPTY or (yy == y and xx == x):
                        continue
                    if lab[yy, xx] == goal:
                        arrived = True
                    elif not (abs(y - sy) <= 1 and abs(x - sx) <= 1 and abs(yy - sy) <= 1 and abs(xx - sx) <= 1):
                        ok = False
            if not ok:
                continue
            prev[q] = c
            if arrived:
                while q != src:
                    grid[q // n, q % n] = SYN
                    q = prev[q]
                return True
            queue[tail] = q
            tail += 1
    return False


@njit(cache=True)
def _random_wire(grid, n):
    src = _pick_neuron(grid, n, NEURONS) if np.random.random() < 0.6 else _pick(grid, n, ANY)
    dst = _pick_neuron(grid, n, TARGETS)
    if src >= 0 and dst >= 0:
        _draw_wire(grid, n, src, dst, np.random.random() < 0.5)


@njit(cache=True)
def _erase_wire(grid, n):
    """Erase a random synapse pixel and the wire it belongs to, up to the next junction or neuron."""
    c = _pick(grid, n, SYNAPSES)
    if c < 0:
        return
    stack = [c]
    while stack:
        c = stack.pop()
        y, x = c // n, c % n
        if grid[y, x] != SYN:
            continue
        links = 0
        for yy in range(y - 1, y + 2):
            for xx in range(x - 1, x + 2):
                links += (yy != y or xx != x) and grid[yy, xx] == SYN
        if links > 2:
            continue
        grid[y, x] = EMPTY
        for yy in range(y - 1, y + 2):
            for xx in range(x - 1, x + 2):
                if grid[yy, xx] == SYN:
                    stack.append(yy * n + xx)


@njit(cache=True)
def _fill(grid, n, y, x, h, w, token):
    """Paint an h x w rectangle. False if it does not fit."""
    if y < 1 or x < SEED_COL + 2 or y + h > n - 1 or x + w > n - 1:
        return False
    grid[y:y + h, x:x + w] = token
    return True


@njit(cache=True)
def _move_neuron(grid, n):
    """Move a hidden or output neuron by a few pixels; synapse pixels in its way are painted over."""
    c = _pick_neuron(grid, n, TARGETS)
    lab, _ = components(grid, n)
    label = lab[c // n, c % n]
    token = grid[c // n, c % n]
    dy, dx = _ri(5) - 2, _ri(5) - 2
    fill = SYN if token == OUT and _ri(2) else EMPTY
    for y in range(n):
        for x in range(n):
            if lab[y, x] == label:
                grid[y, x] = fill
    for y in range(n):
        for x in range(n):
            if lab[y, x] == label and 0 < y + dy < n - 1 and SEED_COL + 1 < x + dx < n - 1:
                grid[y + dy, x + dx] = token


@njit(cache=True)
def _mutate_grid(grid, n, block):
    u = np.random.random()
    if u < 0.25:
        _random_wire(grid, n)
    elif u < 0.35:
        _erase_wire(grid, n)
    elif u < 0.48:                                          # re-route: erase a wire, draw another
        _erase_wire(grid, n)
        _random_wire(grid, n)
    elif u < 0.68:                                          # single synapse pixels
        c = _pick(grid, n, ANY)
        y, x = c // n + _ri(3) - 1, c % n + _ri(3) - 1
        if grid[y, x] == EMPTY:
            grid[y, x] = SYN
        elif grid[y, x] == SYN:
            grid[y, x] = EMPTY
    elif u < 0.80:
        _move_neuron(grid, n)
    elif u < 0.92:                                          # new, bigger, recoloured or erased neuron
        v = np.random.random()
        c = _pick_neuron(grid, n, HIDDEN)
        if v < 0.3 or c < 0:
            c = _pick(grid, n, SYNAPSES)
            if c >= 0:
                _fill(grid, n, c // n - _ri(block), c % n - _ri(block), block, block, HID + _ri(4))
        elif v < 0.4:                                       # one more row or column
            _fill(grid, n, c // n - _ri(block), c % n - _ri(block), block, block, grid[c // n, c % n])
        else:
            lab, _ = components(grid, n)
            label = lab[c // n, c % n]
            token = HID + _ri(4) if v < 0.75 else (SYN if v < 0.85 and block == 1 else EMPTY)
            for y in range(n):
                for x in range(n):
                    if lab[y, x] == label:
                        grid[y, x] = token
    else:                                                   # input pixels
        ra, rb = seed_rows(n)
        y, x = ra - 1 + _ri(rb - ra + 3), SEED_COL - 1 + _ri(3)
        if grid[y, x] == INPUT:
            grid[y, x] = EMPTY
        elif not (x == SEED_COL and (y == ra or y == rb)):
            grid[y, x] = INPUT
            yy, xx = ra - 1 + _ri(rb - ra + 3), SEED_COL - 1 + _ri(3)
            if grid[yy, xx] == INPUT and (yy != y or xx != x) and _ri(2):
                grid[yy, xx] = EMPTY                        # moved instead of added


# ------------------------------------------------------------------------------------ rule mutations


@njit(cache=True)
def _num_rules(rules):
    m = 0
    while m < RULES and rules[m, 4] != 0:
        m += 1
    return m


@njit(cache=True)
def _delete_rule(rules, pos):
    for r in range(pos, RULES - 1):
        rules[r] = rules[r + 1]
    rules[RULES - 1] = 0


@njit(cache=True)
def _insert_rule(rules, pos, pattern, out):
    if rules[RULES - 1, 4] != 0:                            # table full: make room
        _delete_rule(rules, _ri(RULES))
        pos = min(pos, RULES - 1)
    for r in range(RULES - 1, pos, -1):
        rules[r] = rules[r - 1]
    rules[pos, :9] = pattern
    rules[pos, 9] = out


@njit(cache=True)
def _run(grid, rules, n, c, steps):
    lab = np.zeros((1, 1), dtype=np.int32)
    g, _, _ = simulate(grid, pack(expand(rules)), n, CASE_A[c], CASE_B[c], steps, lab, 0, 0)
    return g


@njit(cache=True)
def _waiting_pixel(g, n, token):
    """Random pixel that sees a value but has none yet (of one token, or 0 for any), or -1."""
    chosen = -1
    seen = 0.0
    for y in range(1, n - 1):
        for x in range(1, n - 1):
            if g[y, x] <= FALSE or (token and g[y, x] != token):
                continue
            for k in range(9):
                v = g[y + k // 3 - 1, x + k % 3 - 1]
                if v == TRUE or v == FALSE:
                    w = 1.0 if g[y, x] == SYN else 3.0
                    seen += w
                    if np.random.random() < w / seen:
                        chosen = y * n + x
                    break
    return chosen


@njit(cache=True)
def _observed_rule(grid, rules, n):
    """New rule from a 3x3 window that occurs in a run: a pixel that sees a value but has not reacted."""
    g = _run(grid, rules, n, _ri(4), n if np.random.random() < 0.6 else _ri(n))
    c = _waiting_pixel(g, n, 0)
    if c < 0:
        return
    y, x = c // n, c % n
    centre = g[y, x]
    conducts = centre == SYN or centre == INPUT
    out = TRUE if _ri(2) else FALSE
    pattern = np.full(9, WILD, dtype=np.int8)
    values = 0
    for k in range(9):
        v = g[y + k // 3 - 1, x + k % 3 - 1]
        if k == 4:
            pattern[k] = v
        elif v == TRUE or v == FALSE:
            if (v == out or not conducts) and np.random.random() < 0.85:
                pattern[k] = v
                values += 1
        elif np.random.random() < 0.06:
            pattern[k] = v
    if values:
        _insert_rule(rules, _ri(_num_rules(rules) + 1), pattern, out)
        if conducts and _ri(2):                             # the same for the other truth value
            for k in range(9):
                if pattern[k] == out:
                    pattern[k] = TRUE + FALSE - out
            _insert_rule(rules, _ri(_num_rules(rules) + 1), pattern, TRUE + FALSE - out)


@njit(cache=True)
def _new_response(grid, rules, n, token):
    """
    Rewrite all rules of one hidden / output type as a random threshold response to the windows its
    pixels get to see, one window at a time until none of them waits. Rule by rule this is a fitness
    valley: a neuron is useless until it answers in all four cases.
    """
    trial = rules.copy()
    for r in range(RULES - 1, -1, -1):
        if trial[r, 4] == token:
            _delete_rule(trial, r)
    limit = _ri(5) - 1                                      # TRUE if #TRUE - #FALSE >= limit ...
    flip = _ri(2) == 1                                      # ... or the other way round
    keep = 1.0 if _ri(2) else 0.7                           # how many of the values seen go into the pattern
    first = _ri(4)
    for i in range(12):
        c = -1
        for d in range(4):
            g = _run(grid, trial, n, (first + i + d) % 4, n)
            c = _waiting_pixel(g, n, token)
            if c >= 0:
                break
        if c < 0 or _num_rules(trial) >= RULES:
            break
        y, x = c // n, c % n
        pattern = np.full(9, WILD, dtype=np.int8)
        net = 0
        values = 0
        for k in range(9):
            v = g[y + k // 3 - 1, x + k % 3 - 1]
            if (v == TRUE or v == FALSE) and np.random.random() < keep:
                pattern[k] = v
                values += 1
                net += 1 if v == TRUE else -1
        if values:
            pattern[4] = token
            _insert_rule(trial, 0 if _ri(2) else _num_rules(trial), pattern, TRUE if (net >= limit) != flip else FALSE)
    rules[:] = trial


@njit(cache=True)
def _add_neuron(grid, rules, n, block):
    """Paint a hidden neuron, preferably of an unused type, with two wires or so to it and one from it."""
    used = np.zeros(13, dtype=np.bool_)
    for y in range(n):
        for x in range(n):
            used[grid[y, x]] = True
    token = HID + _ri(4)
    for _ in range(8):
        if used[token]:
            token = HID + _ri(4)
    free = False
    for _ in range(30):
        y, x = 1 + _ri(n - 1 - block), 4 + _ri(n - 4 - block)
        free = True
        for yy in range(y - 1, y + block + 1):
            for xx in range(x - 1, x + block + 1):
                free &= grid[yy, xx] == EMPTY
        if free:
            break
    if not free:
        return
    c = y * n + x
    trial = grid.copy()
    trial[y:y + block, x:x + block] = token
    wires = 0
    for _ in range(2 + _ri(2)):
        for _ in range(4):
            src = _pick_neuron(trial, n, NEURONS) if _ri(2) else _pick(trial, n, ANY)
            if trial[src // n, src % n] != OUT and _draw_wire(trial, n, src, c, _ri(2) == 1):
                wires += 1
                break
    if wires == 0:
        return
    if _ri(4):
        dst = _pick_neuron(trial, n, TARGETS)
        for _ in range(4):
            if _draw_wire(trial, n, (y + _ri(block)) * n + x + _ri(block), dst, _ri(2) == 1):
                break
    if viable(trial, n, block):
        grid[:] = trial
        _new_response(grid, rules, n, token)
        if _ri(2):
            _new_response(grid, rules, n, trial[dst // n, dst % n] if _ri(2) else OUT)


@njit(cache=True)
def _mutate_rules(grid, rules, n):
    u = np.random.random()
    m = _num_rules(rules)
    if u < 0.40 or m == 0:
        _observed_rule(grid, rules, n)
    elif u < 0.62:
        c = _pick_neuron(grid, n, TARGETS)
        _new_response(grid, rules, n, grid[c // n, c % n])
    elif u < 0.78:
        _delete_rule(rules, _ri(m))
    elif u < 0.86 and m > 1:
        a, b = _ri(m), _ri(m)
        t = rules[a].copy()
        rules[a] = rules[b]
        rules[b] = t
    else:
        r, k = _ri(m), _ri(9)
        if k == 4:
            rules[r, 9] = TRUE if rules[r, 9] == FALSE else FALSE
        else:
            rules[r, k] = WILD if np.random.random() < 0.7 else (TRUE if _ri(2) else FALSE)


@njit(cache=True)
def _drop_illegal(rules):
    """Illegal rules have no effect but would fill the table unnoticed."""
    keep = legal_rules(rules)
    for i in range(RULES):
        if i < len(keep):
            rules[i] = rules[keep[i]]
        else:
            rules[i] = 0


@njit(cache=True)
def random_genome(n, block):
    """A random cluster of input pixels, some hidden neurons, an output, some wires, no rules."""
    ra, rb = seed_rows(n)
    while True:
        genome = np.zeros(n * n + RULES * RULE_LEN, dtype=np.int8)
        genome[:n * n] = EMPTY
        grid, _ = split(genome, n)
        for y in range(ra - 1, rb + 2):
            for x in range(SEED_COL - 1, SEED_COL + 2):
                if (x != SEED_COL or (y != ra and y != rb)) and _ri(2):
                    grid[y, x] = INPUT
        grid[1 + _ri(n - 2), n - 2 - _ri(n // 4)] = OUT
        for _ in range(1 + _ri(3)):
            _fill(grid, n, 1 + _ri(n - 1 - block), 5 + _ri(n - 5 - block), block, block, HID + _ri(4))
        if (grid == INPUT).sum() < 4:
            continue
        for _ in range(3 + _ri(6)):
            _random_wire(grid, n)
        if viable(grid, n, block):
            return genome


# ------------------------------------------------------------------------------------ archive


def new_archive(n, per_niche=16):
    """(genomes, fits, counts, slots). ``slots`` maps key -> niche; its last entry is the next free one."""
    slots = np.full(KEYS + 1, -1, dtype=np.int32)
    slots[KEYS] = 0
    return (
        np.zeros((MAX_NICHES, per_niche, n * n + RULES * RULE_LEN), dtype=np.int8),
        np.full((MAX_NICHES, per_niche), -9.0),
        np.zeros(MAX_NICHES, dtype=np.int64),
        slots,
    )


@njit(cache=True)
def _insert(archive, fits, counts, slots, g, f, key):
    niche = slots[key]
    if niche < 0:
        niche = slots[KEYS]
        if niche >= archive.shape[0]:
            return
        slots[key] = niche
        slots[KEYS] += 1
    cap = archive.shape[1]
    if counts[niche] < cap:
        k = counts[niche]
        counts[niche] += 1
    else:
        k = _ri(cap)
        for _ in range(2):
            q = _ri(cap)
            if fits[niche, q] < fits[niche, k]:
                k = q
        if f < fits[niche, k]:
            return
    archive[niche, k] = g
    fits[niche, k] = f


@njit(cache=True)
def init_archive(archive, fits, counts, slots, n, block, min_hidden, size):
    for _ in range(size):
        g = random_genome(n, block)
        f, key, _, _, _ = evaluate(g, n, min_hidden)
        _insert(archive, fits, counts, slots, g, f, key)


@njit(cache=True)
def evolve_chunk(archive, fits, counts, slots, best, best_stats, n, block, min_hidden, evals, refine):
    """
    ``evals`` steps of quality-diversity search. Grids that compute different functions do not compete,
    so useful parts survive while the output is stuck at a 2/4 or 3/4-correct dead end.
    best_stats = (fitness, correct, needed). Once ``min_hidden`` is reached, a fraction ``refine`` of the steps starts
    from the best genome. Changes that make no difference to its fitness are accepted.
    """
    done = 0
    while done < evals:
        used = slots[KEYS]
        niche = _ri(used)
        if np.random.random() < 0.5:                        # half the time prefer promising niches
            for _ in range(3):
                q = _ri(used)
                if fits[q].max() > fits[niche].max():
                    niche = q
        k = _ri(counts[niche])
        for _ in range(2):
            q = _ri(counts[niche])
            if fits[niche, q] > fits[niche, k]:
                k = q
        g = archive[niche, k].copy()
        if best_stats[1] == 4 and best_stats[2] >= min_hidden and np.random.random() < refine:
            g[:] = best
        grid, rules = split(g, n)
        if np.random.random() < 0.12:                       # rules are position-free, so they transplant
            other = _ri(used)
            g[n * n:] = archive[other, _ri(counts[other])][n * n:]
        for _ in range(1 + (np.random.random() < 0.5) + (np.random.random() < 0.3)):
            u = np.random.random()
            if u < 0.55:
                if u < 0.10:
                    _add_neuron(grid, rules, n, block)
                else:
                    _mutate_grid(grid, n, block)
                if not viable(grid, n, block):
                    break
            else:
                _mutate_rules(grid, rules, n)
        if not viable(grid, n, block):
            continue
        _drop_illegal(rules)
        done += 1
        f, key, correct, needed, mixed = evaluate(g, n, min_hidden)
        if mixed:                                           # discard: wires must not compute
            continue
        _insert(archive, fits, counts, slots, g, f, key)
        if f >= best_stats[0]:
            best[:] = g
            best_stats[0], best_stats[1], best_stats[2] = f, correct, needed
