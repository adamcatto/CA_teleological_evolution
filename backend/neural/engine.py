"""
Compiled (numba) search: evolves an initial pixel grid together with local rules that move particles.

The two input values are the only TRUE / FALSE pixels at the start. Each turns into an intermediate particle,
which moves along the axon (SYNAPSE) pixels, one pixel per step. Particles can change type and merge only
next to a hidden neuron. The particle that reaches the output pixel turns it into TRUE or FALSE. Nothing is
ever copied: each rule leaves at most as many truth values and particles as it found.

Genome: flat ``int8`` vector = the n x n initial grid, then RULES x 6 genes (kind, a, b, body, out, turn);
kind 0 = unused slot. ``expand`` lists the explicit 3x3 -> 3x3 rules of a genome. They run in
``NeuralXORAutomaton`` with ``AtomicRuleSet`` (``backend/rule.py``). ``simulate`` is a fast version of that
for one input case; ``tests/test_neural_evolution.py`` compares the two pixel by pixel.
"""
import numpy as np
from numba import njit

from ..vocabulary import ParticleVocabulary as V

EMPTY = int(V.EMPTY)
TRUE = int(V.TRUE)
FALSE = int(V.FALSE)
INPUT = int(V.INPUT_NEURON)
HID = int(V.HIDDEN_NEURON_1)
SYN = int(V.SYNAPSE)
OUT = int(V.OUTPUT_NEURON)
TRAIL = int(V.SYNAPSE_RECOVERING)
P1 = int(V.PARTICLE_1)
TYPES = 4                   # particle types, and hidden neuron types

# Rule kinds. a, b: what is at the centre and at the neighbour; body: hidden neuron token next to the centre
EMIT = 1                    # truth value a below an INPUT_NEURON -> INPUT_NEURON, particle ``out`` on the neighbouring axon pixel
MOVE = 2                    # particle a moves to the neighbouring axon pixel
REACT = 3                   # the same next to a body: the particle becomes ``out`` on the way
MERGE = 4                   # particles a and b next to a body become one particle ``out``
WAIT = 5                    # particle a stays where it is next to a body
READ = 6                    # particle a -> the neighbouring OUTPUT_NEURON becomes the truth value ``out``

RULES = 24
GENE = 6
MAX_EXPLICIT = RULES * 56 + 1

# Input cases in the automaton's order: T F, F T, T T, F F
CASE_A = np.array([TRUE, FALSE, TRUE, FALSE], dtype=np.int8)
CASE_B = np.array([FALSE, TRUE, TRUE, FALSE], dtype=np.int8)
TARGET = np.array([TRUE, TRUE, FALSE, FALSE], dtype=np.int8)

# The 8 neighbours, clockwise from above
DY = np.array([-1, -1, 0, 1, 1, 1, 0, -1])
DX = np.array([0, 1, 1, 1, 0, -1, -1, -1])

# Archive niche: answer in each case (none, TRUE, FALSE), cases in which the particles merged, bodies used
KEYS = 81 * 5 * 4
KEEP = 24                   # genomes per niche


@njit(cache=True)
def seed_cells(n):
    """
    (row, column of A, column of B): two separate pixels near the upper edge. The pixel above each is an
    INPUT_NEURON. It tells an input value, which leaves as a particle, from the answer, which stays.
    """
    return 2, n // 4, n - 1 - n // 4


@njit(cache=True)
def is_hidden(t):
    return HID <= t < HID + TYPES


@njit(cache=True)
def is_particle(t):
    return P1 <= t < P1 + TYPES


@njit(cache=True)
def _in_stamp(y, x, size):
    """Shape of a hidden neuron: a size x size square, from 4 up without its corners."""
    return size < 4 or not (y in (0, size - 1) and x in (0, size - 1))


@njit(cache=True)
def components(grid, n):
    """(labels, count): hidden neurons (8-neighbourhood, same token) numbered from 1; 0 elsewhere."""
    lab = np.zeros((n, n), dtype=np.int32)
    count = 0
    stack = np.empty(n * n, dtype=np.int32)
    for y in range(n):
        for x in range(n):
            if lab[y, x] or not is_hidden(grid[y, x]):
                continue
            count += 1
            lab[y, x] = count
            stack[0] = y * n + x
            m = 1
            while m:
                m -= 1
                cy, cx = stack[m] // n, stack[m] % n
                for k in range(8):
                    yy, xx = cy + DY[k], cx + DX[k]
                    if lab[yy, xx] == 0 and grid[yy, xx] == grid[y, x]:
                        lab[yy, xx] = count
                        stack[m] = yy * n + xx
                        m += 1
    return lab, count


@njit(cache=True)
def viable(grid, n):
    """
    Layout limits on the initial grid.
      * only EMPTY, SYNAPSE, hidden neuron and one OUTPUT_NEURON pixel, and INPUT_NEURON above the two input
        pixels, which are EMPTY here
      * tissue stays one pixel away from the border (border pixels have no full 3x3 window)
      * the output pixel is in the lower quarter
      * axons are thin: no 2 x 2 square of SYNAPSE pixels
    Hidden neurons are only ever painted, moved and erased as a whole (``_stamp``).
    """
    r, ca, cb = seed_cells(n)
    if grid[r, ca] != EMPTY or grid[r, cb] != EMPTY or grid[r - 1, ca] != INPUT or grid[r - 1, cb] != INPUT:
        return False
    outs = 0
    for y in range(n):
        for x in range(n):
            t = grid[y, x]
            if t == EMPTY:
                continue
            if y < 1 or x < 1 or y > n - 2 or x > n - 2:
                return False
            if t == OUT:
                outs += 1
                if y < n - n // 4 - 1:
                    return False
            if t == SYN and grid[y, x + 1] == SYN and grid[y + 1, x] == SYN and grid[y + 1, x + 1] == SYN:
                return False
    return outs == 1


# ------------------------------------------------------------------------------------ dynamics


@njit(cache=True)
def _direction(turn, i):
    """The i-th neighbour a gene tries: ``turn`` holds the first one and the sense of rotation."""
    return (turn + i) % 8 if turn < 8 else (turn - i) % 8


@njit(cache=True)
def _explicit(genes):
    """(patterns, outputs, gene index), each rule 9 pixels row by row; 0 = any / unchanged."""
    pat = np.zeros((MAX_EXPLICIT, 9), dtype=np.int8)
    out = np.zeros((MAX_EXPLICIT, 9), dtype=np.int8)
    src = np.full(MAX_EXPLICIT, -1, dtype=np.int64)
    m = 0
    for r in range(RULES):
        kind, a, b, body, o, turn = genes[r]
        if kind == 0:
            continue
        for i in range(1 if kind == WAIT else 8):
            d = _direction(turn, i)
            at = 4 + 3 * DY[d] + DX[d]
            for j in range(8 if kind in (REACT, MERGE, WAIT) else 1):
                bodily = kind in (REACT, MERGE, WAIT)
                if (bodily and kind != WAIT and j == d) or (kind == EMIT and d == 0):
                    continue
                src[m] = r
                pat[m, 4] = a
                if kind == EMIT:
                    pat[m, 1] = INPUT
                if bodily:
                    pat[m, 4 + 3 * DY[j] + DX[j]] = body
                if kind == WAIT:
                    out[m, 4] = a
                elif kind == MERGE:
                    pat[m, at] = b
                    out[m, 4] = o
                    out[m, at] = TRAIL
                else:
                    pat[m, at] = OUT if kind == READ else SYN
                    out[m, 4] = INPUT if kind == EMIT else TRAIL
                    out[m, at] = o
                m += 1
    pat[m, 4] = TRAIL                                       # always there: a used axon pixel recovers
    out[m, 4] = SYN
    m += 1
    return pat[:m], out[:m], src[:m]


def expand(genes):
    """The explicit rules of the genes, in order: (patterns, outputs), each (E, 3, 3)."""
    pat, out, _ = _explicit(genes)
    return pat.reshape(-1, 3, 3).astype(int), out.reshape(-1, 3, 3).astype(int)


@njit(cache=True)
def simulate(grid, genes, n, a, b, max_steps):
    """
    One input case: (grid at the end, steps, settled, merges, closest). In every step each rule in turn is
    applied where it matches, unless another rule has already written to one of its pixels in this step.
    ``closest`` = smallest distance the two carriers got to each other, and to the output pixel.
    """
    g = grid.copy()
    r, ca, cb = seed_cells(n)
    g[r, ca] = a
    g[r, cb] = b
    pos = np.array([r * n + ca, r * n + cb])                # carriers (truth value or particle), by position
    count = 2
    trail = np.empty(4 * n * n, dtype=np.int32)
    trails = 0
    written = np.full((n, n), -1, dtype=np.int32)
    oy, ox = 0, 0
    for y in range(n):
        for x in range(n):
            if grid[y, x] == OUT:
                oy, ox = y, x
    merges = 0
    near = 2 * n
    goal = 2 * n
    for step in range(max_steps):
        changed = False
        old = trails
        for q in range(RULES):
            kind = genes[q, 0]
            if kind == 0:
                continue
            ga = genes[q, 1]
            present = False
            for i in range(count):
                present |= g[pos[i] // n, pos[i] % n] == ga
            if not present:
                continue
            bodily = kind in (REACT, MERGE, WAIT)
            want = genes[q, 2] if kind == MERGE else (OUT if kind == READ else SYN)
            for i in range(1 if kind == WAIT else 8):
                d = _direction(genes[q, 5], i)
                for j in range(8 if bodily else 1):
                    if bodily and kind != WAIT and j == d:
                        continue
                    p = 0
                    while p < count:
                        y, x = pos[p] // n, pos[p] % n
                        p += 1
                        if g[y, x] != ga or written[y, x] == step:
                            continue
                        if bodily and g[y + DY[j], x + DX[j]] != genes[q, 3]:
                            continue
                        if kind == WAIT:
                            written[y, x] = step
                            continue
                        if kind == EMIT and (d == 0 or g[y - 1, x] != INPUT):
                            continue
                        yy, xx = y + DY[d], x + DX[d]
                        if g[yy, xx] != want or written[yy, xx] == step:
                            continue
                        written[y, x] = step
                        written[yy, xx] = step
                        changed = True
                        if kind == MERGE:
                            g[y, x] = genes[q, 4]
                            g[yy, xx] = TRAIL
                            trail[trails] = yy * n + xx
                            trails += 1
                            merges += 1
                            pos[0] = y * n + x
                            count = 1
                            break
                        g[yy, xx] = genes[q, 4]
                        if kind == EMIT:
                            g[y, x] = INPUT
                        else:
                            g[y, x] = TRAIL
                            trail[trails] = y * n + x
                            trails += 1
                        pos[p - 1] = yy * n + xx
                # keep row-major order for the next rule
                if count == 2 and pos[0] > pos[1]:
                    pos[0], pos[1] = pos[1], pos[0]
        for i in range(old):
            g[trail[i] // n, trail[i] % n] = SYN
            changed = True
        for i in range(old, trails):
            trail[i - old] = trail[i]
        trails -= old
        if not changed:
            return g, step, True, merges, near, goal
        if count == 2:
            near = min(near, max(abs(pos[0] // n - pos[1] // n), abs(pos[0] % n - pos[1] % n)))
        for i in range(count):
            goal = min(goal, max(abs(pos[i] // n - oy), abs(pos[i] % n - ox)))
    return g, max_steps, False, merges, near, goal


@njit(cache=True)
def split(genome, n):
    return genome[:n * n].reshape((n, n)), genome[n * n:].reshape((RULES, GENE))


@njit(cache=True)
def _output(grid, n):
    for y in range(n):
        for x in range(n):
            if grid[y, x] == OUT:
                return y, x
    return 0, 0


@njit(cache=True)
def _right(g, n, c, oy, ox, settled):
    """The run ended with the XOR value at the output and nothing else left of the two inputs."""
    if not settled or g[oy, ox] != TARGET[c]:
        return False
    carriers = 0
    for y in range(n):
        for x in range(n):
            carriers += g[y, x] == TRUE or g[y, x] == FALSE or is_particle(g[y, x])
    return carriers == 1


@njit(cache=True)
def evaluate(genome, n, min_hidden):
    """
    (fitness, niche key, correct, needed).
      correct  cases (0..4) that end with the XOR value at the output pixel and no particle left
      needed   hidden neurons of a 4/4 solution that it breaks without
    """
    grid, genes = split(genome, n)
    limit = 3 * n
    oy, ox = _output(grid, n)
    correct = 0
    merged = 0
    key = 0
    fitness = 0.0
    total = 0
    for c in range(4):
        g, steps, settled, merges, near, goal = simulate(grid, genes, n, CASE_A[c], CASE_B[c], limit)
        correct += _right(g, n, c, oy, ox, settled)
        merged += merges > 0
        total += steps
        answer = 1 if g[oy, ox] == TRUE else (2 if g[oy, ox] == FALSE else 0)
        key = key * 3 + answer
        # Stepping stones: the particles meet, and one reaches the output
        fitness += 0.06 * ((answer > 0) + (merges > 0) - (near / n if merges == 0 else 0.0) - goal / n)
    fitness += correct / 4.0
    lab, count = components(grid, n)
    needed = 0
    if correct == 4:
        trial = grid.copy()
        for i in range(1, count + 1):
            for y in range(n):
                for x in range(n):
                    trial[y, x] = EMPTY if lab[y, x] == i else grid[y, x]
            for c in range(4):
                g, _, settled, _, _, _ = simulate(trial, genes, n, CASE_A[c], CASE_B[c], limit)
                if not _right(g, n, c, oy, ox, settled):
                    needed += 1
                    break
        fitness += 0.25 * min(needed, min_hidden) - 0.05 * (count - needed)
    axons = 0
    for y in range(n):
        for x in range(n):
            axons += grid[y, x] == SYN
    # Short axons, few rules, no detours. Only a tie-breaker until XOR is solved.
    tidy = 0.002 * axons + 0.004 * _num_rules(genes) + 0.0005 * total
    fitness -= tidy if correct == 4 else 0.1 * tidy
    return fitness, (key * 5 + merged) * 4 + min(needed if correct == 4 else count, 3), correct, needed


# ------------------------------------------------------------------------------------ pixel mutations


@njit(cache=True)
def seed_rng(seed):
    np.random.seed(seed)


@njit(cache=True)
def _ri(k):
    return np.random.randint(0, k)


@njit(cache=True)
def _pick(grid, n, token):
    """Random pixel (as y * n + x) with a token, or -1."""
    chosen = -1
    seen = 0
    for y in range(n):
        for x in range(n):
            if grid[y, x] == token:
                seen += 1
                if _ri(seen) == 0:
                    chosen = y * n + x
    return chosen


@njit(cache=True)
def _end_point(grid, n):
    """Where a new axon starts or ends: an input, the output or an axon pixel."""
    r, ca, cb = seed_cells(n)
    u = np.random.random()
    if u < 0.4:
        return r * n + (ca if _ri(2) else cb)
    c = _pick(grid, n, SYN) if u < 0.8 else -1
    return c if c >= 0 else _pick(grid, n, OUT)


@njit(cache=True)
def _draw_axon(grid, n, src, dst):
    """
    Paint SYNAPSE pixels along a shortest path of EMPTY pixels between two pixels. On its way the path stays
    clear of other axons, inputs and the output, but may run past hidden neurons.
    """
    r, ca, cb = seed_cells(n)
    prev = np.full(n * n, -2, dtype=np.int32)
    queue = np.empty(n * n, dtype=np.int32)
    prev[src] = -1
    queue[0] = src
    head, tail = 0, 1
    sy, sx, ty, tx = src // n, src % n, dst // n, dst % n
    first = np.random.permutation(8)
    while head < tail:
        c = queue[head]
        head += 1
        order = first if _ri(3) else np.random.permutation(8)
        for k in order:
            y, x = c // n + DY[k], c % n + DX[k]
            q = y * n + x
            if y < 1 or x < 1 or y > n - 2 or x > n - 2 or grid[y, x] != EMPTY or prev[q] != -2:
                continue
            if y == r and (x == ca or x == cb):
                continue
            arrived = max(abs(y - ty), abs(x - tx)) == 1
            clear = True
            for d in range(8):
                yy, xx = y + DY[d], x + DX[d]
                busy = grid[yy, xx] == SYN or grid[yy, xx] == OUT or (yy == r and (xx == ca or xx == cb))
                if busy and max(abs(yy - sy), abs(xx - sx)) > 1 and max(abs(yy - ty), abs(xx - tx)) > 1:
                    clear = False
            if not clear:
                continue
            prev[q] = c
            if arrived:
                while q != src:
                    grid[q // n, q % n] = SYN
                    q = prev[q]
                return
            queue[tail] = q
            tail += 1


@njit(cache=True)
def _random_axon(grid, n):
    src, dst = _end_point(grid, n), _end_point(grid, n)
    if src != dst:
        _draw_axon(grid, n, src, dst)


@njit(cache=True)
def _erase_axon(grid, n):
    """Erase a random axon pixel and the axon it belongs to, up to the next junctions."""
    c = _pick(grid, n, SYN)
    if c < 0:
        return
    stack = [c]
    while stack:
        c = stack.pop()
        y, x = c // n, c % n
        if grid[y, x] != SYN:
            continue
        links = 0
        for k in range(8):
            links += grid[y + DY[k], x + DX[k]] == SYN
        if links > 2:
            continue
        grid[y, x] = EMPTY
        for k in range(8):
            if grid[y + DY[k], x + DX[k]] == SYN:
                stack.append((y + DY[k]) * n + x + DX[k])


@njit(cache=True)
def _fits(grid, n, size, y0, x0):
    """A hidden neuron here would be clear of the border, the inputs, the output, axons and by 2 of others."""
    r, ca, cb = seed_cells(n)
    if y0 < r + 2 or x0 < 1 or y0 + size > n - 1 or x0 + size > n - 1:
        return False
    for y in range(max(0, y0 - 2), min(n, y0 + size + 2)):
        for x in range(max(0, x0 - 2), min(n, x0 + size + 2)):
            if is_hidden(grid[y, x]):
                return False
    for y in range(size):
        for x in range(size):
            if _in_stamp(y, x, size) and grid[y0 + y, x0 + x] != EMPTY:
                return False
    return True


@njit(cache=True)
def _stamp(grid, n, size, y0, x0, token):
    """Paint a hidden neuron, if it fits."""
    if not _fits(grid, n, size, y0, x0):
        return False
    for y in range(size):
        for x in range(size):
            if _in_stamp(y, x, size):
                grid[y0 + y, x0 + x] = token
    return True


@njit(cache=True)
def _add_body(grid, n, size, at):
    """A new hidden neuron next to pixel ``at``, or next to a random axon pixel if that is -1."""
    token = HID + _ri(TYPES)
    for _ in range(20):
        c = at if at >= 0 else _pick(grid, n, SYN)
        if c < 0:
            return
        if _stamp(grid, n, size, c // n - size + _ri(size + 2), c % n - size + _ri(size + 2), token):
            return


@njit(cache=True)
def _change_body(grid, n, size):
    """Move, recolour or erase a random hidden neuron."""
    lab, count = components(grid, n)
    if count == 0:
        return
    label = 1 + _ri(count)
    y0, x0 = n, n
    token = 0
    for y in range(n):
        for x in range(n):
            if lab[y, x] == label:
                y0, x0 = min(y0, y), min(x0, x)
                token = grid[y, x]
                grid[y, x] = EMPTY
    u = np.random.random()
    if u < 0.25:
        return
    if u < 0.5:
        _stamp(grid, n, size, y0, x0, HID + _ri(TYPES))
    else:
        _stamp(grid, n, size, y0 + _ri(5) - 2, x0 + _ri(5) - 2, token)


@njit(cache=True)
def _mutate_grid(grid, genes, n, size):
    u = np.random.random()
    if u < 0.2:
        _random_axon(grid, n)
    elif u < 0.3:
        _erase_axon(grid, n)
    elif u < 0.5:                                           # re-route
        _erase_axon(grid, n)
        _random_axon(grid, n)
    elif u < 0.65:                                          # a single axon pixel
        c = _pick(grid, n, SYN)
        if c >= 0:
            y, x = c // n + _ri(3) - 1, c % n + _ri(3) - 1
            if grid[y, x] == EMPTY:
                grid[y, x] = SYN
            elif grid[y, x] == SYN:
                grid[y, x] = EMPTY
    elif u < 0.75:                                          # shift an axon pixel sideways
        c = _pick(grid, n, SYN)
        if c >= 0:
            y, x = c // n + _ri(3) - 1, c % n + _ri(3) - 1
            if grid[y, x] == EMPTY:
                grid[y, x] = SYN
                grid[c // n, c % n] = EMPTY
    elif u < 0.8:
        c = _pick(grid, n, OUT)
        y, x = c // n + _ri(3) - 1, c % n + _ri(3) - 1
        if not is_hidden(grid[y, x]):
            grid[c // n, c % n] = SYN if _ri(2) else EMPTY
            grid[y, x] = OUT
    elif u < 0.9:
        _add_body(grid, n, size, _carrier_at(grid, genes, n)[1] if _ri(2) else -1)
    else:
        _change_body(grid, n, size)


# ------------------------------------------------------------------------------------ rule mutations


@njit(cache=True)
def _num_rules(genes):
    m = 0
    for r in range(RULES):
        m += genes[r, 0] != 0
    return m


@njit(cache=True)
def _random_gene(grid, n):
    """A random rule. The body, if it has one, is of a type that is on the grid."""
    gene = np.zeros(GENE, dtype=np.int8)
    kind = 1 + _ri(6)
    c = -1
    for t in np.random.permutation(TYPES):
        if c < 0:
            c = _pick(grid, n, HID + t)
    if c < 0 and kind in (REACT, MERGE, WAIT):
        kind = MOVE
    gene[0] = kind
    gene[1] = (TRUE if _ri(2) else FALSE) if kind == EMIT else P1 + _ri(TYPES)
    if kind == MERGE:
        gene[2] = P1 + _ri(TYPES)
    if kind in (REACT, MERGE, WAIT):
        gene[3] = grid[c // n, c % n]
    gene[4] = P1 + _ri(TYPES)
    if kind == MOVE or kind == WAIT:
        gene[4] = gene[1]
    elif kind == READ:
        gene[4] = TRUE if _ri(2) else FALSE
    gene[5] = 0 if kind == WAIT else _ri(16)
    return gene


@njit(cache=True)
def _carrier_at(grid, genes, n):
    """(grid, y, x) of a truth value or particle at a random moment, or at the end, of a random case."""
    c = _ri(4)
    steps = 3 * n if _ri(2) else _ri(2 * n)
    g, _, _, _, _, _ = simulate(grid, genes, n, CASE_A[c], CASE_B[c], steps)
    chosen = -1
    seen = 0
    for y in range(1, n - 1):
        for x in range(1, n - 1):
            if is_particle(g[y, x]) or g[y, x] == TRUE or g[y, x] == FALSE:
                if grid[y, x] == OUT:
                    continue
                seen += 1
                if _ri(seen) == 0:
                    chosen = y * n + x
    return g, chosen


@njit(cache=True)
def _observed_gene(grid, genes, n):
    """A random rule for a situation that occurs in a run: what a carrier has next to it there."""
    gene = np.zeros(GENE, dtype=np.int8)
    g, c = _carrier_at(grid, genes, n)
    if c < 0:
        return gene
    y, x = c // n, c % n
    body = 0
    options = np.zeros(8, dtype=np.int64)                   # directions in which something can happen
    m = 0
    for d in range(8):
        t = g[y + DY[d], x + DX[d]]
        if is_hidden(t):
            body = t
        if t == SYN or t == OUT or is_particle(t):
            options[m] = d
            m += 1
    if m == 0:
        return gene
    d = options[_ri(m)]
    t = g[y + DY[d], x + DX[d]]
    gene[1] = g[y, x]
    gene[4] = P1 + _ri(TYPES)
    gene[5] = d + 8 * _ri(2)
    if not is_particle(g[y, x]):
        gene[0] = EMIT if t == SYN else 0
    elif t == OUT:
        gene[0] = READ
        gene[4] = TRUE if _ri(2) else FALSE
    elif is_particle(t):
        gene[0] = MERGE if body else 0
        gene[2] = t
        gene[3] = body
    elif body and _ri(3):
        gene[3] = body
        gene[0] = REACT if _ri(2) else WAIT
        if gene[0] == WAIT:
            gene[4] = gene[1]
            gene[5] = 0
    else:
        gene[0] = MOVE
        gene[4] = gene[1]
    return gene


@njit(cache=True)
def _mutate_rules(genes, grid, n):
    m = _num_rules(genes)                                   # used slots come first, in order
    u = np.random.random()
    if u < 0.5 or m == 0:
        if m == RULES:
            return
        gene = _observed_gene(grid, genes, n) if _ri(4) else _random_gene(grid, n)
        if gene[0] == 0:
            return
        pos = 0 if _ri(2) else _ri(m + 1)
        for r in range(m, pos, -1):
            genes[r] = genes[r - 1]
        genes[pos] = gene
    elif u < 0.65:
        for r in range(_ri(m), RULES - 1):
            genes[r] = genes[r + 1]
        genes[RULES - 1] = 0
    elif u < 0.75:
        a, b = _ri(m), _ri(m)
        for k in range(GENE):
            genes[a, k], genes[b, k] = genes[b, k], genes[a, k]
    else:
        r = _ri(m)
        kind = genes[r, 0]
        v = _ri(3)
        if v == 0 and kind != WAIT:
            genes[r, 5] = _ri(16)
        elif v == 1 and kind in (EMIT, REACT, MERGE):
            genes[r, 4] = P1 + _ri(TYPES)
        elif v == 1 and kind == READ:
            genes[r, 4] = TRUE + FALSE - genes[r, 4]
        elif kind in (REACT, MERGE, READ):
            genes[r, 1] = P1 + _ri(TYPES)


@njit(cache=True)
def random_genome(n, size):
    """An output pixel, some random axons and hidden neurons, no rules."""
    while True:
        genome = np.zeros(n * n + RULES * GENE, dtype=np.int8)
        genome[:n * n] = EMPTY
        grid, _ = split(genome, n)
        r, ca, cb = seed_cells(n)
        grid[r - 1, ca] = grid[r - 1, cb] = INPUT
        grid[n - 2 - _ri(n // 4), 1 + _ri(n - 2)] = OUT
        for _ in range(3 + _ri(4)):
            _random_axon(grid, n)
        for _ in range(_ri(4)):
            _add_body(grid, n, size, -1)
        if viable(grid, n):
            return genome


# ------------------------------------------------------------------------------------ archive


def new_archive(n):
    """(genomes, fits, counts) with one row per niche."""
    return (
        np.zeros((KEYS, KEEP, n * n + RULES * GENE), dtype=np.int8),
        np.full((KEYS, KEEP), -9.0),
        np.zeros(KEYS, dtype=np.int64),
    )


@njit(cache=True)
def _insert(archive, fits, counts, g, f, key):
    if counts[key] < KEEP:
        k = counts[key]
        counts[key] += 1
    else:
        k = _ri(KEEP)
        for _ in range(2):
            q = _ri(KEEP)
            if fits[key, q] < fits[key, k]:
                k = q
        if f < fits[key, k]:
            return
    archive[key, k] = g
    fits[key, k] = f


@njit(cache=True)
def init_archive(archive, fits, counts, n, size, min_hidden, amount):
    for _ in range(amount):
        g = random_genome(n, size)
        f, key, _, _ = evaluate(g, n, min_hidden)
        _insert(archive, fits, counts, g, f, key)


@njit(cache=True)
def evolve_chunk(archive, fits, counts, best, best_stats, n, size, min_hidden, evals, refine):
    """
    ``evals`` steps of quality-diversity search. Grids that behave differently do not compete, so useful
    parts survive while the answers are stuck at 2/4 or 3/4. best_stats = (fitness, correct, needed). Once
    ``min_hidden`` is reached, a fraction ``refine`` of the steps starts from the best genome.
    """
    done = 0
    used = np.nonzero(counts)[0]
    while done < evals:
        if done % 200 == 0:
            used = np.nonzero(counts)[0]
        niche = used[_ri(len(used))]
        if _ri(2):                                          # half the time prefer promising niches
            for _ in range(3):
                q = used[_ri(len(used))]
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
        grid, genes = split(g, n)
        if np.random.random() < 0.08:                       # rules are position-free, so they transplant
            other = used[_ri(len(used))]
            g[n * n:] = archive[other, _ri(counts[other])][n * n:]
        while True:
            if _ri(2):
                _mutate_grid(grid, genes, n, size)
            else:
                _mutate_rules(genes, grid, n)
            if _ri(2):
                break
        if not viable(grid, n):
            continue
        done += 1
        f, key, correct, needed = evaluate(g, n, min_hidden)
        _insert(archive, fits, counts, g, f, key)
        if f >= best_stats[0]:
            best[:] = g
            best_stats[0], best_stats[1], best_stats[2] = f, correct, needed
