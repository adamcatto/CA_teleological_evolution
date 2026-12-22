"""
Compiled (numba) core for the neural XOR evolution: genome -> anatomy -> CA run -> fitness.

`physics.py` holds a plain-Python reference of the same CA. The two are written separately and
compared in ``tests/test_neural_evolution.py``; anything reported as solved is re-run there.

Genome: flat ``int16`` vector, see the ``*_OFF`` offsets.
  nodes  NODES x 3   (token or 0 = absent, y, x)     0 = input A, 1 = input B, 2 = output, 3.. = hidden
  edges  EDGES x 4   (active, src node, dst node, port)
  rules  RULES x 10  (3x3 input pattern, value written to the centre cell); centre 0 = unused slot

A rule whose centre is SYNAPSE is an ordinary 3x3 pattern (IGNORE = wildcard, any rotation or
reflection). A rule whose centre is a neuron is totalistic: only the number of TRUE and FALSE cells in
the pattern matters, and it is compared with all the axon terminals touching the neuron's body.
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
SYN = int(V.SYNAPSE)
OUT = int(V.OUTPUT_NEURON)

NODES = 7
FIRST_HIDDEN = 3
MAX_HIDDEN = NODES - FIRST_HIDDEN
EDGES = 14
RULES = 20
NODE_OFF = 0
EDGE_OFF = NODES * 3
RULE_OFF = EDGE_OFF + EDGES * 4
GENOME = RULE_OFF + RULES * 10

BODY = 3          # neuron bodies are BODY x BODY, the output is a single cell
MAX_STEPS = 96
NUM_PORTS = 16

CASE_A = np.array([TRUE, FALSE, TRUE, FALSE], dtype=np.int16)
CASE_B = np.array([FALSE, TRUE, TRUE, FALSE], dtype=np.int16)
TARGET = np.array([TRUE, TRUE, FALSE, FALSE], dtype=np.int16)

# Index maps of the 8 rotations/reflections of a 3x3 pattern.
_base = np.arange(9).reshape(3, 3)
SYMMETRIES = np.array(
    [np.rot90(m, k).reshape(-1) for m in (_base, _base.T) for k in range(4)], dtype=np.int64
)

# Archive niche = (set of functions the hidden neurons compute, cases solved). The set is a bit mask
# over the 16 possible truth tables. Only niches that are actually reached get a slot.
KEYS = 5 << 16
MAX_NICHES = 3000


@njit(cache=True)
def body_size(token):
    return 1 if token == OUT else BODY


@njit(cache=True)
def _ring_cell(y, x, size, port):
    """Cell number ``port`` on the ring of cells around a body, clockwise from the top-left corner."""
    side = size + 1
    p = port % (4 * side)
    if p < side:
        return y - 1, x - 1 + p
    if p < 2 * side:
        return y - 1 + (p - side), x + size
    if p < 3 * side:
        return y + size, x + size - (p - 2 * side)
    return y + size - (p - 3 * side), x - 1


@njit(cache=True)
def _route(anatomy, owner, node_of, src, dst, dy, dx, dsize, port):
    """
    Grow one axon (4-connected, shortest path) from neuron ``src`` to neuron ``dst``.
    Starts anywhere on the source's body or existing axon, so axons can branch. Never touches
    another neuron or another neuron's axon. Returns True and draws the path if one exists.
    """
    n = anatomy.shape[0]
    prev = np.full((n, n), -2, dtype=np.int32)
    queue = np.empty(n * n, dtype=np.int32)
    head = 0
    tail = 0
    py, px = -9, -9
    if port >= 0:
        py, px = _ring_cell(dy, dx, dsize, port)

    # state: -2 unseen, -1 start; `kind`: 0 blocked, 1 free, 2 free and touching the target
    kind = np.zeros((n, n), dtype=np.int8)
    for y in range(n):
        for x in range(n):
            if anatomy[y, x] != EMPTY:
                continue
            ok = True
            touch = False
            near_src = False
            for oy in range(-1, 2):
                for ox in range(-1, 2):
                    yy, xx = y + oy, x + ox
                    if yy < 0 or yy >= n or xx < 0 or xx >= n or anatomy[yy, xx] == EMPTY:
                        continue
                    if owner[yy, xx] == src:
                        if oy == 0 or ox == 0:
                            near_src = True
                    elif node_of[yy, xx] == dst:
                        touch = True
                    else:
                        ok = False
            if not ok:
                continue
            if touch:
                if port >= 0 and not (y == py and x == px):
                    continue
                kind[y, x] = 2
            else:
                kind[y, x] = 1
            if near_src:
                prev[y, x] = -1
                queue[tail] = y * n + x
                tail += 1
    while head < tail:
        c = queue[head]
        head += 1
        y, x = c // n, c % n
        if kind[y, x] == 2:
            while c >= 0:
                y, x = c // n, c % n
                anatomy[y, x] = SYN
                owner[y, x] = src
                c = prev[y, x]
            return True
        for d in range(4):
            yy = y + (d == 0) - (d == 1)
            xx = x + (d == 2) - (d == 3)
            if 0 <= yy < n and 0 <= xx < n and kind[yy, xx] and prev[yy, xx] == -2:
                prev[yy, xx] = c
                queue[tail] = yy * n + xx
                tail += 1
    return False


@njit(cache=True)
def develop(genome, n):
    """
    Grow the anatomy. Returns (valid, anatomy, owner, node_of, n_routed, n_wanted).
      owner[y, x]   neuron the cell belongs to (its body or its axon), -1 for EMPTY
      node_of[y, x] neuron whose *body* covers the cell, else -1
    """
    anatomy = np.full((n, n), EMPTY, dtype=np.int16)
    owner = np.full((n, n), -1, dtype=np.int16)
    node_of = np.full((n, n), -1, dtype=np.int16)
    for i in range(NODES):
        tok = genome[NODE_OFF + 3 * i]
        if tok == 0:
            continue
        y0, x0 = genome[NODE_OFF + 3 * i + 1], genome[NODE_OFF + 3 * i + 2]
        size = body_size(tok)
        if y0 < 0 or x0 < 0 or y0 + size > n or x0 + size > n:
            return False, anatomy, owner, node_of, 0, 0
        for y in range(max(0, y0 - 2), min(n, y0 + size + 2)):
            for x in range(max(0, x0 - 2), min(n, x0 + size + 2)):
                if anatomy[y, x] != EMPTY:
                    return False, anatomy, owner, node_of, 0, 0
        anatomy[y0:y0 + size, x0:x0 + size] = tok
        owner[y0:y0 + size, x0:x0 + size] = i
        node_of[y0:y0 + size, x0:x0 + size] = i
    routed = 0
    wanted = 0
    for e in range(EDGES):
        o = EDGE_OFF + 4 * e
        if genome[o] == 0:
            continue
        s, d, port = genome[o + 1], genome[o + 2], genome[o + 3]
        if genome[NODE_OFF + 3 * s] == 0 or genome[NODE_OFF + 3 * d] == 0:
            continue
        wanted += 1
        dt = genome[NODE_OFF + 3 * d]
        if _route(anatomy, owner, node_of, s, d, genome[NODE_OFF + 3 * d + 1],
                  genome[NODE_OFF + 3 * d + 2], body_size(dt), port):
            routed += 1
    return True, anatomy, owner, node_of, routed, wanted


@njit(cache=True)
def legal_rules(genome):
    """
    Rules that obey the physics, in priority order (row indices into the rule table).
      * a synapse only conducts: it must copy the one value it can see
      * each neuron type is a linear threshold unit: over all its rules, the value written must be
        a monotone function of the net input (#TRUE - #FALSE). A rule that breaks this given the
        higher-priority ones is inert. No single unit can therefore compute XOR.
    """
    keep = np.empty(RULES, dtype=np.int64)
    m = 0
    lim = np.empty((13, 4), dtype=np.int64)  # min/max net drive for TRUE, min/max for FALSE
    lim[:, 0] = 99
    lim[:, 1] = -99
    lim[:, 2] = 99
    lim[:, 3] = -99
    for r in range(RULES):
        o = RULE_OFF + 10 * r
        c, out = genome[o + 4], genome[o + 9]
        if c == 0:
            continue
        nt = 0
        nf = 0
        for k in range(9):
            nt += genome[o + k] == TRUE
            nf += genome[o + k] == FALSE
        if nt + nf == 0:
            continue
        if c == SYN:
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
def _match(genome, r, view):
    o = RULE_OFF + 10 * r
    if genome[o + 4] != view[4]:
        return False
    for s in range(8):
        ok = True
        for k in range(9):
            t = genome[o + k]
            if t != WILD and t != view[SYMMETRIES[s, k]]:
                ok = False
                break
        if ok:
            return True
    return False


@njit(cache=True)
def _view(grid, anatomy, owner, y, x, view):
    """What cell (y, x) sees. An axon is insulated: it only sees signals of its own neuron."""
    n = grid.shape[0]
    lit = False
    axon = anatomy[y, x] == SYN
    for k in range(9):
        yy, xx = y + k // 3 - 1, x + k % 3 - 1
        if yy < 0 or yy >= n or xx < 0 or xx >= n:
            view[k] = EMPTY
            continue
        v = grid[yy, xx]
        if axon and owner[yy, xx] != owner[y, x]:
            v = anatomy[yy, xx]
        view[k] = v
        lit |= v == TRUE or v == FALSE
    return lit


@njit(cache=True)
def inputs_of(grid, anatomy, owner, node_of, y0, x0, size, node):
    """(#TRUE, #FALSE, #silent) over the axon terminals that touch the body of ``node``."""
    n = grid.shape[0]
    nt = 0
    nf = 0
    silent = 0
    for y in range(max(0, y0 - 1), min(n, y0 + size + 1)):
        for x in range(max(0, x0 - 1), min(n, x0 + size + 1)):
            if anatomy[y, x] == SYN and owner[y, x] != node:
                nt += grid[y, x] == TRUE
                nf += grid[y, x] == FALSE
                silent += grid[y, x] == SYN
    return nt, nf, silent


@njit(cache=True)
def _neuron_response(genome, rules, token, nt, nf):
    """First rule for this neuron type with exactly these input counts, or -1."""
    for r in rules:
        o = RULE_OFF + 10 * r
        if genome[o + 4] != token:
            continue
        a = 0
        b = 0
        for k in range(9):
            a += genome[o + k] == TRUE
            b += genome[o + k] == FALSE
        if a == nt and b == nf:
            return r
    return -1


@njit(cache=True)
def simulate(genome, rules, anatomy, owner, node_of, a, b, frozen, value, max_steps):
    """
    Run one input case. Synchronous updates; cells latch (once a cell carries a signal it keeps it),
    so every run settles. A neuron fires as one unit, once, after *all* its inputs have arrived.
    Returns (grid, steps). ``frozen`` = hidden node held at the signal ``value`` from the start
    (-1 for none).
    """
    n = anatomy.shape[0]
    grid = anatomy.copy()
    cells = np.empty(n * n, dtype=np.int32)
    m = 0
    for y in range(n):
        for x in range(n):
            if anatomy[y, x] == INPUT:
                grid[y, x] = a if node_of[y, x] == 0 else b
            elif anatomy[y, x] == SYN:
                cells[m] = y * n + x
                m += 1
    view = np.empty(9, dtype=np.int16)
    new_v = np.zeros(n * n, dtype=np.int16)
    fires = np.zeros(NODES, dtype=np.int16)
    done = np.zeros(NODES, dtype=np.bool_)
    for i in range(NODES):
        done[i] = i < 2 or genome[NODE_OFF + 3 * i] == 0 or i == frozen
    if frozen >= 0:
        o = NODE_OFF + 3 * frozen
        grid[genome[o + 1]:genome[o + 1] + BODY, genome[o + 2]:genome[o + 2] + BODY] = value
    steps = 0
    while steps < max_steps:
        changed = False
        for i in range(m):
            new_v[i] = 0
            if not _view(grid, anatomy, owner, cells[i] // n, cells[i] % n, view):
                continue
            for r in rules:
                if genome[RULE_OFF + 10 * r + 4] == SYN and _match(genome, r, view):
                    new_v[i] = genome[RULE_OFF + 10 * r + 9]
                    changed = True
                    break
        for i in range(2, NODES):
            fires[i] = 0
            if done[i]:
                continue
            o = NODE_OFF + 3 * i
            nt, nf, silent = inputs_of(grid, anatomy, owner, node_of, genome[o + 1], genome[o + 2],
                                       body_size(genome[o]), i)
            if silent == 0 and nt + nf > 0:
                r = _neuron_response(genome, rules, genome[o], nt, nf)
                if r >= 0:
                    fires[i] = genome[RULE_OFF + 10 * r + 9]
                    changed = True
        if not changed:
            break
        w = 0
        for i in range(m):
            if new_v[i]:
                grid[cells[i] // n, cells[i] % n] = new_v[i]
            else:
                cells[w] = cells[i]
                w += 1
        m = w
        for i in range(2, NODES):
            if fires[i]:
                o = NODE_OFF + 3 * i
                size = body_size(genome[o])
                grid[genome[o + 1]:genome[o + 1] + size, genome[o + 2]:genome[o + 2] + size] = fires[i]
                done[i] = True
        steps += 1
    return grid, steps


@njit(cache=True)
def evaluate(genome, n, min_hidden):
    """
    Returns (fitness, key, correct, causal, valid); ``key`` identifies the archive niche.
      correct  cases (0..4) whose output neuron settles on the XOR value
      causal   hidden neurons of a 4/4 solution that cannot be replaced by a constant, TRUE or FALSE.
               (Silencing them would prove nothing: whatever waits for a silent neuron never fires.)
    """
    valid, anatomy, owner, node_of, routed, wanted = develop(genome, n)
    if not valid:
        return -1.0, 0, 0, 0, False
    rules = legal_rules(genome)
    oy, ox = genome[NODE_OFF + 7], genome[NODE_OFF + 8]
    tables = np.zeros(NODES, dtype=np.int64)
    silent = np.zeros(NODES, dtype=np.bool_)
    correct = 0
    lit = 0
    total = 0
    for c in range(4):
        g, _ = simulate(genome, rules, anatomy, owner, node_of, CASE_A[c], CASE_B[c], -1, 0, MAX_STEPS)
        correct += g[oy, ox] == TARGET[c]
        for i in range(2, NODES):
            if genome[NODE_OFF + 3 * i] != 0:
                v = g[genome[NODE_OFF + 3 * i + 1], genome[NODE_OFF + 3 * i + 2]]
                tables[i] = tables[i] * 2 + (v == TRUE)
                silent[i] |= v != TRUE and v != FALSE
        for y in range(n):
            for x in range(n):
                if anatomy[y, x] != EMPTY and anatomy[y, x] != INPUT:
                    total += 1
                    lit += g[y, x] == TRUE or g[y, x] == FALSE

    hidden = 0
    functions = 0
    for i in range(FIRST_HIDDEN, NODES):
        if genome[NODE_OFF + 3 * i] == 0:
            continue
        hidden += 1
        if silent[i]:
            continue
        if 0 < tables[i] < 15:                                # constants carry no information
            functions |= 1 << tables[i]

    causal = 0
    if correct == 4:
        for i in range(FIRST_HIDDEN, NODES):
            if genome[NODE_OFF + 3 * i] == 0:
                continue
            needed = True
            for value in (TRUE, FALSE):
                ok = 0
                for c in range(4):
                    g, _ = simulate(genome, rules, anatomy, owner, node_of, CASE_A[c], CASE_B[c], i, value,
                                    MAX_STEPS)
                    ok += g[oy, ox] == TARGET[c]
                needed &= ok < 4
            causal += needed

    wiring = 0
    for y in range(n):
        for x in range(n):
            wiring += anatomy[y, x] == SYN
    fitness = correct / 4.0
    fitness += 0.3 * lit / max(total, 1)                      # signals should get through the network
    fitness += 0.25 * min(causal, min_hidden)                 # only counts once XOR is solved
    fitness -= 0.02 * (hidden - causal) if correct == 4 else 0.0
    fitness -= 0.0008 * wiring + 0.002 * len(rules) + 0.01 * (wanted - routed)
    return fitness, functions * 5 + correct, correct, causal, True


# ------------------------------------------------------------------------------------ search


@njit(cache=True)
def seed_rng(seed):
    np.random.seed(seed)


@njit(cache=True)
def _ri(k):
    return np.random.randint(0, k)


@njit(cache=True)
def _place(genome, i, n):
    """Random position. Inputs stay in the left half and the output in the right third."""
    tok = genome[NODE_OFF + 3 * i]
    size = body_size(tok)
    if tok == INPUT:
        lo, hi = 1, n // 2 - size
    elif tok == OUT:
        lo, hi = n - n // 3, n - 1
    else:
        lo, hi = 3, n - size - 2
    genome[NODE_OFF + 3 * i + 1] = 1 + _ri(n - size - 1)
    genome[NODE_OFF + 3 * i + 2] = lo + _ri(max(1, hi - lo))


@njit(cache=True)
def _in_bounds(genome, n):
    for i in range(NODES):
        tok = genome[NODE_OFF + 3 * i]
        if tok == 0:
            continue
        y, x, size = genome[NODE_OFF + 3 * i + 1], genome[NODE_OFF + 3 * i + 2], body_size(tok)
        if y < 0 or x < 0 or y + size > n or x + size > n:
            return False
        if tok == INPUT and x + size > n // 2:
            return False
        if tok == OUT and x < n - n // 3:
            return False
    return True


@njit(cache=True)
def _random_edge(genome, e):
    """Feed-forward wiring only: inputs -> hidden / output, hidden -> later hidden / output."""
    o = EDGE_OFF + 4 * e
    for _ in range(50):
        s, d = _ri(NODES), _ri(NODES)
        if d < 2 or s == 2 or genome[NODE_OFF + 3 * s] == 0 or genome[NODE_OFF + 3 * d] == 0:
            continue
        if s >= FIRST_HIDDEN and d != 2 and d <= s:
            continue
        dup = False
        for f in range(EDGES):
            q = EDGE_OFF + 4 * f
            dup |= f != e and genome[q] == 1 and genome[q + 1] == s and genome[q + 2] == d
        if dup:
            continue
        genome[o], genome[o + 1], genome[o + 2] = 1, s, d
        genome[o + 3] = -1 if np.random.random() < 0.3 else _ri(NUM_PORTS)
        return


@njit(cache=True)
def _delete_rule(genome, pos):
    for r in range(pos, RULES - 1):
        genome[RULE_OFF + 10 * r:RULE_OFF + 10 * (r + 1)] = genome[RULE_OFF + 10 * (r + 1):RULE_OFF + 10 * (r + 2)]
    genome[RULE_OFF + 10 * (RULES - 1):RULE_OFF + 10 * RULES] = 0


@njit(cache=True)
def _insert_rule(genome, pos, lhs, out):
    if genome[RULE_OFF + 10 * (RULES - 1) + 4] != 0:      # table full: make room
        _delete_rule(genome, _ri(RULES))
        pos = min(pos, RULES - 1)
    for r in range(RULES - 1, pos, -1):
        genome[RULE_OFF + 10 * r:RULE_OFF + 10 * (r + 1)] = genome[RULE_OFF + 10 * (r - 1):RULE_OFF + 10 * r]
    genome[RULE_OFF + 10 * pos:RULE_OFF + 10 * pos + 9] = lhs
    genome[RULE_OFF + 10 * pos + 9] = out


@njit(cache=True)
def _num_rules(genome):
    m = 0
    while m < RULES and genome[RULE_OFF + 10 * m + 4] != 0:
        m += 1
    return m


@njit(cache=True)
def count_pattern(token, nt, nf):
    """3x3 pattern of a neuron rule: ``nt`` TRUE and ``nf`` FALSE cells listed around the neuron."""
    lhs = np.full(9, WILD, dtype=np.int16)
    lhs[4] = token
    q = 0
    for i in range(nt + nf):
        lhs[q] = TRUE if i < nt else FALSE
        q += 2 if q == 3 else 1
    return lhs


@njit(cache=True)
def _new_response(genome, n):
    """
    Give one neuron's type a complete random threshold response for its number of inputs. Rule by
    rule this is a fitness valley: a k-input neuron stays silent until all k + 1 rules exist.
    """
    valid, anatomy, owner, node_of, _, _ = develop(genome, n)
    if not valid:
        return
    i = 2 + _ri(NODES - 2)
    o = NODE_OFF + 3 * i
    token = genome[o]
    if token == 0:
        return
    _, _, fan_in = inputs_of(anatomy, anatomy, owner, node_of, genome[o + 1], genome[o + 2],
                             body_size(token), i)
    if fan_in == 0 or fan_in > 8:
        return
    threshold = 1 + _ri(fan_in)
    flip = _ri(2) == 1
    for r in range(RULES - 1, -1, -1):
        if genome[RULE_OFF + 10 * r + 4] == token:
            _delete_rule(genome, r)
    if _num_rules(genome) + fan_in + 1 > RULES:
        return
    for nt in range(fan_in + 1):
        _insert_rule(genome, 0, count_pattern(token, nt, fan_in - nt), TRUE if (nt >= threshold) != flip else FALSE)


@njit(cache=True)
def _observed_rule(genome, n):
    """
    New rule built from a situation that really occurs: run the CA on one case, stop at a random
    moment, and pick something a signal has reached but that has not responded yet - a synapse cell
    next to a signal, or a neuron whose inputs have all arrived.
    """
    valid, anatomy, owner, node_of, _, _ = develop(genome, n)
    if not valid:
        return
    c = _ri(4)
    limit = MAX_STEPS if np.random.random() < 0.6 else _ri(40)
    g, _ = simulate(genome, legal_rules(genome), anatomy, owner, node_of, CASE_A[c], CASE_B[c], -1, 0, limit)
    view = np.empty(9, dtype=np.int16)
    cand = np.empty(n * n + NODES, dtype=np.int32)
    ready = np.empty(NODES, dtype=np.int32)
    m = 0
    k = 0
    for i in range(2, NODES):
        o = NODE_OFF + 3 * i
        if genome[o] and g[genome[o + 1], genome[o + 2]] == genome[o]:
            nt, nf, silent = inputs_of(g, anatomy, owner, node_of, genome[o + 1], genome[o + 2],
                                       body_size(genome[o]), i)
            if silent == 0 and 0 < nt + nf <= 8:
                ready[k] = i
                k += 1
    for y in range(n):
        for x in range(n):
            if g[y, x] == SYN and _view(g, anatomy, owner, y, x, view):
                cand[m] = y * n + x
                m += 1
    if k and (m == 0 or np.random.random() < 0.5):
        i = ready[_ri(k)]
        o = NODE_OFF + 3 * i
        nt, nf, _ = inputs_of(g, anatomy, owner, node_of, genome[o + 1], genome[o + 2],
                              body_size(genome[o]), i)
        lhs = count_pattern(genome[o], nt, nf)
        out = TRUE if _ri(2) else FALSE
    elif m:
        lhs = np.full(9, WILD, dtype=np.int16)
        q = cand[_ri(m)]
        _view(g, anatomy, owner, q // n, q % n, view)
        out = 0
        for i in range(9):
            signal = view[i] == TRUE or view[i] == FALSE
            if i == 4 or np.random.random() < (0.85 if signal else 0.08):
                lhs[i] = view[i]
                if signal:
                    out = view[i]
        if out == 0:
            return
    else:
        return
    _insert_rule(genome, _ri(_num_rules(genome) + 1), lhs, out)


@njit(cache=True)
def _mutate_once(genome, n):
    u = np.random.random()
    m = _num_rules(genome)
    if u < 0.22:
        _observed_rule(genome, n)
    elif u < 0.34:
        _new_response(genome, n)
    elif u < 0.42 and m:
        _delete_rule(genome, _ri(m))
    elif u < 0.48 and m > 1:
        a, b = RULE_OFF + 10 * _ri(m), RULE_OFF + 10 * _ri(m)
        t = genome[a:a + 10].copy()
        genome[a:a + 10] = genome[b:b + 10]
        genome[b:b + 10] = t
    elif u < 0.54 and m:
        o = RULE_OFF + 10 * _ri(m)
        k = _ri(9)
        if k == 4:
            genome[o + 9] = TRUE if genome[o + 9] == FALSE else FALSE
        else:
            genome[o + k] = WILD if np.random.random() < 0.6 else (TRUE if _ri(2) else FALSE)
    elif u < 0.70:
        i = _ri(NODES)
        if genome[NODE_OFF + 3 * i]:
            if np.random.random() < 0.15:
                _place(genome, i, n)
            else:
                genome[NODE_OFF + 3 * i + 1] += _ri(5) - 2
                genome[NODE_OFF + 3 * i + 2] += _ri(5) - 2
    elif u < 0.75:
        i = FIRST_HIDDEN + _ri(MAX_HIDDEN)
        o = NODE_OFF + 3 * i
        if genome[o] == 0:
            genome[o] = HID + _ri(4)
            _place(genome, i, n)
            for _ in range(3):
                for e in range(EDGES):
                    if genome[EDGE_OFF + 4 * e] == 0:
                        _random_edge(genome, e)
                        break
        elif _ri(2):
            genome[o] = 0
        else:
            genome[o] = HID + _ri(4)
    elif u < 0.85:
        e = _ri(EDGES)
        if genome[EDGE_OFF + 4 * e] == 0 or _ri(2):
            _random_edge(genome, e)
        else:
            genome[EDGE_OFF + 4 * e] = 0
    elif u < 0.96:
        e = _ri(EDGES)
        genome[EDGE_OFF + 4 * e + 3] = -1 if np.random.random() < 0.2 else _ri(NUM_PORTS)
    else:
        a, b = EDGE_OFF + 4 * _ri(EDGES), EDGE_OFF + 4 * _ri(EDGES)
        t = genome[a:a + 4].copy()
        genome[a:a + 4] = genome[b:b + 4]
        genome[b:b + 4] = t


@njit(cache=True)
def _clean(genome):
    """Drop inert rules (they would fill the table unnoticed) and edges whose neurons are gone."""
    keep = legal_rules(genome)
    for i in range(RULES):
        o = RULE_OFF + 10 * i
        if i < len(keep):
            genome[o:o + 10] = genome[RULE_OFF + 10 * keep[i]:RULE_OFF + 10 * keep[i] + 10]
        else:
            genome[o:o + 10] = 0
    for e in range(EDGES):
        o = EDGE_OFF + 4 * e
        if genome[o] and (genome[NODE_OFF + 3 * genome[o + 1]] == 0 or genome[NODE_OFF + 3 * genome[o + 2]] == 0):
            genome[o] = 0


@njit(cache=True)
def random_genome(n):
    """Random neurons and random wiring, no rules."""
    while True:
        g = np.zeros(GENOME, dtype=np.int16)
        g[NODE_OFF], g[NODE_OFF + 3], g[NODE_OFF + 6] = INPUT, INPUT, OUT
        for i in range(FIRST_HIDDEN, FIRST_HIDDEN + 1 + _ri(3)):
            g[NODE_OFF + 3 * i] = HID + _ri(4)
        for i in range(NODES):
            if g[NODE_OFF + 3 * i]:
                _place(g, i, n)
        for e in range(4 + _ri(5)):
            _random_edge(g, e)
        if develop(g, n)[0]:
            return g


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


def new_archive(per_niche=16):
    """(archive, fits, counts, slots). ``slots`` maps key -> niche; its last entry is the next free one."""
    slots = np.full(KEYS + 1, -1, dtype=np.int32)
    slots[KEYS] = 0
    return (
        np.zeros((MAX_NICHES, per_niche, GENOME), dtype=np.int16),
        np.full((MAX_NICHES, per_niche), -9.0),
        np.zeros(MAX_NICHES, dtype=np.int64),
        slots,
    )


@njit(cache=True)
def init_archive(archive, fits, counts, slots, n, min_hidden, size):
    for _ in range(size):
        g = random_genome(n)
        f, key, _, _, _ = evaluate(g, n, min_hidden)
        _insert(archive, fits, counts, slots, g, f, key)


@njit(cache=True)
def evolve_chunk(archive, fits, counts, slots, best, best_stats, n, min_hidden, evals):
    """
    ``evals`` steps of quality-diversity search. Networks whose hidden neurons compute different
    functions do not compete, so useful hidden units survive although the output is still stuck at a
    2/4 or 3/4-correct dead end. best_stats = (fitness, correct, causal).
    """
    for it in range(evals):
        used = slots[KEYS]
        niche = _ri(used)
        if np.random.random() < 0.5:                  # half the time prefer promising niches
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
        if best_stats[1] == 4 and np.random.random() < 0.7:
            g[:] = best                               # refine once XOR is solved
        if np.random.random() < 0.15:                 # rules are position-free, so they transplant
            other = _ri(used)
            g[RULE_OFF:] = archive[other, _ri(counts[other])][RULE_OFF:]
        for _ in range(1 + (np.random.random() < 0.5) + (np.random.random() < 0.3)):
            _mutate_once(g, n)
        _clean(g)
        if not _in_bounds(g, n):
            continue
        f, key, correct, causal, valid = evaluate(g, n, min_hidden)
        if not valid:
            continue
        _insert(archive, fits, counts, slots, g, f, key)
        if f > best_stats[0]:
            best[:] = g
            best_stats[0], best_stats[1], best_stats[2] = f, correct, causal
