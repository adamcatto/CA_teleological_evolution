"""
A small policy and value network with PPO, compiled (numba). It knows nothing about the game it plays.

Inputs are sparse 0/1 features, listed by index. There is one hidden layer. Each kind of decision ("head") is a
softmax over its own outputs, from which the game can mask options; the last output estimates the reward to come.
``sizes[k]`` is the number of options of head k.
"""
import numpy as np
from numba import njit, prange

WIDTH = 64                                  # units in the hidden layer
CHUNKS = 8                                  # parts of a batch that run in parallel
MOST_OPTIONS = 48                           # largest head


def new_network(features, sizes, seed):
    """Untrained: every decision starts out (almost) uniformly random."""
    rng = np.random.default_rng(seed)
    outputs = int(sizes.sum()) + 1
    return np.concatenate((rng.normal(0, 0.25, features * WIDTH), np.zeros(WIDTH),
                           rng.normal(0, 0.01, WIDTH * outputs), np.zeros(outputs))).astype(np.float32)


@njit(cache=True)
def unpack(theta, features, sizes):
    """Views: input weights, hidden bias, output weights, output bias; and the first output of each head."""
    outputs = sizes.sum() + 1
    a, b = features * WIDTH, (features + 1) * WIDTH
    c = b + WIDTH * outputs
    start = np.cumsum(sizes) - sizes
    return (theta[:a].reshape((features, WIDTH)), theta[a:b], theta[b:c].reshape((outputs, WIDTH)), theta[c:], sizes,
            start)


@njit(cache=True, fastmath=True)
def forward(net, x, head, mask, h, p):
    """Fills ``h`` (hidden layer) and ``p`` (probabilities of the head's options); returns the value."""
    w, bias, v, out_bias, sizes, start = net
    h[:] = bias
    for i in x:
        if i < 0:
            break
        for k in range(WIDTH):
            h[k] += w[i, k]
    for k in range(WIDTH):
        h[k] = max(h[k], np.float32(0))
    top = np.float32(-1e30)
    for o in range(sizes[head]):
        if mask >> o & 1:
            s = out_bias[start[head] + o]
            for k in range(WIDTH):
                s += v[start[head] + o, k] * h[k]
            p[o] = s
            top = max(top, s)
    total = np.float32(0)
    for o in range(sizes[head]):
        p[o] = np.exp(p[o] - top) if mask >> o & 1 else np.float32(0)
        total += p[o]
    for o in range(sizes[head]):
        p[o] /= total
    last = len(out_bias) - 1
    value = out_bias[last]
    for k in range(WIDTH):
        value += v[last, k] * h[k]
    return value


def new_buffer(size, active):
    """
    Decisions: (features, head, allowed options, choice, probability, value estimate, return), and their number,
    counted per chunk (see ``part``). ``active`` = most features that are 1 at once.
    """
    return (np.full((size, active), -1, dtype=np.int32), np.zeros(size, dtype=np.int64),
            np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.float32),
            np.zeros(size, dtype=np.float32), np.zeros(size, dtype=np.float32), np.zeros(CHUNKS, dtype=np.int64))


@njit(cache=True)
def part(buf, c):
    """The share of the buffer that chunk ``c`` fills, itself a buffer."""
    size = len(buf[1]) // CHUNKS
    a, b = c * size, (c + 1) * size
    return (buf[0][a:b], buf[1][a:b], buf[2][a:b], buf[3][a:b], buf[4][a:b], buf[5][a:b], buf[6][a:b], buf[7][c:c + 1])


@njit(cache=True)
def decide(net, buf, head, mask, greedy, h, p):
    """Choose for the decision whose features are in the buffer's next row, and keep it."""
    xs, heads, masks, acts, probs, values, _, count = buf
    m = count[0]
    values[m] = forward(net, xs[m], head, mask, h, p)
    a = 0
    size = net[4][head]
    if greedy:
        a = np.argmax(p[:size])
    else:
        u = np.random.random()
        for o in range(size):
            if mask >> o & 1:
                a = o
                u -= p[o]
                if u < 0:
                    break
    heads[m], masks[m], acts[m], probs[m] = head, mask, a, p[a]
    count[0] = m + 1
    return a


@njit(cache=True)
def appraise(net, buf, first, end):
    """Probability and value estimate of the choices in some rows, for the network as it is now."""
    h, p = np.empty(WIDTH, dtype=np.float32), np.empty(MOST_OPTIONS, dtype=np.float32)
    for m in range(first, end):
        buf[5][m] = forward(net, buf[0][m], buf[1][m], buf[2][m], h, p)
        buf[4][m] = max(p[buf[3][m]], np.float32(1e-6))


@njit(cache=True)
def _filled(buf):
    """Rows of the buffer that hold a decision."""
    size = len(buf[1]) // CHUNKS
    rows = np.empty(buf[7].sum(), dtype=np.int64)
    m = 0
    for c in range(CHUNKS):
        for i in range(buf[7][c]):
            rows[m] = c * size + i
            m += 1
    return rows


@njit(cache=True, fastmath=True)
def gradient(theta, features, sizes, buf, rows, scale, clip, entropy, value_weight, grad):
    """
    Gradient of the PPO loss over the given decisions, added to ``grad``. Returns the loss. ``entropy`` = the
    bonus for staying random, for each head.
    """
    net = unpack(theta, features, sizes)
    gw, gb, gv, go, _, start = unpack(grad, features, sizes)
    xs, heads, masks, acts, probs, values, returns, _ = buf
    v = net[2]
    last = len(go) - 1
    h, back = np.empty(WIDTH, dtype=np.float32), np.empty(WIDTH, dtype=np.float32)
    p = np.empty(MOST_OPTIONS, dtype=np.float32)
    share = np.float32(1.0 / len(rows))
    loss = 0.0
    for m in rows:
        head, mask, a = heads[m], masks[m], acts[m]
        value = forward(net, xs[m], head, mask, h, p)
        advantage = (returns[m] - values[m]) * scale
        ratio = p[a] / probs[m]
        clipped = min(max(ratio, 1 - clip), 1 + clip)
        ent = 0.0
        for o in range(sizes[head]):
            if p[o] > 0:
                ent -= p[o] * np.log(p[o])
        miss = value - returns[m]
        loss += -min(ratio * advantage, clipped * advantage) - entropy[head] * ent + 0.5 * value_weight * miss * miss
        push = ratio * advantage if ratio * advantage <= clipped * advantage else np.float32(0)
        back[:] = 0
        for o in range(sizes[head]):
            if not mask >> o & 1:
                continue
            q = -push * ((o == a) - p[o])                   # d loss / d logit
            if p[o] > 0:
                q += entropy[head] * p[o] * (np.log(p[o]) + ent)
            q = np.float32(q * share)
            i = start[head] + o
            go[i] += q
            for k in range(WIDTH):
                gv[i, k] += q * h[k]
                back[k] += q * v[i, k]
        q = np.float32(value_weight * miss * share)
        go[last] += q
        for k in range(WIDTH):
            gv[last, k] += q * h[k]
            back[k] += q * v[last, k]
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
def _gradient_parallel(theta, features, sizes, buf, rows, scale, clip, entropy, value_weight, parts):
    """Mean gradient over the rows, in ``parts[0]``."""
    size = len(rows) // CHUNKS
    for c in prange(CHUNKS):
        parts[c] = 0
        gradient(theta, features, sizes, buf, rows[c * size:(c + 1) * size], scale, clip, entropy, value_weight, parts[c])
    for c in range(1, CHUNKS):
        parts[0] += parts[c]
    parts[0] /= np.float32(CHUNKS)


@njit(cache=True)
def learn(theta, features, sizes, moments, buf, epochs, minibatch, rate, clip, entropy, value_weight, seed):
    """PPO on the decisions in ``buf`` with Adam. ``moments`` = (first, second, steps taken)."""
    first, second, steps = moments
    np.random.seed(seed)
    rows = _filled(buf)
    miss = buf[6][rows] - buf[5][rows]
    scale = np.float32(1.0 / (np.sqrt((miss * miss).mean()) + 1e-3))
    parts = np.empty((CHUNKS, len(theta)), dtype=np.float32)
    grad = parts[0]
    for _ in range(epochs):
        order = np.random.permutation(rows)
        for i in range(0, max(1, len(rows) - minibatch + 1), minibatch):
            _gradient_parallel(theta, features, sizes, buf, order[i:i + minibatch], scale, clip, entropy, value_weight,
                               parts)
            shrink = min(1.0, 0.5 / (np.sqrt((grad * grad).sum()) + 1e-9))
            steps[0] += 1
            r1, r2 = 1 - 0.9 ** steps[0], 1 - 0.999 ** steps[0]
            for j in range(len(theta)):
                d = grad[j] * shrink
                first[j] = 0.9 * first[j] + 0.1 * d
                second[j] = 0.999 * second[j] + 0.001 * d * d
                theta[j] -= rate * (first[j] / r1) / (np.sqrt(second[j] / r2) + 1e-5)
