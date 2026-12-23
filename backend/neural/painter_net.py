"""
The network that paints (``painter.py``) and how it learns: one hidden layer plus a direct path from the features to
the outputs, trained with PPO (numba). An input is a short list of the features that are on, ended by -1. No ``fastmath``, so that a seed always gives the same run.
"""
import numpy as np
from numba import njit, prange

WIDTH = 64                                  # hidden units
MOST_OPTIONS = 24                           # largest number of options of a decision
CHUNKS = 8                                  # the gradient is summed over this many parts, in parallel


def new_net(features, outputs, seed):
    """Untrained: every decision starts out (almost) uniformly random. The last output is the value estimate."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0, 0.2, features * WIDTH), np.zeros(WIDTH), rng.normal(0, 0.01, WIDTH * outputs),
                           np.zeros(features * outputs)]).astype(np.float32)


@njit(cache=True)
def views(theta, features, outputs):
    """Input weights, hidden bias, output weights, direct weights."""
    a = features * WIDTH
    b = a + WIDTH
    c = b + WIDTH * outputs
    return (theta[:a].reshape(features, WIDTH), theta[a:b], theta[b:c].reshape(WIDTH, outputs),
            theta[c:].reshape(features, outputs))


@njit(cache=True)
def forward(net, features, first, options, h, p):
    """Probabilities ``p`` of the options of a decision, whose outputs start at ``first``. Returns the value estimate."""
    weights, bias, out, direct = net
    last = out.shape[1] - 1
    h[:] = bias
    p[:options] = 0
    value = np.float32(0)
    for f in features:
        if f < 0:
            break
        for k in range(WIDTH):
            h[k] += weights[f, k]
        for o in range(options):
            p[o] += direct[f, first + o]
        value += direct[f, last]
    for k in range(WIDTH):
        if h[k] <= 0:
            h[k] = 0
            continue
        value += out[k, last] * h[k]
        for o in range(options):
            p[o] += out[k, first + o] * h[k]
    top, total = p[:options].max(), np.float32(0)
    for o in range(options):
        p[o] = np.exp(p[o] - top)
        total += p[o]
    for o in range(options):
        p[o] /= total
    return value


@njit(cache=True, parallel=True)
def gradient(theta, shape, sizes, start, rows, buf, scale, clip, entropy, value_weight, parts):
    """
    Gradient of the PPO loss over the decisions in ``rows``, in ``parts[0]``. ``shape`` = (features, outputs);
    ``entropy`` = the bonus for staying random, for each kind of decision.
    """
    seen, heads, acts, probs, values, returns, _ = buf
    longest = heads.shape[1]
    size = len(rows) // CHUNKS
    net = views(theta, shape[0], shape[1])
    out, last = net[2], shape[1] - 1
    for c in prange(CHUNKS):
        parts[c] = 0
        g_weights, g_bias, g_out, g_direct = views(parts[c], shape[0], shape[1])
        h, back = np.empty(WIDTH, dtype=np.float32), np.empty(WIDTH, dtype=np.float32)
        p, q = np.empty(MOST_OPTIONS, dtype=np.float32), np.zeros(MOST_OPTIONS, dtype=np.float32)
        for row in rows[c * size:(c + 1) * size]:
            e, k = row // longest, row % longest
            head, a = heads[e, k], acts[e, k]
            options, first = sizes[head], start[head]
            value = forward(net, seen[e, k], first, options, h, p)
            advantage = (returns[e, k] - values[e, k]) * scale
            ratio = p[a] / probs[e, k]
            clipped = ratio > 1 + clip if advantage > 0 else ratio < 1 - clip
            push = np.float32(0) if clipped else ratio * advantage
            ent = np.float32(0)
            for o in range(options):
                if p[o] > 1e-8:
                    ent -= p[o] * np.log(p[o])
            for o in range(options):                        # d loss / d logit
                q[o] = -push * ((o == a) - p[o])
                if p[o] > 1e-8:
                    q[o] += entropy[head] * p[o] * (np.log(p[o]) + ent)
                q[o] /= len(rows)
            miss = np.float32(value_weight * (value - returns[e, k]) * scale * scale / len(rows))
            for i in range(WIDTH):
                back[i] = 0
                if h[i] == 0:
                    continue
                for o in range(options):
                    back[i] += q[o] * out[i, first + o]
                    g_out[i, first + o] += q[o] * h[i]
                back[i] += miss * out[i, last]
                g_out[i, last] += miss * h[i]
                g_bias[i] += back[i]
            for f in seen[e, k]:
                if f < 0:
                    break
                for i in range(WIDTH):
                    g_weights[f, i] += back[i]
                for o in range(options):
                    g_direct[f, first + o] += q[o]
                g_direct[f, last] += miss
    for c in range(1, CHUNKS):
        parts[0] += parts[c]


@njit(cache=True)
def adam(theta, grad, first, second, step, rate):
    shrink = min(1.0, 0.5 / (np.sqrt((grad * grad).sum()) + 1e-9))
    r1, r2 = 1 - 0.9 ** step, 1 - 0.999 ** step
    for i in range(len(theta)):
        d = grad[i] * shrink
        first[i] = 0.9 * first[i] + 0.1 * d
        second[i] = 0.999 * second[i] + 0.001 * d * d
        theta[i] -= rate * (first[i] / r1) / (np.sqrt(second[i] / r2) + 1e-5)
