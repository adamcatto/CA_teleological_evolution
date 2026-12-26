"""
How smoothly does the initial grid change from one trial to the next? Measures on the spatial configuration, for the grids
that any method tries one after the other.

A grid is first reduced to its tissue: neuron, axon or nothing, whatever the tokens are. For two grids g and h:
  changed      pixels in which the tissue differs
  similarity   structural similarity (SSIM, Wang et al. 2004): the mean over places and over the two maps "neuron" and "axon" of
               (2 m m' + c1) (2 v + c2) / ((m^2 + m'^2 + c1) (s^2 + s'^2 + c2)), with means m, variances s^2 and covariance v in a
               Gaussian window (sigma 1.5). Places where both grids are empty in the whole window are left out, since they say
               nothing. 1 = equal, about 0 = unrelated
  moved        how far neurons move: neuron centres are matched in the cheapest way, a match costs the distance in pixels
               and at most FAR, and a neuron without a partner costs FAR. Mean over neurons. Tolerant to a shift of everything
"""
import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.optimize import linear_sum_assignment

EMPTY, TRUE, FALSE, INPUT, AXON, OUT, NUCLEUS = 1, 2, 3, 5, 10, 11, 18
BODIES, RING = (6, 7, 8, 9), (21, 24, 27)                   # neuron bodies; exciting and inhibiting synapse, hillock
FAR = 8.0


def tissue(grids):
    """[..., 2]: neuron, axon. The inputs and the output are fixed or a single pixel and are left out."""
    return np.stack([np.isin(grids, BODIES + RING + (NUCLEUS,)), grids == AXON], axis=-1).astype(np.float32)


def similarity(a, b):
    """For pairs of tissue maps [pair, y, x, 2]."""
    blur = lambda v: gaussian_filter(v, (0, 1.5, 1.5, 0), truncate=2.4)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = (2 * ma * mb + c1) * (2 * cov + c2) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    there = (ma + mb) > 1e-3
    count = there.sum(axis=(1, 2, 3))
    return np.where(count, (s * there).sum(axis=(1, 2, 3)) / np.maximum(count, 1), 1.0)


def centres(grid):
    """Nuclei; in a physics without nuclei, the middle of each connected piece of neuron."""
    nuclei = np.argwhere(grid == NUCLEUS)
    if len(nuclei) or not np.isin(grid, BODIES).any():
        return nuclei.astype(float)
    pieces, count = label(np.isin(grid, BODIES), structure=np.ones((3, 3)))
    return np.array([np.argwhere(pieces == k + 1).mean(axis=0) for k in range(count)])


def moved(g, h):
    a, b = centres(g), centres(h)
    if not len(a) and not len(b):
        return np.nan                                       # no neurons, nothing to move
    if not len(a) or not len(b):
        return FAR
    d = np.minimum(np.linalg.norm(a[:, None] - b[None], axis=2), FAR)
    i, j = linear_sum_assignment(d)
    return (d[i, j].sum() + FAR * abs(len(a) - len(b))) / max(len(a), len(b))


def compare(g, h):
    """(changed, similarity, moved) for each pair of grids."""
    a, b = tissue(g), tissue(h)
    return np.stack([(a != b).any(axis=-1).sum(axis=(1, 2)), similarity(a, b), [moved(x, y) for x, y in zip(g, h)]], axis=1)


# ------------------------------------------------------------------------------------ the methods

STAGES = ((0, 0.1), (0.45, 0.55), (0.9, 1))                 # begin, middle and end of a run, as shares of its trials
PAIRS = 1500                                                # pairs of successive trials that are compared in each


def stages(grids):
    """Means over pairs of successive trials at the three stages: [stage, (share of pixels changed, similarity, moved)]."""
    rows = []
    for a, b in STAGES:
        k = np.unique(np.linspace(a * len(grids), b * len(grids) - 2, PAIRS).astype(int))
        m = np.nanmean(compare(grids[k], grids[k + 1]), axis=0)
        rows.append([m[0] / grids[0].size, m[1], m[2]])
    return np.array(rows)


if __name__ == "__main__":
    # one run of each method that solves XOR, the one that the plasticity videos show (paper/plasticity/record.py)
    import lzma, os, pickle, sys
    from paths import DATA, ROOT
    sys.path.insert(0, ROOT)
    from backend.neural.painter import EpisodeFile
    table = {}
    for name in ("circuits", "pixels", "particles", "blank", "strict", "relaxed"):
        table[name] = stages(np.load(os.path.join(ROOT, "outs", "plasticity", name + ".npz"))["grids"])
    table["painter"] = stages(np.concatenate([u.grids for u in EpisodeFile(os.path.join(ROOT, "outs", "painter_41.bin"))]))
    with lzma.open(os.path.join(DATA, "smoothness.pkl.xz"), "wb") as f:
        pickle.dump(table, f)
    for name, rows in table.items():
        print(f"{name:10}", *(f"changed {100 * c:5.1f}%  similarity {s:.2f}  moved {m:.2f} |" for c, s, m in rows))
