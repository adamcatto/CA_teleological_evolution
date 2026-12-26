"""
Other ways of learning for the network that paints whole grids: GRPO, PPO with a penalty for changing the policy (KL), and PPO
with a penalty for a structure that differs from the last batch.
  bash paper/analysis/painter_variants.sh              # the runs, four at a time, about four hours on 4 cores
  python paper/analysis/painter_variants.py            # data/painter_variants.pkl.xz from the painted grids of all runs
The PPO runs are those of painter_runs.py, in outs/. The others are in outs/VARIANT/.

How smoothly do the painted grids change? Let p_u(c, t) be the share of the 256 grids of batch u that have token t at pixel c.
  spread   pixels in which two grids of the same batch differ, on average: chance alone, the network is the same
  drift    how many more pixels differ between a grid of batch u and one of batch u + LAG. This part is due to learning.
           It equals half the sum of (p_u - p_{u+LAG})^2 over pixels and tokens, here without the bias from finite batches.
  steps    changed pixels, similarity and movement of neurons between one grid and the next, see smoothness.py
"""
import lzma, os, pickle, sys

from paths import DATA, ROOT

sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
from backend.neural import painter as Q  # noqa: E402
from smoothness import compare  # noqa: E402

VARIANTS = {"ppo": ""} | {v: v for v in ("ppo-total", "grpo", "grpo-steps", "ppo-kl0.1", "ppo-kl0.3", "ppo-structure0.1", "ppo-structure0.3")}
SEEDS, LAG, LAST = (40, 41, 42, 43), 10, Q.PainterConfig().max_episodes


def average(rows):
    """Column means without the pairs that say nothing; nan if there are no others."""
    known = ~np.isnan(rows)
    return np.where(known.any(axis=0), np.where(known, rows, 0).sum(axis=0) / np.maximum(known.sum(axis=0), 1), np.nan)


def measure(job):
    variant, seed = job
    path = os.path.join(ROOT, "outs", VARIANTS[variant], f"painter_{seed}.bin")
    log, share, spread, steps = [], [], [], []
    for u in Q.EpisodeFile(path):
        if u.episodes > LAST:
            break
        n = len(u.grids)
        p = np.stack([(u.grids == t).mean(axis=0, dtype=np.float32) for t in np.append(Q.PALETTE, (2, Q.P.OUT))])
        share.append(p)
        spread.append(((1 - (p ** 2).sum(axis=0)) * n / (n - 1)).sum())
        steps.append(average(compare(u.grids[:-1:4], u.grids[1::4])))
        log.append((u.episodes, u.facts.mean(axis=0), np.bincount(u.facts[:, Q.RIGHT].astype(int), minlength=6)))
    share, spread = np.array(share), np.array(spread)
    noise = spread / n                                      # what finite batches add to the sum of squares
    drift = ((share[LAG:] - share[:-LAG]) ** 2).sum(axis=(1, 2, 3)) - noise[LAG:] - noise[:-LAG]
    run = dict(variant=variant, seed=seed, solved=False, episodes=log[-1][0], log=log, spread=spread, drift=drift / 2, steps=np.array(steps))
    summary = path.replace(".bin", ".pkl")
    if os.path.exists(summary):
        with open(summary, "rb") as f:
            run.update({k: v for k, v in pickle.load(f).items() if k != "log"})
    return run


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(int(os.environ.get("WORKERS", 4))) as pool:
        runs = pool.map(measure, [(v, s) for v in VARIANTS for s in SEEDS], chunksize=1)
    with lzma.open(os.path.join(DATA, "painter_variants.pkl.xz"), "wb") as f:
        pickle.dump(runs, f)
    for r in runs:
        facts = np.array([m for _, m, _ in r["log"]])
        right = np.array([t for _, _, t in r["log"]])
        print(f"{r['variant']:11} {r['seed']} solved {r['solved']!s:5} grids {r['episodes']:6}  score {facts[-20:, Q.SCORE].mean():6.1f}  "
              f"complete {facts[-20:, Q.FORMED].mean():.2f}  stages {facts[-20:, Q.COMBINE].mean():.2f}  XOR grids {right[:, 4].sum():6}  "
              f"most at once {right[:, 4].max():3}  spread {r['spread'].mean():5.1f}  drift {r['drift'].mean():.2f}  "
              f"changed, similarity, moved {np.nanmean(r['steps'], axis=0).round(2)}")
