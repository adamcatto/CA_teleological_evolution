"""
Other ways of learning for the network that paints whole grids: GRPO, PPO with a penalty for changing the policy (KL), and PPO
with a penalty for a structure that differs from the last batch.
  bash paper/analysis/painter_variants.sh              # the runs, four at a time, about seven hours on 4 cores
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

VARIANTS = {"ppo": ""} | {v: v for v in ("ppo-total", "grpo", "grpo-steps", "ppo-kl0.03", "ppo-kl0.1", "ppo-structure0.03", "ppo-structure0.1")}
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


def summary(runs):
    """For each variant, means over its runs: (solved, runs in which most grids of the last batch have three or more right cases,
    stages towards XOR at the end, score at the end, smoothness over the first EARLY batches, and the same over the last 100)."""
    out = {}
    for v in VARIANTS:
        mine = [r for r in runs if r["variant"] == v]
        facts = [np.array([m for _, m, _ in r["log"]])[-20:].mean(axis=0) for r in mine]
        out[v] = (sum(r["solved"] for r in mine), sum(r["log"][-1][2][3:5].sum() > 128 for r in mine),
                  np.mean([f[Q.COMBINE] for f in facts]), np.mean([f[Q.SCORE] for f in facts]),
                  np.mean([average(r["steps"][:EARLY]) for r in mine], axis=0), np.mean([average(r["steps"][-100:]) for r in mine], axis=0),
                  np.mean([r["drift"][:EARLY].mean() for r in mine]))
    return out


EARLY = 500                                                 # batches; every run has at least 533


def write_numbers(runs):
    """The rows of the tables in the paper."""
    names = {"ppo": "PPO, per move (method 7)", "grpo-steps": "GRPO, per move", "ppo-total": "PPO, per grid", "grpo": "GRPO, per grid",
             "ppo-kl0.03": "KL penalty, 0.03", "ppo-kl0.1": "KL penalty, 0.1", "ppo-structure0.03": "structural penalty, 0.03",
             "ppo-structure0.1": "structural penalty, 0.1"}
    s = summary(runs)
    first = [f"{names[v]}&{s[v][0]}&{s[v][1]}&{s[v][2]:.1f}&{s[v][3]:.0f}\\\\" for v in ("ppo", "grpo-steps", "ppo-total", "grpo")]
    second = [f"{names[v]}&{s[v][4][0]:.0f}&{s[v][4][1]:.2f}&{s[v][4][2]:.1f}&{s[v][6]:.1f}&{s[v][5][0]:.0f}&{s[v][5][1]:.2f}&{s[v][3]:.0f}&{s[v][1]}&{s[v][0]}\\\\"
              for v in ("ppo", "ppo-kl0.03", "ppo-kl0.1", "ppo-structure0.03", "ppo-structure0.1", "grpo-steps")]
    methods = {"circuits": "2. Evolved circuits", "pixels": "3. Evolved pixels", "particles": "4. Evolved particles", "blank": "5. Blank grid",
               "strict": "6. Perceptron, strict", "relaxed": "6. Perceptron, relaxed", "painter": "7. Painter"}
    with lzma.open(os.path.join(DATA, "smoothness.pkl.xz")) as f:             # written by smoothness.py
        table = pickle.load(f)
    third = [f"{name}&" + "&".join([f"{100 * x:.0f}" for x in table[k][:, 0]] + [f"{x:.2f}" for x in table[k][:, 1:].T.reshape(-1)]) + "\\\\"
             for k, name in methods.items()]
    with open(os.path.join(os.path.dirname(DATA), "numbers_variants.tex"), "w") as f:
        for name, rows in (("vAlgorithms", first), ("vSmooth", second), ("vMethods", third)):
            f.write("\\newcommand{\\" + name + "}{" + "\n".join(rows) + "}\n")
    print("\n".join(first + second + third))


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
    write_numbers(runs)
