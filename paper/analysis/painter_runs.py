"""
Learning runs of the network that paints whole grids (backend/neural/painter.py), one core each, 30 to 60 minutes a run:
  python paper/analysis/painter_runs.py 3 4 5 6        # seeds; every painted grid goes to outs/painter_SEED.bin
  python paper/analysis/painter_runs.py collect        # data/painter.pkl.xz from the finished runs
"""
import glob, json, lzma, os, pickle, sys, time

os.environ["NUMBA_NUM_THREADS"] = "1"
from paths import DATA, ROOT  # noqa: E402

sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
from backend.neural import painter as Q  # noqa: E402
from backend.neural.painter_solution import check  # noqa: E402

OUT = os.path.join(ROOT, "outs", os.environ.get("PAINTER_DIR", ""))   # a folder of its own for runs with other settings
OPTIONS = json.loads(os.environ.get("PAINTER", "{}"))         # other settings, e.g. {"algorithm": "grpo"}


def learn(seed):
    os.makedirs(OUT, exist_ok=True)
    cfg, log, t0 = Q.PainterConfig(seed=seed, **OPTIONS), [], time.time()
    episodes = Q.EpisodeFile(os.path.join(OUT, f"painter_{seed}.bin"), "wb")

    def report(u):
        episodes.write(u)
        log.append((u.episodes, u.facts.mean(axis=0), np.bincount(u.facts[:, Q.RIGHT].astype(int), minlength=6)))
        if len(log) % 10 == 1:
            m = log[-1][1]
            print(f"{len(log) - 1:4d} {time.time() - t0:5.0f}s fire {m[Q.FED]:.2f} best {m[Q.BEST]:.2f} combine {m[Q.COMBINE]:.2f}"
                  f" pair {m[Q.PAIR]:.2f} join {m[Q.JOIN]:.2f} right {log[-1][2].tolist()} score {m[Q.SCORE]:.1f}", flush=True)

    solved, count, theta, _ = Q.train(cfg, report)
    # 1000 grids of the network at the end: how many solve XOR, how many of these are different, and a check of 100
    grids, laws, facts, _ = Q.play(theta, 1000, 10 ** 9, cfg)
    right = np.flatnonzero(facts[:, Q.RIGHT] == 4)
    checked = [check(grids[i], laws[i])[2] for i in right[:100]]
    good = [i for i, rep in zip(right, checked) if rep.correct == 4 and not rep.problems]
    run = dict(seed=seed, solved=solved, episodes=count, seconds=time.time() - t0, log=log, right=len(right),
               different=len({grids[i].tobytes() for i in right}), checked=(len(good), len(checked)),
               reports=[(rep.steps, rep.hidden) for rep in checked], grids=grids[right[:100]], laws=laws[right[:100]],
               solution=(grids[good[0]], laws[good[0]]) if good else None)
    with open(os.path.join(OUT, f"painter_{seed}.pkl"), "wb") as f:
        pickle.dump(run, f)
    np.savez_compressed(os.path.join(OUT, f"painter_{seed}.npz"), parameters=theta)
    print(f"seed {seed}: solved {solved}, {count} episodes, {len(right)} of 1000 right, {run['different']} different, "
          f"checked {run['checked']}", flush=True)


def variants(run, count=4):
    """Checked solutions from the end of a run that differ as much as possible, the first one being ``run["solution"]``."""
    checked = [check(g, l, examine=False)[2] for g, l in zip(run["grids"], run["laws"])]
    pool = [(g, l) for g, l, rep in zip(run["grids"], run["laws"], checked) if rep.correct == 4 and not rep.problems]
    chosen = pool[:1]
    while len(chosen) < count:
        chosen.append(max(pool, key=lambda s: min((s[0] != c[0]).sum() for c in chosen)))
    return [dict(seed=run["seed"], episodes=run["episodes"], solution=s) for s in chosen]


def collect():
    """``shown``: a solution of each run that succeeded or, if there are fewer than four runs, four of the first one."""
    runs = []
    for path in glob.glob(os.path.join(OUT, "painter_*.bin")):
        # everything about the learning is in the painted grids; a run that was stopped has nothing else
        log, last = [], Q.PainterConfig().max_episodes
        for u in Q.EpisodeFile(path):
            if u.episodes <= last:
                log.append((u.episodes, u.facts.mean(axis=0), np.bincount(u.facts[:, Q.RIGHT].astype(int), minlength=6)))
        run = dict(seed=int(path.split("_")[-1][:-4]), solved=False, episodes=log[-1][0], log=log)
        if os.path.exists(path.replace(".bin", ".pkl")):
            with open(path.replace(".bin", ".pkl"), "rb") as f:
                run = pickle.load(f)
        if run["solved"]:                                   # for the website: the first grid of 100 updates
            picked = {int(round(v)) for v in np.linspace(0, len(log) - 1, 100)}
            run["way"] = [(u.episodes, u.grids[0].copy(), u.laws[0].copy(),
                           check(u.grids[0], u.laws[0].astype(int), examine=False)[2].correct)
                          for i, u in enumerate(Q.EpisodeFile(path)) if i in picked]
        runs.append(run)
    runs.sort(key=lambda r: r["seed"])
    solved = [r for r in runs if r["solved"]]
    shown = solved[:4] if len(solved) >= 4 else variants(solved[0])
    shown = [{k: r[k] for k in ("seed", "episodes", "solution")} for r in shown]
    grids, laws, _, _ = Q.play(Q.untrained(0), 4, 0, Q.PainterConfig())
    first = [(k + 1, check(g, l, False)[2].correct, g) for k, (g, l) in enumerate(zip(grids, laws))]
    with lzma.open(os.path.join(DATA, "painter.pkl.xz"), "wb") as f:
        pickle.dump(dict(runs=runs, first=first, shown=shown), f)


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect()
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(min(4, os.cpu_count() or 1)) as pool:
            pool.map(learn, [int(s) for s in sys.argv[1:]], chunksize=1)
