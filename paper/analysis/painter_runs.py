"""
Learning runs of the network that paints whole grids (backend/neural/painter.py), one core each, 30 to 60 minutes a run:
  python paper/analysis/painter_runs.py 3 4 5 6        # seeds; every painted grid goes to outs/painter_SEED.bin
  python paper/analysis/painter_runs.py collect        # data/painter.pkl.xz from the finished runs
"""
import glob, lzma, os, pickle, sys, time

os.environ["NUMBA_NUM_THREADS"] = "1"
from paths import DATA, ROOT  # noqa: E402

sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
from backend.neural import painter as Q  # noqa: E402
from backend.neural.painter_solution import check  # noqa: E402

OUT = os.path.join(ROOT, "outs")


def learn(seed):
    os.makedirs(OUT, exist_ok=True)
    cfg, log, t0 = Q.PainterConfig(seed=seed), [], time.time()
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


def collect():
    runs = []
    for path in glob.glob(os.path.join(OUT, "painter_*.pkl")):
        with open(path, "rb") as f:
            run = pickle.load(f)
        # a sample of the grids painted on the way, for the website: the first one of an update
        ups = list(Q.EpisodeFile(path.replace(".pkl", ".bin")))
        picked = sorted({int(round(v)) for v in np.linspace(0, len(ups) - 1, 100)})
        run["way"] = [(ups[i].episodes, ups[i].grids[0], ups[i].laws[0], check(ups[i].grids[0], ups[i].laws[0].astype(int), False)[2].correct)
                      for i in picked]
        runs.append(run)
    runs.sort(key=lambda r: r["seed"])
    grids, laws, _, _ = Q.play(Q.untrained(0), 4, 0, Q.PainterConfig())
    first = [(k + 1, check(g, l, False)[2].correct, g) for k, (g, l) in enumerate(zip(grids, laws))]
    with lzma.open(os.path.join(DATA, "painter.pkl.xz"), "wb") as f:
        pickle.dump(dict(runs=runs, first=first), f)


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect()
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(min(4, os.cpu_count() or 1)) as pool:
            pool.map(learn, [int(s) for s in sys.argv[1:]], chunksize=1)
