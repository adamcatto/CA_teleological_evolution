"""
What the designer hands over: other goals for the same learner, and the reward without its hints (strict layers).

A goal is the output for (A, B) = TF, FT, TT, FF: 1100 is XOR. Only this truth table changes between goals. The hints are
the rewards for connected neurons and for neurons that differ; the weight of one that is taken out goes to right answers.
Repeating a run can give other trial counts (seen for XOR, seed 1: first success at 59,392 instead of the stored 65,536).

  python paper/analysis/designer_work.py               # all runs, four at a time (about 25 minutes on four cores)
  python paper/analysis/designer_work.py 1100 none 0   # one run: goal, hints (both, connected, different, none), seed
"""
import json, lzma, os, pickle, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
GOALS = ['1100', '0011', '0010', '1101', '1110', '0001', '1000', '0100', '0111', '1011']    # those that need A and B
HINTS = {'both': {}, 'connected': dict(variety=0.), 'different': dict(anatomy=0.), 'none': dict(anatomy=0., variety=0.)}
RUNS = [(g, 'both', 0) for g in GOALS] + [('1100', 'both', s) for s in (1, 2)] \
    + [('1100', h, s) for h in ('connected', 'different', 'none') for s in range(3)]


def one(goal, hints, seed):
    """One run in this process. numba keeps the truth table in its cache, so each goal needs a cache of its own."""
    sys.path.insert(0, os.path.join(HERE, '..', '..'))
    from backend.neural import engine
    engine.TARGET[:] = [engine.TRUE if c == '1' else engine.FALSE for c in goal]        # before anything is compiled
    from backend.neural import perceptron as P
    batches = []
    solved, trials, _, best = P.train(P.strict_config(seed=seed, **HINTS[hints]),
                                      lambda u: batches.append((u.episodes, int(u.tally[:, 4].sum()))))
    right = None
    if best is not None:                                                                # again, pixel by pixel
        ends = [P.simulate(best[0], best[1], 24, P.CASE_A[c], P.CASE_B[c], 480)[0] for c in range(4)]
        right = sum(int(g[best[0] == P.OUT][0] == engine.TARGET[c]) for c, g in enumerate(ends))
    return dict(goal=goal, hints=hints, seed=seed, solved=bool(solved), trials=int(trials), right=right,
                first=next((t for t, n in batches if n), None), successes=sum(n for _, n in batches))


def apart(run):
    """The same in a process of its own, on one thread."""
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, NUMBA_CACHE_DIR=cache, NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        done = subprocess.run([sys.executable, os.path.abspath(__file__), *map(str, run)], env=env, check=True,
                              capture_output=True, text=True)
    print(done.stdout.strip(), flush=True)
    return json.loads(done.stdout)


if __name__ == '__main__':
    if len(sys.argv) == 4:
        print(json.dumps(one(sys.argv[1], sys.argv[2], int(sys.argv[3]))))
    else:
        with ThreadPoolExecutor(4) as pool:
            out = list(pool.map(apart, RUNS))
        with lzma.open(os.path.join(HERE, '..', 'data', 'designer_work.pkl.xz'), 'wb') as f:
            pickle.dump(out, f)
