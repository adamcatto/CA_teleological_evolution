"""
Learn, from a blank grid, a multilayer perceptron that computes XOR as a cellular automaton.

  pip install -r requirements-evolve.txt
  python perceptron.py                   # writes outs/run_NNNN/
  python perceptron.py --hidden 3        # another number of hidden neurons
  python perceptron.py --layers 2,2      # strict layers: each feeds only the next
  uvicorn viewer_server:app --port 8765  # pip install -r requirements-viewer.txt

You specify the end: how many neurons there are, what they look like, and that the output is A xor B. An untrained
network has to find the beginning (where the neurons sit, how the axons run) and the laws. The game and the
physics are described in `backend/neural/perceptron.py`. The first start compiles them (about a minute).
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
from functools import partial

import numpy as np


def parse_args():
    from backend.neural.perceptron import PerceptronConfig
    d = PerceptronConfig()
    p = argparse.ArgumentParser(description="Learn a cellular automaton that is a multilayer perceptron for XOR")
    p.add_argument("--grid-size", type=int, default=d.grid_size)
    p.add_argument("--hidden", type=int, default=d.hidden, help="hidden neurons, besides the output neuron (default 4)")
    p.add_argument("--layers", default="", metavar="N,N",
                   help="strict layers, e.g. 2,2: each feeds only the next. Default: hidden neurons may feed each other")
    p.add_argument("--seed", type=int, default=d.seed, help="seed of the first attempt; the others count up from it")
    p.add_argument("--attempts", type=int, default=16, help="attempts before giving up (default 16)")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                   help="attempts at the same time, one core each; the first that succeeds ends the search")
    p.add_argument("--max-episodes", type=int, default=d.max_episodes, help="per attempt")
    p.add_argument("--out", default=None, help="run folder (default outs/run_NNNN)")
    return p.parse_args()


def work(cfgs, queue):
    """Attempts one after the other, until one succeeds."""
    from backend.neural.perceptron import train
    for cfg in cfgs:
        ok, episodes, network, solution = train(cfg, lambda u: queue.put((cfg.seed, "update", u)))
        queue.put((cfg.seed, "end", (ok, episodes, network, solution)))
        if ok:
            return
    queue.put((None, "done", None))


def main() -> int:
    args = parse_args()
    os.environ["NUMBA_NUM_THREADS"] = "1"                   # the attempts share the cores, one each
    from backend.neural.perceptron import PerceptronConfig, strict_config
    from backend.neural.perceptron_solution import check, summarize
    from backend.neural.run_log import RunLog
    from backend.run_paths import next_run_index_dir

    layers = tuple(int(v) for v in args.layers.split(",") if v)
    options = dict(grid_size=args.grid_size, max_episodes=args.max_episodes)
    make = partial(strict_config, layers) if layers else partial(PerceptronConfig, hidden=args.hidden)
    cfgs = [make(seed=args.seed + i, **options) for i in range(max(1, args.attempts))]
    out_dir = args.out or next_run_index_dir("outs")
    log = RunLog(out_dir, cfgs[0])
    print(f"Run folder {out_dir}\nViewer     {log.url}\n", flush=True)
    t0 = time.time()
    context = mp.get_context("spawn")
    queue = context.Queue()
    count = max(1, min(args.workers, len(cfgs)))
    workers = [context.Process(target=work, args=(cfgs[i::count], queue), daemon=True) for i in range(count)]
    workers[0].start()                                      # it compiles; the others then find the result on disk
    waiting, running, last = workers[1:], len(workers), {}
    try:
        while running:
            seed, kind, data = queue.get()
            for w in waiting:
                w.start()
            waiting = []
            if kind == "update":
                if time.time() - last.get(seed, 0) > 4:
                    last[seed] = time.time()
                    right = data.tally.sum(axis=0) @ np.arange(5) / data.tally.sum()
                    ca, rules, rep = check(data.sample, cfgs[0].hidden)
                    log.record(ca, rules, rep, right / 4, data.episodes, f"learning, seed {seed}", episodes=data.episodes)
                    print(f"{time.time() - t0:5.0f}s  seed {seed}  {data.episodes:8d} episodes  neurons connected "
                          f"{data.share:4.0%}  right cases {right:.2f}/4  solved {data.solved:6.1%}", flush=True)
                continue
            if kind == "done":
                running -= 1
                continue
            ok, episodes, network, solution = data
            if not ok:
                print(f"seed {seed}: not solved after {episodes} episodes", flush=True)
                continue
            ca, rules, rep = check(solution, cfgs[0].hidden)
            log.record(ca, rules, rep, 1.0, episodes, "final", episodes=episodes)
            np.savez_compressed(os.path.join(out_dir, "network.npz"), parameters=network)
            verified = rep.correct == 4 and not rep.problems
            path = log.save(solution[0], rules, rep, verified, seed=seed, episodes=episodes, laws=solution[1].tolist())
            print(f"\nSeed {seed} solved it after {episodes} episodes ({time.time() - t0:.0f}s). The network's most "
                  f"probable choices:\n\n{summarize(solution[0], rules, rep, ca)}")
            print(f"\nChecked in NeuralXORAutomaton: {'ok' if verified else 'FAILED ' + '; '.join(rep.problems)}")
            print(f"Saved {path}")
            return 0 if verified else 2
    except KeyboardInterrupt:
        print(f"\nInterrupted. Progress so far is in {out_dir}")
        return 130
    finally:
        for w in workers:
            if w.is_alive():
                w.terminate()
    print("Not solved. Try another --seed or a larger --max-episodes.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
