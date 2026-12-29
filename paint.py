"""
Learn to paint a whole grid, pixel by pixel, that computes XOR as a multilayer perceptron.

  pip install -r requirements-evolve.txt
  python paint.py                        # writes outs/run_NNNN/
  uvicorn viewer_server:app --port 8765  # pip install -r requirements-viewer.txt

Nothing is on the grid at the start except the two inputs and the output pixel. The network paints everything else and
chooses the laws. The rewards describe what a perceptron looks like, see `backend/neural/painter.py`. Every grid that is
painted on the way is saved in `episodes.bin`.
"""
import argparse
import os
import sys
import time

import numpy as np


def parse_args():
    from backend.neural.painter import ALGORITHMS, PainterConfig
    d = PainterConfig()
    p = argparse.ArgumentParser(description="Learn to paint a cellular automaton that is a multilayer perceptron for XOR")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--moves", type=int, default=d.moves, help="of the pen, for each grid")
    p.add_argument("--max-episodes", type=int, default=d.max_episodes)
    p.add_argument("--algorithm", choices=ALGORITHMS, default=d.algorithm,
                   help="ppo (default); ppo-total: every decision is credited with the total reward of its grid; grpo: no value "
                        "estimate, whole grids are compared within a group; grpo-steps: the same for the reward from each move on")
    p.add_argument("--group", type=int, default=d.group, help="grids in a group, for grpo and grpo-steps")
    p.add_argument("--kl", type=float, default=d.kl,
                   help="penalty for moving away from a slowly following copy of the network (default 0, none)")
    p.add_argument("--structure", type=float, default=d.structure,
                   help="penalty for each pixel in which a grid differs from the last batch, tolerant to shifts by one pixel "
                        "(default 0, none)")
    p.add_argument("--threads", type=int, default=os.cpu_count() or 1, help="cores to use; does not change the result")
    p.add_argument("--no-episodes", action="store_true", help="do not save every painted grid (about 30 MB)")
    p.add_argument("--out", default=None, help="run folder (default outs/run_NNNN)")
    return p.parse_args()


def main() -> int:
    if "--threads" in sys.argv[1:-1]:                       # numba reads it when it is imported
        os.environ["NUMBA_NUM_THREADS"] = sys.argv[sys.argv.index("--threads") + 1]
    args = parse_args()
    from backend.neural.painter import FED, PAIR, RIGHT, EpisodeFile, PainterConfig, train
    from backend.neural.painter_solution import check
    from backend.neural.perceptron_solution import summarize
    from backend.neural.run_log import RunLog
    from backend.run_paths import next_run_index_dir

    cfg = PainterConfig(seed=args.seed, moves=args.moves, max_episodes=args.max_episodes, algorithm=args.algorithm,
                        group=args.group, kl=args.kl, structure=args.structure)
    out_dir = args.out or next_run_index_dir("outs")
    log = RunLog(out_dir, cfg)
    print(f"Run folder {out_dir}\nViewer     {log.url}\n", flush=True)
    episodes = None if args.no_episodes else EpisodeFile(os.path.join(out_dir, "episodes.bin"), "wb")
    t0, last = time.time(), 0.0

    def report(u):
        nonlocal last
        if episodes:
            episodes.write(u)
        if time.time() - last > 10:
            last = time.time()
            ca, rules, rep = check(u.grids[0], u.laws[0], examine=False)
            log.record(ca, rules, rep, rep.correct / 4, u.episodes, f"learning, seed {cfg.seed}", episodes=u.episodes)
            print(f"{time.time() - t0:5.0f}s  {u.episodes:7d} grids  neurons that work {u.facts[:, FED].mean():.1f}  "
                  f"parts of XOR {np.mean(u.facts[:, PAIR]):4.0%}  XOR {np.mean(u.facts[:, RIGHT] == 4):6.1%}", flush=True)

    ok, count, network, solution = train(cfg, report)
    if solution is None:
        print("Not solved. Try another --seed or a larger --max-episodes.")
        return 1
    ca, rules, rep = check(*solution)
    log.record(ca, rules, rep, 1.0, count, "final", episodes=count)
    np.savez_compressed(os.path.join(out_dir, "network.npz"), parameters=network)
    verified = rep.correct == 4 and not rep.problems
    path = log.save(solution[0], rules, rep, verified, seed=cfg.seed, episodes=count, laws=solution[1].tolist())
    print(f"\n{'Solved' if ok else 'Ended'} after {count} grids ({time.time() - t0:.0f}s). One of the last that compute XOR:"
          f"\n\n{summarize(solution[0], rules, rep, ca)}")
    print(f"\nChecked in NeuralXORAutomaton: {'ok' if verified else 'FAILED ' + '; '.join(rep.problems)}\nSaved {path}")
    return 0 if ok and verified else 2


if __name__ == "__main__":
    sys.exit(main())
