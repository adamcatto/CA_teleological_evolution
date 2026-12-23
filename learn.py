"""
Learn the grid and the local 3x3 rules of the cellular automaton with reinforcement learning, from nothing.

  pip install -r requirements-evolve.txt
  python learn.py                        # writes outs/run_NNNN/
  python learn.py --grid-size 16         # faster
  uvicorn viewer_server:app --port 8765  # pip install -r requirements-viewer.txt

An untrained network starts from a blank grid and no rules, draws axons and hidden neurons, writes the rules,
and is told only how many of the four XOR cases came out right. The rules of this game are listed in
`backend/neural/rl.py`. The first start compiles it (about a minute).
"""
import argparse
import os
import sys
import time

import numpy as np

from backend.neural.rl import LearningConfig, train
from backend.neural.run_log import RunLog
from backend.neural.solution import summarize
from backend.run_paths import next_run_index_dir


def parse_args():
    d = LearningConfig()
    p = argparse.ArgumentParser(description="Learn a grid and local rules that compute XOR, with PPO")
    p.add_argument("--grid-size", type=int, default=d.grid_size)
    p.add_argument("--neuron-size", type=int, default=d.neuron_size,
                   help="side length of a hidden neuron (default 4)")
    p.add_argument("--reward", choices=("cases", "win"), default=d.reward,
                   help="fraction of the four cases that are right (default), or 1 only if all are")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--batch", type=int, default=d.batch, help="episodes between updates of the network")
    p.add_argument("--rate", type=float, default=d.rate, help="learning rate")
    p.add_argument("--entropy", type=float, default=d.entropy, help="bonus that keeps the policy exploring")
    p.add_argument("--target", type=float, default=d.target,
                   help="stop when this fraction of the sampled episodes solves XOR")
    p.add_argument("--max-episodes", type=int, default=d.max_episodes)
    p.add_argument("--out-dir", type=str, default="", help="default: next free outs/run_NNNN/")
    return p.parse_args()


def main() -> int:
    args = vars(parse_args())
    out_dir = args.pop("out_dir") or next_run_index_dir("outs")
    cfg = LearningConfig(**args)
    run_log = RunLog(out_dir, cfg)
    print(f"grid {cfg.grid_size}x{cfg.grid_size}, seed {cfg.seed} -> {out_dir}")
    print(f"Watch live: run `uvicorn viewer_server:app --port 8765` in a second terminal, then open\n  {run_log.url}")
    print("compiling / loading ...", flush=True)
    t0 = time.time()

    def on_update(u):
        """The viewer gets one ordinary episode per update, not the best one, so it shows what has been learned."""
        run_log.log(u.genome, u.mean_correct / 4, u.episodes, "learn", full=False, episodes=u.episodes,
                    batch_cases_correct=u.tally.tolist())
        print(f"[{time.time() - t0:6.1f}s] episodes {u.episodes:>7d}  correct cases {u.mean_correct:.2f}/4 on average  "
              f"solved {u.solved:6.1%}", flush=True)

    try:
        solved, episodes, network, genome = train(cfg, on_update)
    except KeyboardInterrupt:
        print(f"\nInterrupted. Progress so far is in {out_dir}")
        return 130
    np.savez_compressed(os.path.join(out_dir, "network.npz"), parameters=network)
    if not solved:
        print("Not solved. Try another --seed or a larger --max-episodes.")
        return 1

    grid, rules, rep = run_log.log(genome, 1.0, episodes, "final", episodes=episodes)
    ok = rep.correct == 4 and not rep.problems
    path = run_log.save(grid, rules, rep, ok, seed=cfg.seed, episodes=episodes)
    print(f"\nSolved after {episodes} episodes ({time.time() - t0:.1f}s). The network's most probable choices:\n")
    print(summarize(grid, rules, rep))
    print(f"\nNeuralXORAutomaton: {'verified' if ok else 'MISMATCH - please report this seed'}")
    print(f"Saved {path}")
    print(f"Watch: uvicorn viewer_server:app --port 8765  then open {run_log.url}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
