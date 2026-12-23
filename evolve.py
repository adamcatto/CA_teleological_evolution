"""
Evolve the initial pixel grid and the local 3x3 rules of the cellular automaton until it computes XOR.

  pip install -r requirements-evolve.txt
  python evolve.py                       # writes outs/run_NNNN/
  python evolve.py --min-hidden 3 --attempt-evals 240000
  uvicorn viewer_server:app --port 8765  # pip install -r requirements-viewer.txt

Each grid starts with two truth values, which travel along axon pixels as particles; the answer is the truth
value that appears at the output pixel. The same grid and rules run on the four input cases in parallel.
Evolution starts from random grids and no rules. The limits on both are listed in `backend/neural/engine.py`.
The first start compiles the simulator (about a minute).
"""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from urllib.parse import quote

from backend.neural.search import EvolutionConfig, evolve
from backend.neural.solution import check, decode, run, summarize
from backend.run_paths import next_run_index_dir
from backend.run_recorder import RunRecorder
from backend.viewer_log import ViewerLogger


def parse_args():
    d = EvolutionConfig(workers=1)
    p = argparse.ArgumentParser(description="Evolve a grid and local rules that compute XOR")
    p.add_argument("--grid-size", type=int, default=d.grid_size)
    p.add_argument("--neuron-size", type=int, default=d.neuron_size,
                   help="side length of a hidden neuron (default 4)")
    p.add_argument("--min-hidden", type=int, default=d.min_hidden,
                   help="hidden neurons that XOR must depend on (default 2)")
    p.add_argument("--seed", type=int, default=d.seed, help="first attempt's seed; later attempts count up")
    p.add_argument("--workers", type=int, default=0, help="parallel attempts (default: all cores but one)")
    p.add_argument("--attempt-evals", type=int, default=d.attempt_evals, help="evaluations before an attempt restarts")
    p.add_argument("--polish-evals", type=int, default=d.polish_evals, help="evaluations spent tidying a solution")
    p.add_argument("--max-attempts", type=int, default=d.max_attempts)
    p.add_argument("--out-dir", type=str, default="", help="default: next free outs/run_NNNN/")
    return p.parse_args()


def main() -> int:
    args = vars(parse_args())
    out_dir = args.pop("out_dir") or next_run_index_dir("outs")
    cfg = EvolutionConfig(**args)
    os.makedirs(out_dir, exist_ok=True)
    recorder = RunRecorder(out_dir, save_episode_json=False)
    viewer = ViewerLogger(out_dir, session_config=asdict(cfg))
    url = f"http://127.0.0.1:8765/?session={quote(os.path.abspath(out_dir))}"
    print(f"grid {cfg.grid_size}x{cfg.grid_size}, {cfg.workers} worker(s), "
          f"at least {cfg.min_hidden} hidden neurons -> {out_dir}")
    print(f"Watch live: run `uvicorn viewer_server:app --port 8765` in a second terminal, then open\n  {url}")
    print("compiling / loading the simulator ...", flush=True)

    t0 = time.time()
    state = {"best": float("-inf"), "step": 0}

    def log(genome, fitness, seed, evals, phase):
        """One viewer episode + metrics row. ``loss`` = cases still wrong, so the existing chart works."""
        grid, rules = decode(genome, cfg.grid_size)
        rep = check(grid, rules)
        ca = run(grid, rules)
        state["step"] += 1
        solved = rep.correct == 4
        extra = {"seed": seed, "evals": evals, "cases_correct": rep.correct, "hidden_neurons": rep.hidden}
        info = {"automaton": ca, "reward": fitness, "solved": solved, "loss": 4 - rep.correct,
                "n_rules_total": len(rules), "n_rules_active": len(rules)}
        recorder.log_step(global_step=state["step"], step_in_phase=evals, phase=phase, info=info)
        viewer.log_episode(global_step=state["step"], phase=phase, automaton=ca, reward=fitness,
                           solved=solved, extra=extra)
        return grid, rules, rep

    def on_progress(p):
        if p.fitness <= state["best"]:
            return
        state["best"] = p.fitness
        log(p.genome, p.fitness, p.seed, p.evals, "evolve")
        print(f"[{time.time() - t0:6.1f}s] seed {p.seed:<4d} evals {p.evals:>7d}  fitness {p.fitness:.3f}  "
              f"correct {p.correct}/4  hidden neurons in use {p.needed}", flush=True)

    def on_attempt(r):
        if not r.solved:
            print(f"[{time.time() - t0:6.1f}s] seed {r.seed:<4d} gave up after {r.evals} evals", flush=True)

    try:
        result = evolve(cfg, on_progress, on_attempt)
    except KeyboardInterrupt:
        print(f"\nInterrupted. Progress so far is in {out_dir}")
        return 130
    if result is None:
        print("No solution. Raise --max-attempts or --attempt-evals, or lower --min-hidden.")
        return 1

    grid, rules, rep = log(result.genome, result.fitness, result.seed, result.evals, "final")
    ok = rep.correct == 4 and rep.needed >= cfg.min_hidden and not rep.problems
    with open(os.path.join(out_dir, "best.json"), "w", encoding="utf-8") as f:
        json.dump({
            "config": asdict(cfg), "seed": result.seed, "evals": result.evals, "fitness": result.fitness,
            "verified": ok, "correct": rep.correct, "steps": rep.steps, "hidden_neurons": rep.hidden,
            "problems": rep.problems, "grid": grid.tolist(),
            "rules": [{"name": r.name, "input": r.input_grid.tolist(), "output": r.output_grid.tolist()} for r in rules],
        }, f)
    print(f"\nSolved by seed {result.seed} after {result.evals} evaluations ({time.time() - t0:.1f}s)\n")
    print(summarize(grid, rules, rep))
    print(f"\nNeuralXORAutomaton: {'verified' if ok else 'MISMATCH - please report this seed'}")
    print(f"Saved {os.path.join(out_dir, 'best.json')}")
    print(f"Watch: uvicorn viewer_server:app --port 8765  then open {url}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
