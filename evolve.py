"""
Evolve a neural circuit that computes XOR inside the cellular automaton.

  pip install -r requirements-evolve.txt
  python evolve.py                       # writes outs/run_NNNN/
  python evolve.py --grid-size 24 --min-hidden 3
  uvicorn viewer_server:app --port 8765  # pip install -r requirements-viewer.txt

Evolution starts from random neurons, random wiring and no rules. See `backend/neural/physics.py` for
what counts as neural. The first start compiles the simulator (about half a minute).
"""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from urllib.parse import quote

from backend.neural.physics import StackedRun
from backend.neural.search import EvolutionConfig, check, decode, describe_neuron, evolve, summarize
from backend.run_paths import next_run_index_dir
from backend.run_recorder import RunRecorder
from backend.viewer_log import ViewerLogger


def parse_args():
    d = EvolutionConfig(workers=1)
    p = argparse.ArgumentParser(description="Evolve a neural XOR circuit in a cellular automaton")
    p.add_argument("--grid-size", type=int, default=d.grid_size)
    p.add_argument("--min-hidden", type=int, default=d.min_hidden,
                   help="hidden neurons that must each be necessary: freezing any of them at a constant "
                        "breaks XOR (default 2)")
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
          f"at least {cfg.min_hidden} necessary hidden neurons -> {out_dir}")
    print(f"Watch live: run `uvicorn viewer_server:app --port 8765` in a second terminal, then open\n  {url}")
    print("compiling / loading the simulator ...", flush=True)

    t0 = time.time()
    state = {"best": float("-inf"), "step": 0}

    def log(genome, fitness, seed, evals, phase):
        """One viewer episode + metrics row. ``loss`` = cases still wrong, so the existing chart works."""
        net = decode(genome, cfg.grid_size)
        rep = check(net)
        state["step"] += 1
        run = StackedRun(net)
        extra = {
            "seed": seed, "evals": evals, "cases_correct": rep.correct, "necessary_hidden": rep.causal,
            "neurons": {net.names[i]: describe_neuron(net, i) for i in net.names if i > 1},
        }
        solved = rep.correct == 4
        info = {"automaton": run, "reward": fitness, "solved": solved, "loss": 4 - rep.correct,
                "n_rules_total": len(net.rules), "n_rules_active": len(net.rules)}
        recorder.log_step(global_step=state["step"], step_in_phase=evals, phase=phase, info=info)
        viewer.log_episode(global_step=state["step"], phase=phase, automaton=run, reward=fitness,
                           solved=solved, extra=extra)
        return net, rep

    def on_progress(p):
        if p.fitness <= state["best"]:
            return
        state["best"] = p.fitness
        log(p.genome, p.fitness, p.seed, p.evals, "evolve")
        print(f"[{time.time() - t0:6.1f}s] seed {p.seed:<4d} evals {p.evals:>7d}  fitness {p.fitness:.3f}  "
              f"correct {p.correct}/4  necessary hidden {p.causal}", flush=True)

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

    net, rep = log(result.genome, result.fitness, result.seed, result.evals, "final")
    ok = rep.correct == 4 and len(rep.causal) >= cfg.min_hidden and not rep.violations
    with open(os.path.join(out_dir, "best.json"), "w", encoding="utf-8") as f:
        json.dump({
            "config": asdict(cfg), "seed": result.seed, "evals": result.evals, "fitness": result.fitness,
            "verified": ok, "correct": rep.correct, "lesions": rep.lesions, "violations": rep.violations,
            "neurons": {net.names[i]: describe_neuron(net, i) for i in net.names if i > 1},
            "anatomy": net.anatomy.tolist(),
            "rules": [{"name": r.name, "input": r.input_grid.tolist(), "output": r.output_grid.tolist()} for r in net.rules],
            "genome": result.genome.tolist(),
        }, f, indent=1)
    print(f"\nSolved by seed {result.seed} after {result.evals} evaluations ({time.time() - t0:.1f}s)\n")
    print(summarize(net, rep))
    print(f"\nReference simulator: {'verified' if ok else 'MISMATCH - please report this seed'}")
    print(f"Saved {os.path.join(out_dir, 'best.json')}")
    print(f"Watch: uvicorn viewer_server:app --port 8765  then open {url}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
