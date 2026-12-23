"""Run folder of a search: metrics, viewer episodes and ``best.json``. Everything is run in ``NeuralXORAutomaton``."""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from urllib.parse import quote

import numpy as np

from ..run_recorder import RunRecorder
from ..viewer_log import ViewerLogger
from .solution import OUT, Report, check, correct_cases, decode, run, run_problems


class RunLog:
    def __init__(self, out_dir: str, cfg):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.cfg, self.steps = out_dir, cfg, 0
        self.recorder = RunRecorder(out_dir, save_episode_json=False)
        self.viewer = ViewerLogger(out_dir, session_config=asdict(cfg))
        self.url = f"http://127.0.0.1:8765/?session={quote(os.path.abspath(out_dir))}"

    def log(self, genome: np.ndarray, score: float, step: int, phase: str, full: bool = True, **extra):
        """
        One viewer episode + metrics row. ``loss`` = cases still wrong, so the existing chart works. Without
        ``full`` the hidden neurons are not examined, which takes one more run for each of them.
        """
        grid, rules = decode(genome, self.cfg.grid_size)
        ca = run(grid, rules)
        if not (grid == OUT).any():                         # learning can leave such a grid behind
            rep = Report(0, len(ca.history) - 1, [], ["no output pixel"])
        elif full:
            rep = check(grid, rules)
        else:
            rep = Report(correct_cases(ca, grid), len(ca.history) - 1, [], run_problems(ca, grid))
        self.record(ca, rules, rep, score, step, phase, **extra)
        return grid, rules, rep

    def record(self, ca, rules, rep: Report, score: float, step: int, phase: str, **extra) -> None:
        self.steps += 1
        solved = rep.correct == 4
        info = {"automaton": ca, "reward": score, "solved": solved, "loss": 4 - rep.correct,
                "n_rules_total": len(rules), "n_rules_active": len(rules)}
        self.recorder.log_step(global_step=self.steps, step_in_phase=step, phase=phase, info=info)
        self.viewer.log_episode(global_step=self.steps, phase=phase, automaton=ca, reward=score, solved=solved,
                                extra={**extra, "cases_correct": rep.correct, "hidden_neurons": rep.hidden})

    def save(self, grid, rules, rep: Report, verified: bool, **extra) -> str:
        path = os.path.join(self.out_dir, "best.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "config": asdict(self.cfg), **extra,
                "verified": verified, "correct": rep.correct, "steps": rep.steps, "hidden_neurons": rep.hidden,
                "problems": rep.problems, "grid": grid.tolist(),
                "rules": [{"name": r.name, "input": r.input_grid.tolist(), "output": r.output_grid.tolist()}
                          for r in rules],
            }, f)
        return path
