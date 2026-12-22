"""
Search driver: independent seeded attempts in parallel processes until one yields a grid and rules that
compute XOR.

Attempts are heavy-tailed (they solve early or stall), so each gets a fixed evaluation budget and is
then dropped for a fresh one. An attempt is deterministic given its seed.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import signal
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from . import engine

CHUNK = 2000


@dataclass
class EvolutionConfig:
    grid_size: int = 16
    neuron_size: int = 3            # hidden neurons are solid blocks of at least this many pixels squared
    min_hidden: int = 2             # hidden neurons that must each be necessary and compute a feature
    seed: int = 0
    workers: int = 0                # 0 = all cores but one
    attempt_evals: int = 120_000    # give up on an attempt after this many evaluations
    polish_evals: int = 100_000     # after solving: remove useless pixels and rules, straighten the flow
    max_attempts: int = 200

    def __post_init__(self):
        if not 14 <= self.grid_size <= 64:
            raise ValueError("grid_size must be between 14 and 64")
        if not 1 <= self.neuron_size <= 4:
            raise ValueError("neuron_size must be between 1 and 4")
        if self.min_hidden < 1:
            raise ValueError("min_hidden must be at least 1")
        if self.workers <= 0:
            self.workers = max(1, (os.cpu_count() or 2) - 1)


@dataclass
class Progress:
    seed: int
    evals: int
    fitness: float
    correct: int
    needed: int
    genome: np.ndarray


@dataclass
class Result:
    seed: int
    evals: int
    solved: bool
    fitness: float
    genome: np.ndarray


def run_attempt(seed: int, cfg: EvolutionConfig, report: Optional[Callable[[Progress], None]] = None) -> Result:
    """One evolutionary run from random grids without any rules."""
    n, block, need = cfg.grid_size, cfg.neuron_size, cfg.min_hidden
    engine.seed_rng(seed)
    archive = engine.new_archive(n)
    best = np.zeros(n * n + engine.RULES * engine.RULE_LEN, dtype=np.int8)
    stats = np.array([-9.0, 0.0, 0.0])
    engine.init_archive(*archive, n, block, need, 500)
    evals, last, polish_from = 0, -9.0, None
    while True:
        engine.evolve_chunk(*archive, best, stats, n, block, need, CHUNK, 0.6 if polish_from is None else 0.9)
        evals += CHUNK
        if stats[0] > last:
            last = stats[0]
            if report is not None:
                report(Progress(seed, evals, float(stats[0]), int(stats[1]), int(stats[2]), best.copy()))
        if polish_from is None and stats[1] == 4 and stats[2] >= need:
            polish_from = evals
        if polish_from is not None:
            if evals - polish_from >= cfg.polish_evals:
                return Result(seed, evals, True, float(stats[0]), best)
        elif evals >= cfg.attempt_evals:
            return Result(seed, evals, False, float(stats[0]), best)


_queue = None


def _init_worker(q) -> None:
    global _queue
    _queue = q
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl-C is handled by the parent


def _worker(args) -> Result:
    seed, cfg = args
    return run_attempt(seed, cfg, _queue.put)


def evolve(cfg: EvolutionConfig, on_progress: Callable[[Progress], None],
           on_attempt: Callable[[Result], None]) -> Optional[Result]:
    """
    Run attempts with seeds ``cfg.seed, cfg.seed + 1, ...`` until one is solved; None if none is.
    With several workers the first to finish wins. Re-run its seed with ``workers=1`` to reproduce it.
    """
    engine.evaluate(engine.random_genome(cfg.grid_size, cfg.neuron_size), cfg.grid_size, cfg.min_hidden)
    seeds = range(cfg.seed, cfg.seed + cfg.max_attempts)
    if cfg.workers == 1:
        for s in seeds:
            res = run_attempt(s, cfg, on_progress)
            on_attempt(res)
            if res.solved:
                return res
        return None

    ctx = mp.get_context("spawn")
    q = ctx.Queue()

    def drain():
        best = None                                         # reporting is slower than progress early on
        while True:
            try:
                p = q.get_nowait()
            except queue.Empty:
                break
            if best is None or p.fitness > best.fitness:
                best = p
        if best is not None:
            on_progress(best)

    with ctx.Pool(cfg.workers, initializer=_init_worker, initargs=(q,)) as pool:
        pending = [pool.apply_async(_worker, ((s, cfg),)) for s in seeds]
        while pending:
            time.sleep(0.1)
            drain()
            for job in [j for j in pending if j.ready()]:
                pending.remove(job)
                res = job.get()
                on_attempt(res)
                if res.solved:
                    drain()
                    pool.terminate()
                    return res
    return None
