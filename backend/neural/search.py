"""
Search driver: independent seeded attempts in parallel processes until one yields a neural XOR circuit.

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

from ..rule import Rule
from ..vocabulary import NeuralCellularAutomatonVocabulary as V
from . import engine
from .physics import SIGNALS, Network, Report, check

CHUNK = 2000


@dataclass
class EvolutionConfig:
    grid_size: int = 20             # smaller grids are cramped: at 16 half as many attempts succeed
    min_hidden: int = 2             # hidden neurons that must each be necessary for the answer
    seed: int = 0
    workers: int = 0                # 0 = all cores but one
    attempt_evals: int = 250_000    # give up on an attempt after this many evaluations
    polish_evals: int = 60_000      # after solving: shorten wiring, drop useless parts
    max_attempts: int = 100

    def __post_init__(self):
        if not 14 <= self.grid_size <= 64:
            raise ValueError("grid_size must be between 14 and 64")
        if not 1 <= self.min_hidden <= engine.MAX_HIDDEN:
            raise ValueError(f"min_hidden must be between 1 and {engine.MAX_HIDDEN}")
        if self.workers <= 0:
            self.workers = max(1, (os.cpu_count() or 2) - 1)


@dataclass
class Progress:
    seed: int
    evals: int
    fitness: float
    correct: int
    causal: int
    genome: np.ndarray


@dataclass
class Result:
    seed: int
    evals: int
    solved: bool
    fitness: float
    genome: np.ndarray


def decode(genome: np.ndarray, grid_size: int) -> Network:
    """Genome -> developed network with `Rule` objects, for the reference simulator and the viewer."""
    valid, anatomy, owner, body, _, _ = engine.develop(genome, grid_size)
    if not valid:
        raise ValueError("genome does not develop into a valid anatomy")
    rules = []
    for k, r in enumerate(engine.legal_rules(genome)):
        row = genome[engine.RULE_OFF + 10 * r:engine.RULE_OFF + 10 * r + 10].astype(int)
        out = np.zeros((3, 3), dtype=int)
        out[1, 1] = row[9]
        kind = "synapse" if row[4] == V.SYNAPSE else V(int(row[4])).name.lower()
        rules.append(Rule(f"{kind}_{k}", "", row[:9].reshape(3, 3).copy(), out, V))
    names = {0: "A", 1: "B", 2: "OUT"}
    for i in range(engine.FIRST_HIDDEN, engine.NODES):
        if genome[engine.NODE_OFF + 3 * i]:
            names[i] = f"H{len(names) - 2}"
    return Network(anatomy.astype(int), owner.astype(int), body.astype(int), rules, names)


def run_attempt(seed: int, cfg: EvolutionConfig, report: Optional[Callable[[Progress], None]] = None) -> Result:
    """One evolutionary run from random networks without any rules."""
    n, need = cfg.grid_size, cfg.min_hidden
    engine.seed_rng(seed)
    archive = engine.new_archive()
    best = np.zeros(engine.GENOME, dtype=np.int16)
    stats = np.array([-9.0, 0.0, 0.0])
    engine.init_archive(*archive, n, need, 500)
    evals, last, polish_from = 0, -9.0, None
    while True:
        engine.evolve_chunk(*archive, best, stats, n, need, CHUNK)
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
    engine.evaluate(engine.random_genome(cfg.grid_size), cfg.grid_size, cfg.min_hidden)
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
        while True:
            try:
                on_progress(q.get_nowait())
            except queue.Empty:
                return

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


# ------------------------------------------------------------------------------------ description


def describe_neuron(net: Network, neuron: int) -> str:
    """
    E.g. ``NAND(A, B)``. Input counts without a rule (they never occur in a solved network) are ignored
    when picking the name.
    """
    ids = net.input_ids(neuron)
    k = len(ids)
    if k == 0:
        return "no input"
    outs = ["?"] * (k + 1)              # response by number of TRUE inputs
    for r in reversed(net.rules):
        if r.input_grid[1, 1] == net.token(neuron):
            nt, nf = ((r.input_grid == s).sum() for s in SIGNALS)
            if nt + nf == k:
                outs[nt] = "T" if r.output_grid[1, 1] == SIGNALS[0] else "F"
    gates = {"FT": "COPY", "TF": "NOT"} if k == 1 else {
        "F" + "T" * k: "OR", "F" * k + "T": "AND", "T" * k + "F": "NAND", "T" + "F" * k: "NOR"}
    if k == 3:
        gates.update({"FFTT": "MAJORITY", "TTFF": "MINORITY"})
    args = ", ".join(sorted(net.names[i] for i in ids))
    if "T" in outs and "F" in outs:
        for table, name in gates.items():
            if all(o in ("?", t) for o, t in zip(outs, table)):
                return f"{name}({args})"
    return f"[0..{k} TRUE inputs -> {''.join(outs)}]({args})"


def render(net: Network) -> str:
    """ASCII anatomy: neuron bodies as their name's last character, synapses as ``+``, output ``O``."""
    n = net.anatomy.shape[0]
    rows = []
    for y in range(n):
        row = ""
        for x in range(n):
            if net.body[y, x] >= 0:
                row += "O" if net.body[y, x] == 2 else net.names[int(net.body[y, x])][-1]
            else:
                row += "+" if net.anatomy[y, x] == V.SYNAPSE else "."
        rows.append(row)
    return "\n".join(rows)


def summarize(net: Network, rep: Report) -> str:
    sym = {SIGNALS[0]: "T", SIGNALS[1]: "F", None: "-"}
    lines = [render(net), "", "Neurons (response for A,B = TF FT TT FF):"]
    for i, name in net.names.items():
        what = "input" if i < 2 else describe_neuron(net, i)
        lines.append(f"  {name:4s}{' '.join(sym[v] for v in rep.responses[name])}   {what}")
    lines.append("Lesions (best result when the neuron is replaced by a constant TRUE or FALSE):")
    for name, c in rep.lesions.items():
        lines.append(f"  {name:4s}{c}/4   {'necessary' if name in rep.causal else 'not necessary'}")
    synapses = int((net.anatomy == V.SYNAPSE).sum())
    lines.append(f"Rules: {len(net.rules)}   synapse cells: {synapses}   physics violations: {len(rep.violations)}")
    return "\n".join(lines)


__all__ = ["EvolutionConfig", "Progress", "Result", "check", "decode", "describe_neuron", "evolve",
           "render", "run_attempt", "summarize"]
