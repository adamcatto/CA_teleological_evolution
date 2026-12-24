"""
Repeats one learning or search run that solves XOR and keeps every initial grid that was tried, in order.

  python paper/plasticity/record.py                    # all methods except painter, a few minutes
  python paper/plasticity/record.py particles strict   # some of them
  python paper/plasticity/record.py painter RUN.bin    # from the episodes that painter_runs.py or paint.py saved

Writes outs/plasticity/NAME.npz with
  grids    (trials, n, n) tokens of each initial grid, without the two truth values
  correct  (trials,) right answers of the four cases
  fitness  (trials,) what evolution selects on; missing for learning, where nothing is kept from one grid to the next
  final    the grid that the run ends with
The runs are the ordinary ones: a copy of the compiled loops gets one more line that writes the grid down, which draws no
random numbers. Two methods are no longer in the code; their commits are checked out into a temporary folder.
"""
import copy, inspect, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "outs", "plasticity")
COMMITS = {"circuits": "1472aa7", "pixels": "8a0c07c"}
# The runs that the README and website show for a method, else the first seed that succeeds
SEEDS = {"circuits": None, "pixels": None, "particles": 211, "blank": 0, "strict": 0, "relaxed": 0}
MOST = 450_000


class Log:
    def __init__(self, n):
        import numpy as np
        self.grids = np.zeros((MOST, n, n), dtype=np.int8)
        self.correct = np.full(MOST, -1, dtype=np.int8)
        self.fitness = np.zeros(MOST, dtype=np.float32)
        self.count = np.zeros(1, dtype=np.int64)

    @property
    def arrays(self):
        return self.grids, self.correct, self.fitness, self.count

    def save(self, name, final, seed, fitness=False, **extra):
        import numpy as np
        kept = np.flatnonzero(self.correct >= 0)
        os.makedirs(OUT, exist_ok=True)
        data = dict(grids=self.grids[kept], correct=self.correct[kept], final=final, seed=seed, **extra)
        if fitness:
            data["fitness"] = self.fitness[kept]
        np.savez_compressed(os.path.join(OUT, f"{name}.npz"), **data)
        first = int(np.argmax(data["correct"] == 4)) + 1
        print(f"{name}: seed {seed}, {len(kept)} trials, the first with four right cases is number {first}, "
              f"{(data['correct'] == 4).sum()} in all", flush=True)


def with_log(module, name, *changes, parallel=False):
    """The compiled function ``name`` of a module with an additional last argument ``log`` and some lines changed."""
    from numba import njit
    source = inspect.getsource(getattr(module, name).py_func)
    source = source[source.index("def "):].replace("):\n", ", log):\n", 1)
    for old, new in changes:
        assert source.count(old) == 1, (name, old)
        source = source.replace(old, new)
    space = dict(module.__dict__)
    exec(source, space)
    return njit(parallel=parallel)(space[name])


NOTE = """
        i = log[3][0]
        log[0][i], log[1][i], log[2][i] = {grid}, correct, {fitness}
        log[3][0] = i + 1"""


def evolution(name):
    """circuits, pixels and particles: 300 to 500 random grids, then mutations of grids from the archive."""
    from backend.neural import engine, search
    grid, fitness = "g[:n * n].reshape((n, n))", "f"
    if name == "circuits":
        grid, scored, tested = "develop(g, n)[1].astype(np.int8)", "f, key, {}, _, _", "f, key, correct, causal, valid"
    elif name == "pixels":
        scored, tested, fitness = "f, key, {}, _, _", "f, key, correct, needed, mixed", "-9.0 if mixed else f"
    else:
        scored, tested = "f, key, {}, _", "f, key, correct, needed"
    call = " = evaluate(g, n, min_hidden)"
    note = NOTE.format(grid=grid, fitness=fitness)
    after = note
    if name == "circuits":                                  # an anatomy that cannot exist is never run
        after = "\n        if not valid:\n            continue" + note
    start = with_log(engine, "init_archive",
                     (scored.format("_") + call, scored.format("correct") + call + note.replace(fitness, "f")))
    chunk = with_log(engine, "evolve_chunk", (tested + call, tested + call + after))
    log = None
    engine.init_archive = lambda *a: start(*a, log.arrays)
    engine.evolve_chunk = lambda *a: chunk(*a, log.arrays)
    seed = SEEDS[name] or 0
    while True:
        cfg = search.EvolutionConfig(workers=1, seed=seed)
        log = Log(cfg.grid_size)
        result = search.run_attempt(seed, cfg)
        if result.solved:
            break
        print(f"{name}: seed {seed} does not solve XOR", flush=True)
        seed += 1
    n = cfg.grid_size
    final = engine.develop(result.genome, n)[1] if name == "circuits" else result.genome[:n * n].reshape(n, n)
    log.save(name, final.astype("int8"), seed, fitness=True)


def learning(name):
    """blank (learn.py), strict and relaxed (perceptron.py): every episode that the network plays."""
    import numpy as np
    where = "log[3][0] + c * (episodes // CHUNKS) + e"
    if name == "blank":
        from backend.neural import rl as module
        cfg = module.LearningConfig(seed=SEEDS[name])
        play = "play(theta, n, size, part, genomes[c], False, win_only)"
        batch = with_log(module, "play_batch", ("for _ in range", "for e in range"), (f"tally[c, {play}] += 1", f"""r = {play}
            tally[c, r] += 1
            log[0][{where}] = genomes[c][:n * n].reshape((n, n))
            log[1][{where}] = r"""), parallel=True)
    else:
        from backend.neural import perceptron as module
        cfg = module.strict_config(seed=SEEDS[name]) if name == "strict" else module.PerceptronConfig(seed=SEEDS[name])
        line = "tally[c, int(share > 0.999), correct] += 1"
        batch = with_log(module, "play_batch", ("for _ in range", "for e in range"), (line, line + f"""
            log[0][{where}] = grid
            log[1][{where}] = correct"""), parallel=True)
    log = Log(cfg.grid_size)
    ordinary, batches, same = module.play_batch, 0, 0

    def play_batch(*a):
        # The network learns from the ordinary batch. The same batch is then played again to write the grids down: the
        # changed loop is compiled a little differently, and with fast floating point that can alter a rare choice.
        nonlocal batches, same
        again = [copy.deepcopy(v) if isinstance(v, (tuple, np.ndarray)) else v for v in a]
        out = ordinary(*a)
        copied = batch(*again, log.arrays)
        batches += 1
        same += np.array_equal(out if name == "blank" else out[0], copied if name == "blank" else copied[0])
        log.count[0] += cfg.batch
        return out
    module.play_batch = play_batch
    solved, _, _, best = module.train(cfg)
    assert solved
    print(f"{name}: {same} of {batches} batches have exactly the same results when played again")
    n = cfg.grid_size
    log.save(name, best[:n * n].reshape(n, n) if name == "blank" else best[0], cfg.seed)


def painter(path):
    import numpy as np
    from backend.neural import painter as Q
    grids, correct = [], []
    for u in Q.EpisodeFile(path):
        grids.append(u.grids)
        right = u.facts[:, Q.RIGHT].astype(np.int8)        # by the wiring
        correct.append(np.where(right == Q.RIGHT_IF_FED, 0, right).astype(np.int8))     # a neuron waits forever: no answer
    log = Log(Q.N)
    log.grids, log.correct = np.concatenate(grids), np.concatenate(correct)
    last = np.flatnonzero(log.correct == 4)[-1]
    log.save("painter", log.grids[last], int("".join(c for c in os.path.basename(path) if c.isdigit()) or 0))


if __name__ == "__main__":
    names = sys.argv[1:] or list(SEEDS)
    if names[0] == "--one":                                 # a process of its own for each version of the code
        sys.path.insert(0, names[1])
        (evolution if names[2] in ("circuits", "pixels", "particles") else learning)(names[2])
    elif names[0] == "painter":
        sys.path.insert(0, ROOT)
        painter(names[1])
    else:
        for name in names:
            code = ROOT
            if name in COMMITS:
                code = tempfile.mkdtemp()
                archive = subprocess.run(["git", "-C", ROOT, "archive", COMMITS[name], "backend"], check=True, capture_output=True)
                subprocess.run(["tar", "-x", "-C", code], input=archive.stdout, check=True)
            subprocess.run([sys.executable, os.path.abspath(__file__), "--one", code, name], check=True)
