"""
Data for the website pages of the three oldest methods: docs/method/early.js. It takes the place of docs/data.js there.

  python paper/analysis/site_early.py circuits         # one evolutionary run each, under a minute
  python paper/analysis/site_early.py pixels
  python paper/analysis/site_early.py reinforce        # python train.py as it is: 17,000 grids, 4 minutes; needs PyTorch
  python paper/analysis/site_early.py reinforce_rules  # grids and rules together, all 7 stages: 7,000 episodes, 15 minutes
  python paper/analysis/site_early.py write            # collects the four results

The code of circuits and pixels is no longer on main; their commits are unpacked into a temporary folder. The seeds are
those of the videos of initial grids (paper/plasticity/record.py).
"""
import io, json, os, pickle, subprocess, sys, tarfile, tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "outs", "early")
COMMITS = {"circuits": ("1472aa7", 3), "pixels": ("8a0c07c", 0)}


def enc(grid):
    """Tokens as letters, 'a' + token, as in site_data.py."""
    return "".join(chr(97 + int(v)) for v in np.asarray(grid).reshape(-1))


def save(name, data):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".pkl"), "wb") as f:
        pickle.dump(data, f)


def evolved(name):
    """The solution of one run in the four cases, and the best grid whenever the best fitness rose."""
    commit, seed = COMMITS[name]
    folder = tempfile.mkdtemp()
    code = subprocess.run(["git", "archive", commit, "backend"], cwd=ROOT, check=True, capture_output=True).stdout
    tarfile.open(fileobj=io.BytesIO(code)).extractall(folder, filter="data")
    sys.path.insert(0, folder)
    from backend.neural import engine, search
    cfg = search.EvolutionConfig(workers=1, seed=seed)
    n, best = cfg.grid_size, []
    result = search.run_attempt(seed, cfg, lambda p: best.append((p.evals, p.fitness, p.correct, p.genome.copy())))
    assert result.solved
    if name == "circuits":
        from backend.neural.physics import check, run_cases
        net = search.decode(result.genome, n)
        report, runs = check(net), run_cases(net)
        steps = max(len(r.history) for r in runs)
        film = [[r.history[min(t, len(r.history) - 1)] for r in runs] for t in range(steps)]
        rules, grid = len(net.rules), lambda g: engine.develop(g, n)[1]
        assert report.correct == 4 and not report.violations
    else:
        from backend.neural.solution import check, decode, run
        base, listed = decode(result.genome, n)
        report, ca = check(base, listed), run(base, listed)
        film = [[frame[s] for s in ca._subgrid_row_slices] for frame in ca.history]
        rules, grid = len(listed), lambda g: g[:n * n].reshape(n, n)
        assert report.correct == 4 and not report.problems
    print(name, result.evals, "evaluations,", rules, "rules,", len(film) - 1, "steps\n", report)
    save(name, dict(film=[[enc(g) for g in f] for f in film], evals=result.evals,
                    best=[dict(e=e, f=round(float(f), 3), c=c, g=enc(grid(g))) for e, f, c, g in best]))


def reinforce(name):
    """train.py with one addition: after each episode, what was painted and how it ended is written down."""
    sys.path.insert(0, ROOT)
    os.chdir(tempfile.mkdtemp())
    import torch
    torch.set_num_threads(1)
    import train
    from backend.network import CellularAutomatonGenerationPolicyNetwork as Policy
    from backend.vocabulary import NeuralCellularAutomatonVocabulary as V
    log, grids, last = [], [], None

    def answers(ca):
        """Most cases that are right at the same step, at the first output pixel of each case."""
        frames = [[f[s] for s in ca._subgrid_row_slices] for f in ca.history]
        most = 0
        for frame in frames[1:]:
            right = 0
            for start, now, want in zip(frames[0], frame, ca.intended_evals_per_grid):
                at = np.argwhere(start == V.OUTPUT_NEURON.value)
                right += len(at) > 0 and now[tuple(at[0])] == (V.TRUE.value if want else V.FALSE.value)
            most = max(most, int(right))
        return most

    def noted(step):
        def f(self, *a, **k):
            nonlocal last
            info = step(self, *a, **k)
            ca = info["automaton"]
            first = np.asarray(ca.history[0])[ca._subgrid_row_slices[0]]
            log.append((info["reward"], bool(info["solved"]), answers(ca), int((first == V.OUTPUT_NEURON.value).sum()),
                        int((first == V.INPUT_NEURON.value).sum()), int((first != V.EMPTY.value).sum()) - 2,
                        any((a != b).any() for a, b in zip(ca.history, list(ca.history)[1:]))))
            grids.append(first.astype(np.int8).copy())
            last = ca
            return info
        return f
    for step in ("train_step", "pretrain_grid_step"):
        setattr(Policy, step, noted(getattr(Policy, step)))
    config = ["--config", os.path.join(ROOT, "default_session.json"), "--steps", "7000"] if name == "reinforce_rules" \
        else ["--config", os.path.join(ROOT, "curriculum_session.json")]
    sys.argv = ["train.py", *config, "--no-episodes-all", "--log-every", "500", "--out-dir", "run"]
    train.main()
    film = [[f[s] for s in last._subgrid_row_slices] for f in last.history]
    log = np.array(log, dtype=float)
    print(name, len(log), "episodes,", int(log[:, 1].sum()), "solve XOR, most cases right at once", log[:, 2].max(),
          "\nepisodes in which a rule changed any pixel:", int(log[:, 6].sum()))
    save(name, dict(log=log, grids=np.array(grids), film=[[enc(g) for g in f] for f in film]))


def write():
    data = {k: pickle.load(open(os.path.join(OUT, k + ".pkl"), "rb")) for k in ("circuits", "pixels")}
    for name, stages in (("reinforce", [1000, 5000, 3000, 2000, 2000, 2000, 2000]), ("reinforce_rules", [1000] * 7)):
        r = pickle.load(open(os.path.join(OUT, name + ".pkl"), "rb"))
        log, ends, every = r["log"], np.cumsum(stages), len(r["log"]) // 100
        assert len(log) == ends[-1]
        data[name] = dict(
            stages=[int(e) for e in ends], cases=[int((log[:, 2] == c).sum()) for c in range(5)], moved=int(log[:, 6].sum()) if log.shape[1] > 6 else 0,
            # one point for each 1% of the run: mean reward, and the last grid
            curve=[dict(e=(i + 1) * every, r=round(float(log[i * every:(i + 1) * every, 0].mean()), 2), g=enc(r["grids"][(i + 1) * every - 1])) for i in range(100)],
            first=[dict(e=i + 1, g=enc(r["grids"][i])) for i in range(4)],
            ends=[dict(e=int(e), g=enc(r["grids"][e - 1])) for e in ends], film=r["film"])
    path = os.path.join(ROOT, "docs", "method", "early.js")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("const DATA=" + json.dumps(data, separators=(",", ":")) + ";\n")
    print(path, os.path.getsize(path))


if __name__ == "__main__":
    what = sys.argv[1]
    evolved(what) if what in COMMITS else write() if what == "write" else reinforce(what)
