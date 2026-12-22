# CA teleological evolution

Can we evolve a spatial initial condition (a grid of pixels) and local update rules on a fixed vocabulary
so that the cellular automaton solves XOR spatially? The same grid and rules run on the four input cases in
parallel, as a 2x2 set of grids. "Neural" is an analogy: the grids resemble small feed-forward nets.

## Evolving grid and rules

```bash
pip install -r requirements-evolve.txt -r requirements-viewer.txt
python evolve.py                         # first start compiles the simulator (about half a minute)
uvicorn viewer_server:app --port 8765    # second terminal, then open http://127.0.0.1:8765
```

**Viewer.** It shows every pixel of the four grids in its vocabulary colour. At each time step, pixels that
were just updated have a white frame, and the list on the right holds every local update: the rule, the 3x3
window it matched and the pixel it wrote. Point at a pixel or an update to find it on the other side. *Also
show as a network* adds an auxiliary drawing of the same grid as a graph. The page opens the newest run and
follows it; *Data source: History* steps through how the grid evolved.

**What evolves.** Two things, starting from random grids and an empty rule list:

- the initial grid, 16x16 tokens, changed pixel by pixel, by strokes of synapse pixels and by blocks of
  hidden-neuron pixels
- an ordered list of 3x3 -> 3x3 rules, `LocalRule` in `backend/rule.py`: a `Rule` in which `IGNORE` is a
  wildcard

**What runs them.** The unchanged `NeuralXORAutomaton`. The search uses a compiled copy of its dynamics that
the tests compare with it pixel by pixel. Every reported solution is run again in `NeuralXORAutomaton`.

**What is prescribed rather than evolved** (`viable`, `legal_rules` and `evaluate` in `engine.py`):

- Grid: at least 4 `INPUT_NEURON` pixels, all next to the two input values; hidden neurons are solid blocks
  of at least 3x3; neurons do not touch each other; one `OUTPUT_NEURON` pixel in the right quarter; the
  outermost pixels stay empty.
- Rules write one pixel. A truth value only arises next to a truth value, and a pixel that has one keeps
  it. `INPUT_NEURON` and `SYNAPSE` pixels copy. Rules of a hidden or output token are a threshold function of
  #TRUE - #FALSE, so no pixel can look XOR up from two wires.
- Wires conduct: a grid in which signals merge into a new function on a wire is discarded.
- A rule is stored once and used in all its rotations and reflections. The saved list is explicit and
  contains only the rules that match somewhere.
- The answer must be there within as many steps as the grid is wide.

**Fitness.** Correct cases, tissue reached by signals, a bonus once XOR exists anywhere on the grid, and for
4/4 grids a bonus per hidden neuron in use, up to `--min-hidden`. In use means that signals combine in it
into a new function of A and B that is not yet XOR (it does not just pass a value on or invert it), and that
XOR breaks if all its pixels are frozen at TRUE, and also at FALSE. Among solved grids, fewer pixels, fewer rules and signals running from left to right score better.

**How often it works.** Attempts either solve early or stall, so the search restarts with a new seed after
120,000 evaluations. On 3 cores a run usually takes one to two minutes.

| | attempts solved | seconds per attempt (one core) |
|---|---|---|
| default: 16x16, 2 hidden neurons | 6 of 32 | 16 |
| `--grid-size 20 --min-hidden 3` | 1 of 8 | 19 |

All of these solutions were confirmed by `NeuralXORAutomaton`, the default ones with at most 43 rules and
10 steps. `python evolve.py --help` lists the options; `--workers 1 --seed N` reproduces attempt `N`.

| | |
|---|---|
| `evolve.py` | command line, run folder (`best.json` holds grid and rules), viewer output |
| `backend/neural/engine.py` | compiled simulator, limits, fitness, mutations, quality-diversity search |
| `backend/neural/solution.py` | runs a grid and rules in `NeuralXORAutomaton`, records local updates, checks |
| `backend/neural/search.py` | parallel attempts with restarts |
| `tests/` | `python -m pytest tests` |

## REINFORCE trainer

`train.py` is the earlier approach: generator networks trained with policy gradients and shaped rewards.
