# CA teleological evolution

Can we evolve a spatial initial condition (a grid of pixels) and local update rules on a fixed vocabulary
so that the cellular automaton solves XOR spatially? The same grid and rules run on the four input cases in
parallel, as a 2x2 set of grids. "Neural" is an analogy: the grids resemble small feed-forward nets.

## How a grid computes

1. Each grid starts with exactly two truth values, A and B, near the upper edge.
2. Each of them turns into one intermediate particle. There are four particle types.
3. Particles move along the axon (`SYNAPSE`) pixels, one pixel per step, and nowhere else.
4. Next to a hidden neuron a particle can change its type, wait, or merge with the other particle.
5. The particle that reaches the output pixel turns it into TRUE or FALSE. A case is right if that value is
   A xor B and nothing else is left.

Truth values and particles are never copied: no rule leaves more of them than it found.

![An evolved solution running on the four input cases](docs/images/xor-particles.gif)

An evolved solution (`--seed 211`): inputs at the top, axons green, hidden neurons purple, output yellow. The
white, orange and cyan pixels on the axons are particles; pixels updated in a step have a white frame.

## Evolving grid and rules

```bash
pip install -r requirements-evolve.txt -r requirements-viewer.txt
python evolve.py                         # first start compiles the simulator (about a minute)
uvicorn viewer_server:app --port 8765    # second terminal, then open http://127.0.0.1:8765
```

**Viewer.** It shows every pixel of the four grids, and above each grid how many truth values and particles
it holds. At each time step, pixels that were just updated have a white frame, and the list on the right
holds every local update: the rule and the 3x3 window before and after. *Data source: History* steps through
how the grid evolved. *Also show as a network* draws the same grid as a graph.

![The viewer at step 12](docs/images/viewer.png)

**What evolves**, starting from random grids and an empty rule list:

- the initial grid: axon pixels, hidden neurons (place, number and type) and the place of the output pixel
- an ordered list of rules: which particle a truth value becomes, how each type moves (including which way it
  turns at a fork), what happens at which type of hidden neuron, and what each type means at the output

**What is prescribed** (`engine.py`):

- The six kinds of rules behind the steps above. Evolution chooses and orders them and fills in the types.
- An axon pixel that a particle has just left is `SYNAPSE_RECOVERING` for one step, so particles do not turn
  back.
- An `INPUT_NEURON` pixel sits above each input. Without it the answer at the output would be
  indistinguishable from an input and leave again as a particle.
- The places of the two inputs, the shape of a hidden neuron, axons one pixel wide, output in the lower quarter.

XOR itself is not prescribed, but it is not hard to express either: the evolved merge rules are a small table
from two particle types to one.

**What runs them.** `NeuralXORAutomaton` with `AtomicRuleSet`: all rules see the grid as it was at the start
of the step, and an update happens as a whole or not at all. The search uses a compiled copy that the tests
compare with it pixel by pixel. Every reported solution is run again in `NeuralXORAutomaton`, where
`solution.py` checks each rule and each frame: at most two truth values per grid, no particle off the axon,
nothing multiplies.

**Fitness.** Correct cases, with small rewards for particles that meet and that reach the output. For 4/4
grids a bonus per hidden neuron without which XOR breaks, up to `--min-hidden`. Then fewer pixels, rules and
steps.

**How often it works** (18 attempts each, one core; failed attempts restart with a new seed)

| | attempts that succeed | seconds per attempt |
|---|---|---|
| default: XOR depends on 2 hidden neurons | 11 | 33 |
| `--min-hidden 3 --attempt-evals 240000` | 3 | 55 |

Most of the other attempts also solve XOR, but with fewer necessary hidden neurons than asked for.
`python evolve.py --help` lists the options; `--workers 1 --seed N` reproduces attempt `N`.

| | |
|---|---|
| `evolve.py` | command line, run folder (`best.json` holds grid and rules), viewer output |
| `backend/neural/engine.py` | compiled simulator, limits, fitness, mutations, quality-diversity search |
| `backend/neural/solution.py` | runs a grid and rules in `NeuralXORAutomaton`, records local updates, checks |
| `backend/neural/search.py` | parallel attempts with restarts |
| `tests/` | `python -m pytest tests` |

## REINFORCE trainer

`train.py` is the earlier approach: generator networks trained with policy gradients and shaped rewards.
