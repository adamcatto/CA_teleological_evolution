# CA teleological evolution

Can we evolve a spatial initial condition (a grid of pixels) and local update rules on a fixed vocabulary
so that the cellular automaton solves XOR spatially? The same grid and rules run on the four input cases in
parallel, as a 2x2 set of grids. "Neural" is an analogy: the grids resemble small feed-forward nets.

The website in `docs/` shows it running; the paper draft is in `paper/`.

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
| `evolve.py` | command line; `best.json` in the run folder holds grid and rules |
| `backend/neural/engine.py` | compiled simulator, limits, fitness, mutations, quality-diversity search |
| `backend/neural/solution.py` | runs a grid and rules in `NeuralXORAutomaton`, records local updates, checks |
| `backend/neural/search.py` | parallel attempts with restarts |
| `backend/neural/run_log.py` | run folder: metrics, viewer episodes, `best.json` |
| `learn.py`, `backend/neural/rl.py` | the same by reinforcement learning, see below |
| `perceptron.py`, `backend/neural/perceptron.py`, `perceptron_solution.py`, `ppo.py` | a multilayer perceptron, see below |
| `tests/` | `python -m pytest tests` |

## Learning grid and rules from nothing

`learn.py` finds the same kind of solution with reinforcement learning instead of evolution. It starts from an
untrained network, a grid that is blank except for the two inputs, and no rules. In the end nearly every
episode the network plays solves XOR.

```bash
pip install -r requirements-evolve.txt
python learn.py                          # about 40 s on 4 cores, after about a minute of compiling
```

The run folder and the viewer work as for `evolve.py`; the viewer shows one ordinary episode per update.

![Learning curve and the grids drawn along the way](docs/images/learning.png)

**An episode is a game** (`backend/neural/rl.py`):

1. *Growth.* A pen leaves input A and paints one axon pixel per move. It can put a hidden neuron beside itself
   and turns its last pixel into the output. A second pen leaves input B until it touches the first axon.
2. *Laws.* The four input cases run. When a truth value or particle gets into a situation without a law, the
   network decides what happens there. That is a rule from then on, in all four cases.
3. *Outcome.* The reward is the fraction of the four cases that end with the right answer. There is no reward
   for particles that meet, for hidden neurons, for short axons or for anything else about the grid.

One small network makes all decisions and estimates the reward to come. It is trained with PPO.

![The solution learned with the default seed](docs/images/learned-xor.gif)

**What is still prescribed.** These are the rules of the game, as the moves of chess are for AlphaZero:

- The physics is that of `evolve.py`: the same kinds of rules, input places, hidden neuron shape, thin axons and
  output in the lower quarter. The order of the rules is fixed: read out, merge, react or wait, move.
- Axons are drawn as connected lines from the inputs, not as scattered pixels. Hidden neurons (at most 4) are
  always placed beside an axon.
- The network is asked for a law only in situations that occur.
- PPO has the usual small bonus for staying random (`--entropy`).

Unlike AlphaZero there is no tree search.

**How often it works** (one core per run, at most 600,000 episodes)

| grid | runs that succeed | episodes | seconds |
|---|---|---|---|
| 16x16 | 7 of 7 | 123,000 to 143,000 | 23 to 29 |
| 24x24 (default) | 20 of 20 | 152,000 to 176,000 | 50 to 85 |
| 32x32 | 4 of 4 | 197,000 to 266,000 | 84 to 98 |

Success means that 95% of the sampled episodes solve XOR, and that the network's most probable choices give a
grid and rules that `NeuralXORAutomaton` confirms.

- Without learning, 4.0 million episodes of untrained networks (24x24) contain no solution. About 1 in 1,400 gets at least one
  case right, and that is what learning starts from.
- `--reward win` pays only if all four cases are right. That never happened in 6 runs of 1 million episodes (24x24), so
  there was nothing to learn from. Credit for single cases is what gets it started.
- Solutions usually need only one hidden neuron, where the two particles merge; others are often drawn without
  being used, as nothing speaks for or against them. XOR depended on two hidden
  neurons in 3 of the 20 runs at 24x24, while `evolve.py` selects for that.

## A spatial multilayer perceptron

In the two systems above a single neuron can do all the work, because a merge rule is a small table from two
particles to one. `perceptron.py` asks for what a single layer cannot do: neurons that only add up and compare with
a threshold, so that XOR needs a hidden layer. You specify the end: how many neurons there are, what they look
like, and that the output is A xor B. An untrained network has to find the beginning (a grid) and the laws.

```bash
pip install -r requirements-evolve.txt
python perceptron.py                     # 4 hidden neurons and an output neuron; a few minutes on 4 cores
```

![A learned perceptron running on the four input cases](docs/images/perceptron.gif)

The learned solution of seed 0. Inputs at the top, axons green, neurons red with a dark nucleus, output yellow.
Orange pixels are inhibiting synapses, light green ones exciting synapses. White is an excited particle, cyan a
quiet one.

**Physics** (`next_state` in `backend/neural/perceptron.py`). Every pixel takes its next state from its own 3x3
window, all at the same time.

- The two truth values turn into particles, excited or quiet. Particles move along axons and nowhere else.
- Where an axon forks, each branch gets one copy. Particles multiply in no other way, and truth values never do:
  two at the start, one at the end.
- A neuron is a 3x3 body around a nucleus. It holds what arrives at its synapses until none of them is waiting.
  Then it fires: excited if at least *threshold* exciting synapses hold an excited particle and no inhibiting one
  does, otherwise quiet. This is a McCulloch-Pitts unit, and one of them cannot compute XOR.

**The game.** On a blank grid the network places the neurons, then grows an axon from each input and each neuron,
pixel by pixel, with branches. Where an axon touches a neuron it makes a synapse, exciting or inhibiting. Last come
the laws: which particle TRUE and FALSE become, the threshold of each type of neuron, and how the output is read.

**What is specified:** the number of neurons (`--hidden`) and their shape, the physics above, the input places, the
output pixel in the lower quarter, and that inputs do not connect to the output neuron directly. **What is learned:**
where neurons sit, how axons run and branch, what connects to what, the sign of each synapse, and the laws.

**Reward:** 20% for neurons that have an input and an output, 50% for hidden neurons that tell different things, 30%
for right answers. Two right cases earn nothing, as a constant answer gets them. A quarter counts for three, which is
the most a single layer can do. The network also learns again from its best past episodes (`Memory`), because the
first XOR is a rare event.

![Share of episodes with three and four right cases](docs/images/perceptron-learning.png)

Seed 0. Three right cases is the ceiling for AND, OR and their relatives; XOR takes off after the first success.

![Four learned grids](docs/images/perceptron-grids.png)

**How often it works** (24x24, 4 hidden neurons, one core per attempt, at most 200,000 episodes): 4 of 12 attempts,
after 98,000 to 165,000 episodes and 2 to 3 minutes. The others settle on three right cases. `perceptron.py` runs four attempts at a
time and goes on until one succeeds. Success means that 80% of the sampled episodes solve XOR with every neuron
connected, and that the most probable choices do so in `NeuralXORAutomaton`, from explicit 3x3 rules.

In all four solutions XOR depends on each of the five neurons: it breaks if one of them always sends the same.
One part of the net tells "A and B", another "A or B" (or their opposites), and the output neuron combines them. The nets are
feed-forward, but not in strict layers: hidden neurons also feed other hidden neurons.

**How finely tuned are beginnings and laws?** (`paper/analysis/perceptron_tuning.py`)

- Chance: 0 of 1,003,520 episodes of untrained networks solve XOR, 181 get three cases right, and 0.6% connect
  every neuron.
- Laws: on a learned grid, 2 of the 144 combinations of laws give XOR, in each of the four solutions.
- Beginnings: XOR survives erasing one pixel in 110 of 435 cases, and painting one extra axon pixel next to the
  tissue in 773 of 789.

## REINFORCE trainer

`train.py` is the earlier approach: generator networks trained with policy gradients and shaped rewards.
