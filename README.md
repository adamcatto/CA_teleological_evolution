# CA teleological evolution

Can we evolve a spatial initial condition (a grid of pixels) and local update rules on a fixed vocabulary
so that the cellular automaton solves XOR spatially? The same grid and rules run on the four input cases in
parallel, as a 2x2 set of grids. "Neural" is an analogy: the grids resemble small feed-forward nets.

**Website:** https://adamcatto.github.io/CA_teleological_evolution/ shows it running in the browser (GitHub Pages, from
`docs/`). The paper is
[`paper/focused_paper/paper.pdf`](paper/focused_paper/paper.pdf); the
[initial expanded paper draft](paper/paper.pdf) covers every method.
[Every approach, side by side](#every-approach-side-by-side) lists the network, actions, rewards, vocabulary and hardcoded parts of
each version.

## Contents

- [A network paints the whole beginning](#a-network-paints-the-whole-beginning)
- [How a grid computes](#how-a-grid-computes)
- [Evolving grid and rules](#evolving-grid-and-rules)
- [Learning grid and rules from nothing](#learning-grid-and-rules-from-nothing)
- [A spatial multilayer perceptron](#a-spatial-multilayer-perceptron)
- [Every approach, side by side](#every-approach-side-by-side)
- [Neural/synaptic plasticity](#neuralsynaptic-plasticity)
- [REINFORCE trainer](#reinforce-trainer)

Each method in detail, on the website, with its results, pictures and animations:

1. [REINFORCE](https://adamcatto.github.io/CA_teleological_evolution/method/reinforce/)
2. [Evolved circuits](https://adamcatto.github.io/CA_teleological_evolution/method/circuits/)
3. [Evolved pixels and 3x3 rules](https://adamcatto.github.io/CA_teleological_evolution/method/pixels/)
4. [Evolved particles](https://adamcatto.github.io/CA_teleological_evolution/method/particles/)
5. [RL from a blank grid](https://adamcatto.github.io/CA_teleological_evolution/method/blank-grid/)
6. [RL perceptron](https://adamcatto.github.io/CA_teleological_evolution/method/perceptron/)
7. [RL that paints every pixel](https://adamcatto.github.io/CA_teleological_evolution/method/painter/)
8. [RL that paints every pixel, with GRPO](https://adamcatto.github.io/CA_teleological_evolution/method/painter-grpo/)

Each page defines its states, laws, actions and reward formally, and draws the network and what is hardcoded. The notation is on the
page [Definitions](https://adamcatto.github.io/CA_teleological_evolution/method/), and the
[sitemap](https://adamcatto.github.io/CA_teleological_evolution/sitemap/) lists every page and section.

## A network paints the whole beginning

The newest version, and the one closest to "from nothing". The grid is blank except for three fixed pixels: the two inputs
and the output. An untrained network paints everything else, pixel by pixel, and then chooses the laws. The same grid and
laws run on all four input cases.

![First row: the first four grids of an untrained network. Second row: grids of trained networks](docs/images/painter-steps.png)

First row: the first four grids that an untrained network paints (a step is one grid). Second row: four grids
of the network after training (seed 41). Inputs blue, output yellow, axons dark green, neurons red with a dark nucleus. Light green
pixels on a neuron are exciting synapses, orange ones inhibiting, and pink is where its axon leaves.

![A painted grid running on the four input cases](docs/images/painter.gif)

Seed 41 at work. White is an excited particle, cyan a quiet one. One neuron tells "A or B", the next two "A and not B" and
"B and not A", and the last one fires if either of these does. Nobody assigned these roles, but the rewards asked for two
neurons that can be joined into XOR.

```bash
pip install -r requirements-evolve.txt
python paint.py --seed 41                # about 40 minutes on one core; saves every grid that is painted on the way
```

**How it paints.** The network has a pen and 300 moves. In each move it paints the pixel under the pen with any of ten
kinds of pixel, or leaves it, and then moves the pen to a neighbouring pixel or makes it jump. No neuron is ever stamped
and no axon is routed for it. The laws come last: which particle TRUE and FALSE become, the threshold of each type of
neuron, and how the output is read.

**What is still given:**

- The physics of the [spatial perceptron](#a-spatial-multilayer-perceptron): what a nucleus, a synapse or an axon does to
  the pixels next to it. A nucleus with a ring works as a neuron wherever it was painted.
- The rewards, and they contain much of the design. After each pixel the network is paid for getting closer to: up to six
  neurons with a complete ring and some distance between them, thin axons, neurons that hear two signals they can combine,
  two neurons from which XOR can be made, a third that hears both, and the right answer at the output. While the laws are
  open, the score assumes the best ones for the grid. The full list is `Rewards` in `backend/neural/painter.py`.
- What the network sees: the pixels around the pen, where the nuclei are, and the way to the nearest synapse that still
  waits for a signal.

**How often it works.** We ran four seeds (40 to 43) for at most 256,000 grids each, and one of them succeeded: seed 41, after
136,000 grids. Of 1,000 grids that its network then paints, 968 solve XOR according to their wiring. We ran 100 of these in
`NeuralXORAutomaton`, and all get the four cases right; in 4 a particle is left over afterwards. The other three runs got
stuck one step before XOR, with at most three of four cases right. Sixteen runs with earlier versions of the rewards did not
succeed either; what held them up is described in the [paper](paper/focused_paper/paper.pdf).

The rewards read the wiring off the grid, which is fast. Finished solutions also run in `NeuralXORAutomaton` with explicit
3x3 rules (`painter_solution.py`).

![Learning curves](docs/images/painter-learning.png)

## How a grid computes

Formally, a beginning is a pair $(g, L)$: a grid $g: \{0,\dots,n-1\}^2 \to \Sigma$ that puts one token of a fixed vocabulary $\Sigma$ at
every place, and a list of laws $L$. A law is a pair of 3x3 windows $(p, q)$, what must be there and what will be there. The laws
define one time step $x_{t+1} = F_L(x_t)$. The end is fixed: for all four $(A,B)$, the output pixel must hold $A \oplus B$. The beginning
is what has to be found.

This and the next two sections are about the first, simpler system.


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
| `paint.py`, `backend/neural/painter.py`, `painter_net.py`, `painter_solution.py` | the network that paints the whole grid, see above |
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
python perceptron.py --layers 2,2        # strict layers; a few minutes on 4 cores
python perceptron.py                     # relaxed: hidden neurons may also feed each other
```

**Strict layers.** Inputs feed two neurons, these feed two more, and these feed the output neuron. Nothing skips a
layer or stays within one.

![First row: the first four episodes of the untrained network. Second row: four learned grids with strict layers](docs/images/perceptron-strict-steps.png)

First row: the first four episodes, played by the untrained network (a step is one episode). Second row: the grids of
the first four runs that solved XOR (seeds 0 to 3). Inputs blue, axons green, neurons red with a dark nucleus, output
yellow. Light green pixels on a neuron are exciting synapses, orange ones inhibiting, pink is where its axon leaves.

![A learned perceptron with strict layers running on the four input cases](docs/images/perceptron-strict.gif)

Seed 0 at work. White is an excited particle, cyan a quiet one. The first layer passes on "not A" and "not B", the
second tells "B and not A" and "A and not B", and the output neuron fires if either does.

**Relaxed.** Four hidden neurons that may feed each other in any order. The first four seeds that solved it are 0, 5, 9
and 11:

![First row: the first four episodes of the untrained network. Second row: four learned grids without strict layers](docs/images/perceptron-steps.png)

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

**What is specified:** the number of neurons (`--hidden` or `--layers`) and their shape, the physics above, the input
places, the output pixel in the lower quarter, and that inputs do not connect to the output neuron directly. With
`--layers`, also which neurons may connect. **What is learned:** where neurons sit, how axons run and branch, what
connects to what within those limits, the sign of each synapse, and the laws.

Strict layers are 2 + 2 and not one layer of four, because a body has room for at most three synapses beside its own
axon, so the output neuron cannot hear four.

**Reward** for neurons that have an input and an output, for hidden neurons that tell different things, and for
right answers: 20, 50 and 30% in the relaxed version, 50, 30 and 20% with strict layers. Two right cases earn nothing,
as a constant answer gets them, and three earn a small part. The network also learns again from its best past episodes
(`Memory`), because the first XOR is a rare event.

![Share of episodes with three and four right cases](docs/images/perceptron-learning.png)

Relaxed version, seed 0. Three right cases is the ceiling for AND, OR and their relatives; XOR takes off after the first
success.

**How often it works** (24x24, one core per attempt, at most 200,000 episodes, seeds 1000 to 1019, which were not used to
choose the settings; `paper/analysis/perceptron_runs.py`)

| | attempts that succeed | episodes |
|---|---|---|
| strict layers, `--layers 2,2` | 20 of 20 | 72,000 to 127,000 |
| relaxed (default) | 14 of 20 | 94,000 to 201,000 |
| relaxed, with the reward of the strict version | 9 of 20 | 78,000 to 201,000 |

`perceptron.py` runs four attempts at a time and goes on until one succeeds. Success means that 80% of the sampled
episodes solve XOR with every neuron connected, and that the most probable choices do so in `NeuralXORAutomaton`, from
explicit 3x3 rules.

With strict layers all 20 nets work the same way: the first layer passes on A and B or their negations, the second
tells "A and not B" and "B and not A", and the output neuron fires if either does. The relaxed nets are more varied, for
example "A or B" vetoed by "A and B". In 42 of the 43 solutions XOR depends on each of the five neurons: it breaks if
one of them always sends the same.

**How finely tuned are beginnings and laws?** (`paper/analysis/perceptron_tuning.py`, all 43 solutions)

- Chance: untrained networks never solve XOR in 1,024,000 episodes of each version.
- Laws: on each learned grid exactly 2 of the 48 to 432 combinations of laws give XOR, and these two differ only in
  which particle is called TRUE.
- Beginnings: XOR survives erasing one pixel in 1,174 of 4,650 cases, and painting one extra axon pixel next to the
  tissue in 7,889 of 8,175.

## Every approach, side by side

Eight approaches, in the order we tried them. For each: who makes the choices, what it can choose, what it is rewarded
for, which kinds of pixel exist, and what we fixed by hand. In all of them the same grid and rules run on the four
input cases, and we chose the goal, XOR.

| | who chooses | result |
|---|---|---|
| 1. [REINFORCE](https://adamcatto.github.io/CA_teleological_evolution/method/reinforce/) (`train.py`) | two generator networks, REINFORCE | no solution |
| 2. [Evolved circuits](https://adamcatto.github.io/CA_teleological_evolution/method/circuits/) ([`1472aa7`](https://github.com/adamcatto/CA_teleological_evolution/tree/1472aa7)) | evolutionary search, no network | 34 of 44 attempts |
| 3. [Evolved pixels and 3x3 rules](https://adamcatto.github.io/CA_teleological_evolution/method/pixels/) ([`8a0c07c`](https://github.com/adamcatto/CA_teleological_evolution/tree/8a0c07c)) | evolutionary search, no network | 6 of 32 attempts |
| 4. [Evolved particles](https://adamcatto.github.io/CA_teleological_evolution/method/particles/) (`evolve.py`) | evolutionary search, no network | 37 of 64 attempts |
| 5. [RL from a blank grid](https://adamcatto.github.io/CA_teleological_evolution/method/blank-grid/) (`learn.py`) | policy network, PPO | 64 of 64 runs |
| 6. [RL perceptron](https://adamcatto.github.io/CA_teleological_evolution/method/perceptron/) (`perceptron.py`) | policy network, PPO | strict layers 20 of 20 runs, relaxed 14 of 20 |
| 7. [RL that paints every pixel](https://adamcatto.github.io/CA_teleological_evolution/method/painter/) (`paint.py`) | policy network, PPO | 1 of 4 runs |
| 8. [RL that paints every pixel, with GRPO](https://adamcatto.github.io/CA_teleological_evolution/method/painter-grpo/) (`paint.py --algorithm`) | policy network, GRPO | 0 of 8 runs |

The rates are not a ranking: the physics, the definition of success and the amount of help differ. Approaches 2 and 3 are
no longer in the code; the links lead to the commits that hold them.

### 1. REINFORCE

- **Actor.** Two networks that take no input; each turns a learned vector into probabilities. A convolutional decoder
  produces the grid, and a transformer (2 layers, 4 heads, width 128) produces the rules. Trained with REINFORCE and a
  running-average baseline, one episode per update. The default run trains only the grid, without rules;
  `default_session.json` trains both.
- **Action space.** Everything at once, in a single shot: one of 13 tokens for each of the 16x16 pixels, and 64 rules,
  each a 3x3 pattern before and a 3x3 pattern after (18 tokens per rule).
- **Reward.** A sum of many terms. **Looks:** a weighted score of what the layout should look like (one output, inputs
  near the truth values, neuron sizes, synapses beside neurons and so on), minus large penalties for too many or too
  few of some pixels. **Function:** at each step up to 5 for truth values at the output, where a wrong one counts
  half, and 10 when all four cases turn right in the same step. Small extras for signals that move to the right and
  for layouts that change little between episodes.
- **Vocabulary.** 13 tokens: `IGNORE`, `EMPTY`, `TRUE`, `FALSE`, `INTERMEDIATE_TRUTH_VALUE`, `INPUT_NEURON`,
  `HIDDEN_NEURON_1` to `4` (only the first may appear in the grid by default), `SYNAPSE`, `OUTPUT_NEURON`,
  `VERTICAL_BOUNDARY`. `IGNORE` is an ordinary token here, not a wildcard.
- **Hardcoded.** The two truth values, in neighbouring pixels; 16 time steps; a bias towards empty pixels at the
  start; a seven-stage curriculum that says which tokens are allowed and which looks are rewarded. Rules that create a
  truth value or an output from nothing are removed.

### 2. Evolved circuits

- **Actor.** No neural network. An evolutionary search mutates circuits and keeps the best of each kind in an archive,
  sorted by what their hidden neurons compute and how many cases are right.
- **Action space.** Mutations: add, move, retype or remove a hidden neuron (at most 4); add, remove or re-route a
  connection (at most 14); add, change, reorder or delete a rule (at most 20).
- **Reward.** Right cases / 4, plus 0.3 x the share of tissue that signals reach, plus 0.25 for each hidden neuron
  that XOR depends on (at most two count, and only once all four cases are right). Small costs for wiring, rules, idle
  neurons and connections that could not be drawn.
- **Vocabulary.** 11 of the tokens above, without `INTERMEDIATE_TRUTH_VALUE` and `VERTICAL_BOUNDARY`. `IGNORE` is now
  a wildcard. Signals are the tokens `TRUE` and `FALSE` themselves.
- **Hardcoded.** A router that draws each axon as a shortest path; 3x3 neurons that fire as one unit, once, after all
  inputs have arrived; axons that only hear their own neuron; synapses that only copy; every neuron type a threshold
  unit; inputs in the left half, output in the right third. Because neurons fired as units, this was not a true pixel
  automaton.

### 3. Evolved pixels and 3x3 rules

- **Actor.** No neural network. The same kind of evolutionary search, now on the 16x16 grid itself and a list of
  rules.
- **Action space.** Mutations: paint or erase a synapse pixel, draw or erase a wire, add, move, recolour or erase a
  block of neuron pixels, move input pixels; add, change, reorder or delete a rule (at most 32, each with all its
  rotations and reflections).
- **Reward.** Right cases / 4, plus 0.3 x the share of tissue that signals reach, plus 0.3 once any wire or output
  pixel holds XOR, plus 0.25 for each hidden neuron that is needed and combines signals (at most two). Small costs for
  unneeded neurons, pixels, rules and signals that run backwards.
- **Vocabulary.** The same 11 tokens as in 2. A pixel that receives a truth value keeps it, so `TRUE` and `FALSE`
  spread over the tissue.
- **Hardcoded.** The two truth values, in neighbouring pixels with input pixels around them; hidden neurons as solid
  blocks of at least 3x3 that do not touch; one output pixel in the right quarter. A rule changes one pixel; inputs
  and synapses may only copy; hidden and output pixels must act as threshold functions.

### 4. Evolved particles

- **Actor.** No neural network. An evolutionary search with an archive sorted by the answers a grid gives, how often
  its particles meet, and how many neurons it has.
- **Action space.** Mutations: draw, erase, re-route or shift axon pixels, move the output, add, move, retype or erase
  a hidden neuron; add, delete, reorder or change a rule (at most 24). A rule is one of six kinds: leave the input,
  move, change type, merge, wait, read out.
- **Reward.** Right cases / 4. For each case small amounts (up to 0.06 each) for particles that approach each other
  and merge, and that approach and reach the output. Once all four cases are right, 0.25 for each hidden neuron that
  XOR depends on (at most two), minus 0.05 for each other one. Small costs for pixels, rules and steps.
- **Vocabulary.** 17 tokens: those of 1 without `INTERMEDIATE_TRUTH_VALUE`, plus `PARTICLE_1` to `4` and
  `SYNAPSE_RECOVERING`, an axon pixel that a particle has just left. All four types of hidden neuron are used.
- **Hardcoded.** The six kinds of rule, none of which can copy anything; the places of the two inputs, with a marker
  pixel above each; the shape of a hidden neuron (4x4 without corners); axons one pixel wide, drawn as shortest paths;
  output in the lower quarter; used axon pixels recover for one step.

### 5. RL from a blank grid

- **Actor.** One small network: 387 on/off inputs, one hidden layer of 64 units, 57 outputs for choices and one that
  estimates the reward (28,602 weights). It sees the 5x5 pixels around its pen and the pen's place, or the situation
  and the laws so far. Trained with PPO.
- **Action space.** One choice at a time. **Pen:** move to one of 8 neighbours, put a hidden neuron on one of 8 sides
  (then pick one of 4 types), or make this pixel the output. **Laws**, asked for only when a situation comes up: which
  particle a truth value becomes, what happens at the output, when two particles meet and beside a neuron, whether to
  move on, and which way to turn at a fork.
- **Reward.** Right cases / 4, given once at the end. Nothing else is rewarded, apart from PPO's usual small bonus for
  staying random.
- **Vocabulary.** The same 17 tokens as in 4.
- **Hardcoded.** The physics and limits of 4. The pen starts at each input in turn, so axons are always connected
  lines; hidden neurons (at most 4) come ready-made and always beside an axon; the order of the rules is fixed.

### 6. RL perceptron

- **Actor.** One small network: 469 on/off inputs, one hidden layer of 64 units, 74 outputs for choices and one that
  estimates the reward (34,955 weights). It sees the pixels around the growing tip, where the neurons are, what is
  connected so far, and the laws. Trained with PPO, and again on some of its 128 best episodes.
- **Action space.** One choice at a time. **Neurons:** row, column and one of 3 types for each. **Axons:** the side
  they leave from, then a move to one of 8 neighbours, a branch, or the output; at each contact, exciting or
  inhibiting. **Laws:** which particle TRUE and FALSE become, a threshold of 0, 1 or 2 for each neuron type, and how
  the output is read.
- **Reward.** Three parts, given once at the end: neurons that have an input and an output, hidden neurons that tell
  different things, and right answers. The weights are 0.5, 0.3 and 0.2 with strict layers and 0.2, 0.5 and 0.3 in the
  relaxed version. For right answers, four cases count 1 (half if a neuron is unconnected), three count 0.1 (strict)
  or 0.25 (relaxed), two or fewer count 0.
- **Vocabulary.** 26 tokens. New are `NUCLEUS`, `EXCITING`, `INHIBITING` and `HILLOCK`, each in three states: empty,
  holding an excited particle, holding a quiet one. Only two particles (excited, quiet) and three neuron types remain.
- **Hardcoded.** Exactly four hidden neurons and one output neuron, stamped as ready-made 3x3 bodies at least 6 pixels
  apart; neurons that wait for all inputs and fire on a threshold; copying only where an axon forks; at most 4
  branches, and those that lead nowhere are removed; no direct link from an input to the output neuron; the input
  places; output in the lower quarter. With strict layers, also which layer may connect to which.

**Other goals and fewer hints** (strict layers). With only the truth table changed, the same learner reached all ten goals that
depend on both inputs. With one or both hints in the reward taken out (neurons are connected, neurons tell different things),
none of nine runs solved XOR in 200,000 episodes. Details are on the
[page](https://adamcatto.github.io/CA_teleological_evolution/method/perceptron/#handover).

### 7. RL that paints every pixel

- **Actor.** One network: 1,404 on/off inputs, one hidden layer of 64 units plus direct links from inputs to outputs,
  86 outputs for choices and one that estimates the reward (217,636 weights). It sees the 5x5 pixels around its pen
  and the signals they carry, where the nuclei are, the direction of the nearest synapse that still waits and of the
  output, and its progress. When it chooses the laws, it sees how the neurons are wired. Trained with PPO.
- **Action space.** One choice at a time, for 300 moves of a pen. **Paint** the pixel under the pen with one of 10
  kinds of pixel, or leave it. **Move** to one of 8 neighbours, stay, or jump to any row and column. **Laws:** the same seven as in 6, after the last move.
- **Reward.** After each painted pixel, the change in a score. The score adds up **shape** (complete neurons, set
  apart, thin axons), **wiring** (neurons that hear two signals they can combine and have an axon), **function** (two neurons
  that combine A and B in ways that XOR can be made from, a third that hears both, a neuron that computes XOR) and
  **the answer** at the output (1 for three right cases, 20 for four). Until the laws are chosen, the score assumes the best ones. All weights are in `Rewards` in
  `backend/neural/painter.py`.
- **Vocabulary.** The 26 tokens of 6. The pen has ten: `EMPTY`, three types of neuron body, `NUCLEUS`, `EXCITING`,
  `INHIBITING`, `HILLOCK`, `SYNAPSE` (axon) and the input marker.
- **Hardcoded.** Three pixels: the two inputs and the output. Also the physics of 6 and the size of the grid (24x24).
  No neuron or axon is ever drawn for the network, but the rewards describe much of the design, including how many neurons are paid for (up to six).

**Result.** One of four runs solved XOR (seed 41), within 256,000 grids each. Sixteen runs with earlier rewards did not.

### 8. RL that paints every pixel, with GRPO

- **Actor.** The network of 7. Trained with GRPO (group relative policy optimisation) in place of PPO: each batch consists of 8
  groups of 32 grids, and a decision counts as good if its grid does better than the average of its group. The network's estimate
  of the reward is not used. `grpo` gives one score to a whole grid, as published. `grpo-steps` gives one to each move.
- **Action space.** That of 7.
- **Reward.** That of 7. A second set of experiments keeps PPO and adds one of two penalties that are meant to make the initial
  grid change more smoothly from trial to trial. The **KL penalty** (`--kl`) charges for moving away from a slow average of earlier
  policies. The **structural penalty** (`--structure`) charges for each pixel in which a grid differs from the grids of the last
  batch, less if the structure has only moved by a pixel.
- **Vocabulary.** That of 7.
- **Hardcoded.** As in 7.

```bash
python paint.py --seed 41 --algorithm grpo         # one score per grid
python paint.py --seed 41 --algorithm grpo-steps   # one score per move
python paint.py --seed 41 --algorithm ppo-total    # PPO with one score per grid, for comparison
python paint.py --seed 41 --kl 0.1                 # PPO with the KL penalty
python paint.py --seed 41 --structure 0.1          # PPO with the structural penalty
```

**Result.** Four runs each (seeds 40 to 43, at most 256,000 grids). None beats the PPO of 7, which solved XOR in one of four.

| | solved XOR | three right cases | score at the end | changed pixels per trial, early | SSIM, early |
|---|---|---|---|---|---|
| PPO, one score per move (7) | 1 of 4 | 3 of 4 | 121 | 96 | 0.32 |
| GRPO, one score per move | 0 of 4 | 3 of 4 | 78 | 125 | 0.11 |
| PPO, one score per grid | 0 of 4 | 0 of 4 | 7 | 128 | 0.06 |
| GRPO, one score per grid | 0 of 4 | 0 of 4 | 4 | 115 | 0.07 |
| PPO, KL penalty 0.03 | 0 of 4 | 4 of 4 | 95 | 104 | 0.32 |
| PPO, KL penalty 0.1 | 0 of 4 | 4 of 4 | 82 | 108 | 0.29 |
| PPO, structural penalty 0.03 | 0 of 4 | 2 of 4 | 95 | 78 | 0.43 |
| PPO, structural penalty 0.1 | 0 of 4 | 0 of 4 | 55 | 36 | 0.61 |

- **The credit matters more than the algorithm.** With one score per grid neither GRPO nor PPO learns to paint working neurons.
  With one score per move GRPO does, but it is slower than PPO and stops earlier.
- **The structural penalty makes the initial grids smoother**, and the stronger it is, the earlier the network settles on a layout
  that is not good enough. One of its runs painted 93 grids that solve XOR, as "A or B, and not both".
- **The KL penalty slows the learning but does not reduce the flicker**, most of which is chance.

Changed pixels are out of 576, for two successive grids of the same batch. SSIM is the structural similarity of their maps of
neurons and axons: 1 for equal grids, about 0 for unrelated ones. Early means the first 500 batches. The page has the other
measures, the learning curves and a comparison of all methods.

[![Initial grids of four runs side by side: no penalty, KL penalty, light and strong structural penalty](docs/plasticity/painter-penalties.jpg)](docs/plasticity/painter-penalties.mp4)

Seed 40 without a penalty, with the KL penalty 0.1, and with the structural penalty 0.03 and 0.1 (click for the video). More
videos: [structural penalty 0.1](docs/plasticity/painter-structure.mp4), [structural penalty 0.03](docs/plasticity/painter-smooth.mp4),
[PPO and GRPO](docs/plasticity/painter-grpo.mp4).

## Neural/synaptic plasticity

The animations further up show what happens *within* one trial: a grid is given, and particles run through it until nothing
changes any more. The videos here show what happens *across* trials. Every frame is the beginning of another trial, an
initial grid before anything has moved.

**Why look at this.** In a brain, activity runs along connections within fractions of a second, while the connections
themselves change slowly with experience. That slow change is called synaptic plasticity. Our methods have the same two time
scales. Within a trial the wiring is fixed and only signals move. From trial to trial the wiring changes, because how earlier
trials ended shapes which grid is tried next. This is also where the question of the project becomes visible: the end is
fixed, and we can watch the beginnings being drawn towards it.

It is an analogy. No grid rewires itself, and no pixel knows about earlier trials. The memory is outside the grid: in evolution
it is the archive of grids that are mutated further, in reinforcement learning the weights of the network that draws the
next grid.

**What you see.** For each method we took one run that solves XOR and recorded every initial grid it tried.

- *Left:* the initial grid of one trial, and how many of the four cases it gets right. The rules change from trial to
  trial too, so the same grid can be right in one trial and wrong in another.
- *Right:* the last 2,000 initial grids on top of each other. The more of them have something at a pixel, the brighter it
  is. A connection that keeps coming back stands out, and one that is given up fades.
- *Below:* the share of trials that solve XOR, over the whole run.

The first trials come one by one. Then the video skips more and more of them, but the picture on the right always includes
the skipped ones. It stops for two seconds at the first grid that solves XOR and ends with the grid that the run arrives
at. The colours are those of the other pictures: inputs blue, axons green, output yellow, neurons mostly red or purple.

| | seed | initial grids tried | first one that solves XOR |
|---|---|---|---|
| [Evolved circuits](docs/plasticity/circuits.mp4) | 3 | 159,282 | number 108,774 |
| [Evolved pixels and 3x3 rules](docs/plasticity/pixels.mp4) | 0 | 204,500 | number 17,085 |
| [Evolved particles](docs/plasticity/particles.mp4) | 211 | 88,300 | number 47,236 |
| [RL from a blank grid](docs/plasticity/blank.mp4) | 0 | 167,936 | number 34,403 |
| [RL perceptron, strict layers](docs/plasticity/strict.mp4) | 0 | 93,184 | number 57,226 |
| [RL perceptron, relaxed](docs/plasticity/relaxed.mp4) | 0 | 98,304 | number 70,759 |
| [RL that paints every pixel](docs/plasticity/painter.mp4) | 41 | 136,448 | number 129,991 |

The GIFs are short versions. Click one for the full video (48 seconds), or watch them on the
[website](https://adamcatto.github.io/CA_teleological_evolution/#plasticity).

**Evolved circuits.** The right side stays a mixture of layouts until the first circuit works. Then its descendants
take over.

[![Initial grids of one run of this method, trial after trial](docs/plasticity/circuits.gif)](docs/plasticity/circuits.mp4)

**Evolved pixels and 3x3 rules.** The first working grids come early but do not yet use two hidden neurons as asked.
Later the search finds a layout that does, and spends the rest of the run removing pixels.

[![Initial grids of one run of this method, trial after trial](docs/plasticity/pixels.gif)](docs/plasticity/pixels.mp4)

**Evolved particles.** Many different layouts coexist until one solves XOR with two hidden neurons. From then on most
trials are small variations of the best one.

[![Initial grids of one run of this method, trial after trial](docs/plasticity/particles.gif)](docs/plasticity/particles.mp4)

**RL from a blank grid.** Nothing is kept from one grid to the next. At first most drawings get stuck near input A. The
axons then become fixed near the inputs, while the neurons further down stay blurred, as little depends on where they
are.

[![Initial grids of one run of this method, trial after trial](docs/plasticity/blank.gif)](docs/plasticity/blank.mp4)

**RL perceptron, strict layers.** The two neurons of the first layer settle below the inputs long before anything works.
The rest of the wiring becomes sharp only once XOR has been found.

[![Initial grids of one run of this method, trial after trial](docs/plasticity/strict.gif)](docs/plasticity/strict.mp4)

**RL perceptron, relaxed.** The same game without layers. The picture stays blurred for most of the run and then
condenses quickly.

[![Initial grids of one run of this method, trial after trial](docs/plasticity/relaxed.gif)](docs/plasticity/relaxed.mp4)

**RL that paints every pixel.** From coloured noise to neurons, then axons, then a circuit that is right in three of
four cases for a long time. Only the last part of the run solves XOR.

[![Initial grids of one run of this method, trial after trial](docs/plasticity/painter.gif)](docs/plasticity/painter.mp4)

REINFORCE (`train.py`) is missing because it never solved XOR.

```bash
pip install -r requirements-evolve.txt matplotlib pillow      # and ffmpeg
python paper/plasticity/record.py                             # repeats the runs, a few minutes
python paper/plasticity/record.py painter RUN/episodes.bin    # the painter's run, saved by paint.py --seed 41
python paper/plasticity/render.py
```

## REINFORCE trainer

`train.py` is the earlier approach: generator networks trained with policy gradients and shaped rewards.
