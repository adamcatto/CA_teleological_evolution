# CA teleological evolution

Evolve the initial layout and the local rules of a cellular automaton towards a goal: computing XOR
with a circuit that is recognisably neural.

## Neural evolution

```bash
pip install -r requirements-evolve.txt -r requirements-viewer.txt
python evolve.py                         # first start compiles the simulator (about half a minute)
uvicorn viewer_server:app --port 8765    # second terminal, then open http://127.0.0.1:8765
```

The viewer opens the newest run and follows it while it evolves. Each network plays once; drag the slider
or press **Play** to see it again, or switch *Data source* to *History* to step through how the network
evolved. `python evolve.py --help` lists the options. `--workers 1 --seed N`
reproduces attempt `N` exactly.

Attempts either solve early or stall, so the search restarts with a new seed after 250,000 evaluations.
Measured success per attempt:

| | 16x16 | 20x20 (default) | 24x24 |
|---|---|---|---|
| 2 necessary hidden neurons (default) | 22 of 56 | 34 of 44 | 10 of 12 |
| `--min-hidden 3` | 2 of 36 | 6 of 24 | |

An attempt takes roughly 10 to 30 seconds on one core, so the default usually finishes within a minute.

Evolution starts from random neurons, random wiring and an empty rule set. There is no reward for
looking neural. The physics (`backend/neural/physics.py`) only lets neural circuits work:

- **Tissue carries the signals.** TRUE / FALSE can only exist on neurons and synapses. EMPTY is inert.
- **Synapses only conduct.** An axon passes on its own neuron's signal through 3x3 rules
  (`IGNORE` = wildcard, any rotation or reflection). It cannot change or combine signals.
- **Neurons integrate.** A neuron fires once, as a unit, after all its inputs have arrived. Its rule
  depends only on how many inputs are TRUE and FALSE.
- **Every neuron type is a linear threshold unit.** A single one cannot compute XOR, so hidden neurons
  are required.

Fitness is the number of correct cases, a term for how far signals spread through the tissue, small
costs for wiring and rules, and, once all four cases are right, a bonus for each necessary hidden neuron
up to `--min-hidden`. Necessary means that freezing the neuron at a constant TRUE or FALSE breaks XOR
either way. XOR itself only forces one hidden neuron; the second comes from that bonus.

A network counts as solved when the output settles on the right value in all four cases and it has
`--min-hidden` necessary hidden neurons. The result is then re-run in a separate plain-NumPy simulator.

What is designed rather than evolved: the physics above, 3x3 neuron bodies, the router that draws an
axon between two connected neurons, feed-forward wiring, inputs in the left half and the output in the
right third, and at most 4 hidden neurons. Two mutations are also informed rather than blind: one proposes
a rule from a neighbourhood that occurred in a run, the other gives a neuron type a complete random
threshold response.

| | |
|---|---|
| `evolve.py` | command line, run folder, viewer output |
| `backend/neural/physics.py` | reference simulator, physics checks, lesion test |
| `backend/neural/engine.py` | compiled simulator, genome, mutations, quality-diversity search |
| `backend/neural/search.py` | parallel attempts with restarts, descriptions |
| `tests/` | `python -m pytest tests` |

## REINFORCE trainer

`train.py` is the earlier approach: generator networks trained with policy gradients and shaped rewards.
