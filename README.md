# CA teleological evolution

Evolve the initial layout and the local rules of a cellular automaton towards a goal: computing XOR
with a circuit that is recognisably neural.

## Neural evolution

```bash
pip install -r requirements-evolve.txt -r requirements-viewer.txt
python evolve.py                         # first start compiles the simulator (about half a minute)
uvicorn viewer_server:app --port 8765    # then open the URL that evolve.py printed
```

In the viewer, press **Play** to watch the signals, or switch *Data source* to *History* to step
through how the network evolved. `python evolve.py --help` lists the options. `--workers 1 --seed N`
reproduces attempt `N` exactly.

Attempts either solve early or stall, so the search restarts with a new seed after 250,000 evaluations.
At the default settings about one attempt in three succeeds, which usually means a solution within a
minute. `--min-hidden 3` asks for a bigger network and is much harder (2 of 36 attempts in a test run),
so expect several minutes.

Evolution starts from random neurons, random wiring and an empty rule set. Being neural is not
rewarded; it is built into the physics (`backend/neural/physics.py`), so a solution has to be neural:

- **Tissue carries the signals.** TRUE / FALSE can only exist on neurons and synapses. EMPTY is inert.
- **Synapses only conduct.** An axon passes on its own neuron's signal through 3x3 rules
  (`IGNORE` = wildcard, any rotation or reflection). It cannot change or combine signals.
- **Neurons integrate.** A neuron fires once, as a unit, after all its inputs have arrived. Its rule
  depends only on how many inputs are TRUE and FALSE.
- **Every neuron type is a linear threshold unit.** A single one cannot compute XOR, so hidden neurons
  are required.

A network counts as solved when the output settles on the right value in all four cases *and* at least
`--min-hidden` hidden neurons are necessary: freezing one at a constant TRUE or FALSE breaks XOR either
way. The result is then re-run in a separate
plain-NumPy simulator.

What is designed rather than evolved: the physics above, 3x3 neuron bodies, the router that draws an
axon between two connected neurons, inputs in the left half and the output in the right third, and at
most 4 hidden neurons.

| | |
|---|---|
| `evolve.py` | command line, run folder, viewer output |
| `backend/neural/physics.py` | reference simulator, physics checks, lesion test |
| `backend/neural/engine.py` | compiled simulator, genome, mutations, quality-diversity search |
| `backend/neural/search.py` | parallel attempts with restarts, descriptions |
| `tests/` | `python -m pytest tests` |

## REINFORCE trainer

`train.py` is the earlier approach: generator networks trained with policy gradients and shaped rewards.
