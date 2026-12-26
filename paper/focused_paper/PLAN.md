# Working record (not part of the manuscript)

Follows `agents/develop-ml-paper` in the `adamcatto/adamcatto` repo. All experiments were run before this
plan, so every rationale here is retrospective.

## State

- **Question:** open, choose among T1–T3.
- **Proposed sentence (T1):** In a cellular automaton built towards a fixed end, recovery from disturbance
  belongs to the process that produces grids, not to the finished grid.
- **Draft:** skeleton only (`paper.tex`). Evidence and old prose are in `../`.
- **Next decision:** central sentence, then venue and reader. Then beat I-1.

## Candidate central sentences

| ID | Sentence | Keeps | Main weakness |
|----|----------|-------|---------------|
| T1 | Recovery from disturbance belongs to the producer (lineage, learner), not the finished grid. | evolution, learning, damage | the three disturbances are not matched |
| T2 | A fixed end can explain a rare beginning if trial outcomes shape later beginnings. | random baseline, evolution, learning | no control with the same variation and no selection |
| T3 | A fixed end leaves the means open: the answer is carried by particle type or by place and time. | evolution, mechanism, information | evolution against learning is confounded (reward, budget, criterion) |

## Claim map (numbers from `../numbers.tex`)

| ID | Claim | Evidence | Rival or gap | Status |
|----|-------|----------|--------------|--------|
| C1 | Evolution reaches the end from random grids with no rules. | 37/64 (46–69%) | stepping-stone rewards and archive do much of the work (11/40, 2/40 without) | supported within scope |
| C2 | No random grid with random rules solves XOR. | 0 of 3,200,000 | measure differs from the search's starting distribution | supported within scope |
| C3 | Finished grids are brittle. | evolved: 2% of 999 axon pixels erasable; learned: 4 of 1,485 | parsimony tie-breaks and short paths remove redundancy | supported within scope |
| C4 | Lineages recover from damage. | 102/111 (axon), 107/111 (neuron) | damaged genome keeps most of the solution | supported within scope |
| C5 | The trained network finishes after a changed grid decision. | 96% of 9,840; changed rule decision: 45% | it saw such states in training; not repair of a finished grid | supported within scope |
| C6 | Evolution finds type and place mechanisms; learning found only type. | 23 and 14 of 37; 64 and 0 of 64 | unmatched methods | observed, cause open |
| C7 | Selection with memory makes beginnings, filtering does not. | argument, plus C1, C2 | untested against variation without selection | open |

Problem in the old text: the fine-tuning discussion compares "more than a million" random draws with the
median of *successful* evolutionary attempts (98,000). Counting failures, the median is 150,000.

## Scope under T1

- **Keep:** model, fixed end, evolution success, search ablation (one table), learning from blank, damage and
  disturbance.
- **Shrink:** type/place mechanism (one paragraph), philosophy (one discussion subsection), history of
  teleology (two paragraphs).
- **Cut:** spatial perceptron, pixel painting, information flow, thermodynamics, development history,
  cosmology beyond a sentence.

## Beats under T1 (provisional), one job per paragraph

Introduction
- I-1 A system can reach an end reliably while each thing it builds fails at the first damage.
- I-2 Accounts of goal-directedness ask for persistence under disturbance, but not always of what.
- I-3 The testbed: a fixed end, local rules, two producers, everything inspectable.
- I-4 Finding and scoped contributions.

Background
- B-1 Persistence and plasticity, and etiological accounts.
- B-2 Evolved and learned cellular automata; what is different here.

Methods
- M-1 Grid, four cases, definition of solving.
- M-2 Local physics and the no-copy rule.
- M-3 Evolution. M-4 Learner. M-5 What is prescribed (table).
- M-6 The three disturbances, their denominators, and verification.

Results
- R-1 Both producers reach the end; neither random baseline does.
- R-2 What the evolutionary search depends on.
- R-3 Finished grids are brittle.
- R-4 Lineages recover.
- R-5 The network recovers during construction, much less so from a changed rule.

Discussion
- D-1 What the three levels support.
- D-2 Rivals: redundancy was selected against; exploration trained the recovery.
- D-3 Limits, and why the end is still the evaluator's and not the system's.

Conclusion
- K-1 The sentence, its scope, the open test.

## Tests that could change the paper (none run)

1. **T1:** evolve or train with damage during selection. Robust grids would turn "not the finished grid"
   into "not unless it is selected for". This is the strongest objection to T1.
2. **T2:** the same variation operators and budget with selection switched off.
3. **T3:** evolution and learner with matched reward, budget and success criterion.
