# Working record (not part of the manuscript)

Follows `agents/develop-ml-paper` in `adamcatto/adamcatto`. Experiments were run before this plan, so rationale
here is retrospective.

## State

- **Framing (author, 2026-12-26):** a computational study of the fine-tuning argument. End: a universe that
  computes XOR with a spatial perceptron. The reward is handcrafted, the rest is learned. New philosophical
  idea: the fine-tuning could be the result of a *learning* process, not only an evolutionary one. Lightly
  address critiques. Include synaptic plasticity. Formal and rigorous, informative figure panels.
- **Core experiments:** pixel painter (method 7) and learned perceptron (method 6).
- **Draft:** beat I-1 is in. **Next:** beat I-2 (critiques, then selection to learning); open questions on reward, venue and earlier methods.

## Central sentence (provisional)

In a cellular automaton whose end is fixed, a learning process outside each run turns beginnings that never
work when untrained into beginnings that usually work, so a finely tuned beginning can be the product of
learning.

## Formal frame

A universe is u = (g, l): initial grid g and laws l in the fixed local physics Phi. The end is E = {u : all four
cases give A xor B}. A producer is a distribution pi_theta over universes. Fine-tuning is relative to a producer:
pi_theta(E) for untrained against trained theta, and the sensitivity of membership in E to changes of g and l.
Learning updates theta between universes; no universe is changed, copied or descended from.

## Claim map

| ID | Claim | Evidence | Rival or gap | Status |
|----|-------|----------|--------------|--------|
| C1 | Untrained producers do not reach the end. | perceptron: 0 of 1,024,000 per setting | painter baseline not measured separately | perceptron supported; painter open |
| C2 | Learning reaches it. | strict 20/20, relaxed 14/20 and 9/20; painter 1/4 | reward describes much of the design; 16 earlier painter runs with other rewards failed | supported within scope; painter weak |
| C3 | A trained producer usually yields working universes. | painter seed 41: 968/1000 by wiring, 100/100 sampled ones run correctly | one seed; same measure for perceptron to be pulled from data | supported within scope |
| C4 | Laws are tight, grids looser. | 43 perceptron solutions: 2 law sets work (one up to renaming); 25% of erasures, 97% of additions harmless | not measured for painted grids | supported for perceptron |
| C5 | Learning is a history of selection without descent. | structure of the algorithm | argument, not measurement | argument |

## Prior work that limits the novelty claim

- Alexander et al., "The Autodidactic Universe", arXiv:2104.03902: proposes that the universe learns its laws.
- Vanchurin, "The world as a neural network" (2020): to read and check.
- Smolin, cosmological natural selection.
- So the contribution is not "a universe might learn". Candidate wording: an explicit treatment of learning as
  an answer to the fine-tuning argument, in a model where it can be formalised and measured. No systematic
  search yet.

## Sections

1. Introduction
2. The fine-tuning argument: explanations (design, chance, anthropic ensemble, selection, learning) and critiques
   (measure, single sample, observation selection)
3. Model: universes, end, learner, reward (what is handcrafted)
4. Results: untrained baseline; learned perceptron; painted perceptron; how finely tuned; across trials
   (plasticity)
5. Discussion: what learning explains; where the tuning went (the reward); what it does not show
6. Conclusions

Out: REINFORCE, circuits, pixel rules, particle evolution and particle learner (a sentence or an appendix at most).

## Figure drafts

1. Two time scales: within a universe (local physics) and across universes (learning).
2. The physics of the spatial perceptron and one net on four cases.
3. Success against trials, with untrained baseline.
4. Initial grids across trials: samples and overlay of the last N (the plasticity panels).
5. Tuning: law sets that work, pixel perturbation map.

## Tests that could change the paper (none run)

1. Perceptron learned from the answer alone, or a graded removal of reward terms. Addresses "the tuning was
   moved into the reward".
2. Untrained baseline and perturbation analysis for painted grids.
3. More painter seeds.

## Other work in progress

Another thread is testing GRPO and PPO variants that learn from the episode's outcome instead of after every
step (`origin/claude/project-thread-gx8pd8`, unmerged). **Do not draft the parts on the learning rule, credit
assignment or smoothness across trials until it finishes** (author, 2026-12-26).

Design question to return to: how a producer of universes assigns credit among its many choices. For scale,
the perceptron learner already learns from one reward per episode (about 130 to 170 decisions); the painter
has at least 607.
