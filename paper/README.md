# Paper

`focused_paper/` is the current paper, on the two networks that learn by reinforcement, written for *Artificial Life*. It
shares `numbers.tex` and `figs/`; its own figures come from `analysis/focused_figures.py`. Build it in that folder with
`pdflatex paper.tex` (twice). The website serves it: after a rebuild, run `cp focused_paper/paper.pdf ../docs/paper.pdf`.

`paper.tex` is the initial expanded paper draft, which covers every method. Build it with `pdflatex paper.tex` (twice).
`\drafttrue` at the top switches on the review marks, line numbers and the notes for the author.
The website serves its own copy: after a rebuild, run `cp paper.pdf ../docs/paper-expanded.pdf`.

`numbers.tex`, `numbers_variants.tex` and `figs/` are generated from `data/`:

```bash
pip install -r ../requirements-evolve.txt matplotlib
python analysis/figures.py && python analysis/make_numbers.py
python analysis/painter_variants_figures.py            # Section 5.5
```

`bash analysis/run_all.sh` repeats the experiments first (about four hours on 4 cores) and overwrites `data/`.
`data/example.pkl.xz` is the documented learning run (`python learn.py --seed 0`), and `analysis/site_data.py` writes the
data of the website in `docs/`.
`data/perceptron.pkl.xz` holds the runs of the spatial perceptron (`analysis/perceptron_runs.py`), and
`data/perceptron_example.pkl.xz` the eight that the figures show (`analysis/perceptron_images.py collect`, which also draws
the images of the README).
`data/painter.pkl.xz` holds the runs of the network that paints whole grids (`analysis/painter_runs.py 40 41 42 43`, then
`collect`; one core and up to 80 minutes each).
`data/painter_untrained.pkl.xz` counts what the same network paints before any learning (`analysis/painter_untrained.py`).
`data/economy.pkl.xz` compares the bits of the code with the bits of the universes it learns, part by part, and counts
what it takes to check one universe (`analysis/economy.py`, which reads the recorded runs of `plasticity/record.py`).
`data/designer_work.pkl.xz` holds the runs with other goals and without the hints in the reward (`analysis/designer_work.py`).
`data/painter_variants.pkl.xz` holds the runs with GRPO and with penalties, reduced to curves (`bash analysis/painter_variants.sh`,
28 runs of 40 to 90 minutes on one core each, then `analysis/painter_variants.py`, which also writes `numbers_variants.tex`).
`data/smoothness.pkl.xz` compares the methods (`analysis/smoothness.py`, from the recordings of `plasticity/record.py`).
`plasticity/versus.py` makes the videos of two to four runs side by side, and `analysis/site_grpo.py` the grids that the page of method 8 animates.
The pages in `docs/method/` show three methods that this paper does not cover. `analysis/site_early.py` repeats a run of each
(the commits of the evolved circuits and pixels, and `train.py` with and without rules) and writes `docs/method/early.js`.
`analysis/site_formal.py` writes `docs/method/formal.js`, the data of the formal drawings: rule windows, mutations, what is fixed, and
one episode of each trained network, decision by decision. `docs/method/diagrams.js` draws them.
The figures there are `figs/*.pdf` as SVG (`pdftocairo -svg`).
`data/spread.pkl.xz` is a run of the earlier formulation, from commit `8a0c07c` with `evolve.py --seed 0`.
Attempts are deterministic for a given seed and numba version (0.68 was used here).
