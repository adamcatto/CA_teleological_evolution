# Paper

`paper.tex` is the manuscript, drafted for *Entropy*. Build it with `pdflatex paper.tex` (twice).
`\drafttrue` at the top switches on the review marks, line numbers and the notes for the author.
The website serves its own copy: after a rebuild, run `cp paper.pdf ../docs/paper.pdf`.

`numbers.tex` and `figs/` are generated from `data/`:

```bash
pip install -r ../requirements-evolve.txt matplotlib
python analysis/figures.py && python analysis/make_numbers.py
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
The pages in `docs/method/` show three methods that this paper does not cover. `analysis/site_early.py` repeats a run of each
(the commits of the evolved circuits and pixels, and `train.py` with and without rules) and writes `docs/method/early.js`.
`analysis/site_formal.py` writes `docs/method/formal.js`, the data of the formal drawings: rule windows, mutations, what is fixed, and
one episode of each trained network, decision by decision. `docs/method/diagrams.js` draws them.
The figures there are `figs/*.pdf` as SVG (`pdftocairo -svg`).
`data/spread.pkl.xz` is a run of the earlier formulation, from commit `8a0c07c` with `evolve.py --seed 0`.
Attempts are deterministic for a given seed and numba version (0.68 was used here).
