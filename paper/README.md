# Paper

`paper.tex` is the manuscript, drafted for *Entropy*. Build it with `pdflatex paper.tex` (twice).
`\drafttrue` at the top switches on the review marks, line numbers and the notes for the author.

`numbers.tex` and `figs/` are generated from `data/`:

```bash
pip install -r ../requirements-evolve.txt matplotlib
python analysis/figures.py && python analysis/make_numbers.py
```

`bash analysis/run_all.sh` repeats the experiments first (about an hour and a half on 4 cores) and overwrites `data/`.
`data/example.pkl.xz` is the documented learning run (`python learn.py --seed 0`), and `analysis/site_data.py` writes the
data of the website in `docs/`.
`data/spread.pkl.xz` is a run of the earlier formulation, from commit `8a0c07c` with `evolve.py --seed 0`.
Attempts are deterministic for a given seed and numba version (0.68 was used here).
