# Focused paper

A rewrite of `../paper.tex` with a narrower scope. Build it from this folder with `tectonic paper.tex`.
Figures (`../figs/`) and generated numbers (`../numbers.tex`) are shared with the full paper.
Citations are APA 7 author--date (`\citep{key}`, or `\textcite{key}` inside a sentence); set `\apafalse` in `paper.tex`
for numbered ones. `references.tex` is a hand-written list, kept in alphabetical order. `glossary.tex` defines the terms.
This paper's own figures are drawn by `../analysis/focused_figures.py`.
