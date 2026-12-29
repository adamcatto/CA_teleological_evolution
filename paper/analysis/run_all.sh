#!/usr/bin/env bash
# Repeats every experiment in the paper (about four hours on 4 cores), then the figures and the numbers.
set -e; cd "$(dirname "$0")"
python make_variants.py
python attempts.py base show211 211 1 2 160000 40000 1
python attempts.py base default 1000 64 2 160000 40000
python attempts.py nostones nostones 1000 40 2 160000 0
python attempts.py noarchive noarchive 1000 40 2 160000 0
python attempts.py blindrules blindrules 1000 40 2 160000 0
python attempts.py base mh1 1000 40 1 160000 40000
python attempts.py base mh3 1000 32 3 240000 40000
python damage.py
python random_baseline.py 3200000
python learning.py
python perceptron_runs.py
python perceptron_images.py collect
python painter_runs.py 40 41 42 43 && python painter_runs.py collect
python painter_untrained.py
# Section 5.5 is not repeated here, since it takes about seven hours more on 4 cores:
#   bash painter_variants.sh; python ../plasticity/record.py; python smoothness.py; python painter_variants.py
python figures.py && python painter_variants_figures.py
python make_numbers.py
