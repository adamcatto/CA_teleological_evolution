#!/usr/bin/env bash
# Repeats every experiment in the paper (about an hour and a half on 4 cores), then the figures and the numbers.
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
python figures.py
python make_numbers.py
