import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))           # the repository
DATA = os.path.join(ROOT, "paper", "data")
PAPER = os.path.join(ROOT, "paper")
WORK = os.path.join(ROOT, "outs", "paper_variants")      # patched copies of backend/ (see make_variants.py)
