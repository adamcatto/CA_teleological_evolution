#!/usr/bin/env bash
# The runs of painter_variants.py: four seeds of each variant, one core each, four at a time.
set -e; cd "$(dirname "$0")"
PAINTER_DIR=ppo-total PAINTER='{"algorithm": "ppo-total"}' python painter_runs.py 40 41 42 43
PAINTER_DIR=grpo PAINTER='{"algorithm": "grpo"}' python painter_runs.py 40 41 42 43
PAINTER_DIR=grpo-steps PAINTER='{"algorithm": "grpo-steps"}' python painter_runs.py 40 41 42 43
PAINTER_DIR=ppo-kl0.1 PAINTER='{"kl": 0.1}' python painter_runs.py 40 41 42 43
PAINTER_DIR=ppo-kl0.03 PAINTER='{"kl": 0.03}' python painter_runs.py 40 41 42 43
PAINTER_DIR=ppo-structure0.1 PAINTER='{"structure": 0.1}' python painter_runs.py 40 41 42 43
PAINTER_DIR=ppo-structure0.03 PAINTER='{"structure": 0.03}' python painter_runs.py 40 41 42 43
