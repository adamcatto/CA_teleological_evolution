from typing import Iterable, List, Tuple

import numpy as np

from .grid import Grid


class Rule:
    """
    Update rule that transforms a specific 3x3 input pattern into a specific 3x3 output pattern.
    Operates on numpy arrays directly so it composes naturally with batched/tensor paths.
    """
    def __init__(
        self,
        name: str,
        description: str,
        input_grid: np.ndarray,
        output_grid: np.ndarray,
        vocabulary=None,
    ):
        assert input_grid.shape == output_grid.shape == (3, 3), "Input and output grids must be 3x3."
        self.name = name
        self.description = description
        self.input_grid = input_grid
        self.output_grid = output_grid
        self.vocabulary = vocabulary

    def matches(self, grid_array: np.ndarray) -> np.ndarray:
        """(H-2, W-2) bool array: True where the 3x3 window with top-left (i, j) matches the input pattern."""
        H, W = grid_array.shape
        shape = (H - 2, W - 2, 3, 3)
        strides = grid_array.strides + grid_array.strides
        patches = np.lib.stride_tricks.as_strided(grid_array, shape=shape, strides=strides)
        return self._matches_patches(patches).reshape(H - 2, W - 2, 9).all(axis=-1)

    def _matches_patches(self, patches: np.ndarray) -> np.ndarray:
        return patches == self.input_grid

    def _write(self, footprint: np.ndarray) -> None:
        footprint[:] = self.output_grid

    def apply(self, grid_array: np.ndarray) -> np.ndarray:
        """
        Apply the rule to every 3x3 window of `grid_array`. Match positions in row-major order;
        later matches overwrite earlier ones in their 3x3 footprint (last-writer-wins).
        """
        if grid_array.ndim != 2 or grid_array.shape[0] < 3 or grid_array.shape[1] < 3:
            return grid_array.copy()

        new_grid = grid_array.copy()
        for i, j in np.argwhere(self.matches(grid_array)):
            self._write(new_grid[i:i + 3, j:j + 3])
        return new_grid


class LocalRule(Rule):
    """
    Rule in which IGNORE (0) is a wildcard: in the input pattern it matches any token, in the output
    pattern it leaves the cell as it is. A plain `Rule` treats IGNORE as an ordinary token.
    """
    def _matches_patches(self, patches: np.ndarray) -> np.ndarray:
        return (patches == self.input_grid) | (self.input_grid == 0)

    def _write(self, footprint: np.ndarray) -> None:
        written = self.output_grid != 0
        footprint[written] = self.output_grid[written]


class RuleSet:
    """
    Vectorized application of an ordered list of Rules. Semantics match calling each
    `Rule.apply` in sequence: rules apply in order; within a rule, matches apply in
    row-major order with last-writer-wins per cell.

    Match detection across all rules is fully vectorized via numpy broadcasting; only
    the per-match write loop remains in Python (and only for actual matches).
    """
    def __init__(self, rules: Iterable[Rule]):
        self.rules: List[Rule] = list(rules)
        if self.rules:
            self.inputs = np.stack([r.input_grid for r in self.rules], axis=0)   # (R, 3, 3)
            self.outputs = np.stack([r.output_grid for r in self.rules], axis=0) # (R, 3, 3)
        else:
            self.inputs = np.empty((0, 3, 3), dtype=int)
            self.outputs = np.empty((0, 3, 3), dtype=int)

    def __len__(self):
        return len(self.rules)

    def __iter__(self):
        return iter(self.rules)

    def apply(self, grid_array: np.ndarray) -> np.ndarray:
        """
        Apply all rules sequentially to `grid_array`, returning the new grid.
        Equivalent to: reduce(lambda g, r: r.apply(g), self.rules, grid_array.copy())
        """
        g = grid_array
        for rule in self.rules:
            g = rule.apply(g)
        return g

    def all_match_maps(self, grid_array: np.ndarray) -> np.ndarray:
        """
        Return a (R, H-2, W-2) bool array where entry [r, i, j] is True iff rule r matches
        the 3x3 patch with top-left at (i, j) in the *current* grid_array (no sequencing).
        Useful for analytics / debugging the rule set; not used by `apply` since rules
        must be sequenced for last-writer-wins semantics.
        """
        H, W = grid_array.shape
        if not self.rules:
            return np.zeros((0, H - 2, W - 2), dtype=bool)
        return np.stack([rule.matches(grid_array) for rule in self.rules])


class AtomicRuleSet(RuleSet):
    """
    Synchronous update for rules that move things. All rules look at the grid as it was at the start of the
    step. They get their turn in order, each at its matches in row-major order, and a match is skipped if
    one of the pixels in its pattern has already been written in this step. So every update happens as a
    whole or not at all: if no single rule creates particles, no step does.

    ``updates[t]`` lists what turned frame t into frame t + 1 as [rule index, row, column, window], with the
    centre pixel and its 3x3 window (9 tokens, row by row) at the start of the step.
    """
    def __init__(self, rules: Iterable[Rule]):
        super().__init__(rules)
        self.updates: List[list] = []

    @staticmethod
    def _matches(rule: Rule, grid_array: np.ndarray) -> List[Tuple[int, int]]:
        """Like ``rule.matches``, as a list. Looks only where the centre pixel fits: few pixels hold a particle."""
        centre = rule.input_grid[1, 1]
        if centre == 0:
            return [(int(i), int(j)) for i, j in np.argwhere(rule.matches(grid_array))]
        return [(int(i), int(j)) for i, j in np.argwhere(grid_array[1:-1, 1:-1] == centre)
                if rule._matches_patches(grid_array[i:i + 3, j:j + 3]).all()]

    def apply(self, grid_array: np.ndarray) -> np.ndarray:
        g = grid_array.copy()
        written = np.zeros(g.shape, dtype=bool)
        step = []
        for k, rule in enumerate(self.rules):
            for i, j in self._matches(rule, grid_array):
                claimed = written[i:i + 3, j:j + 3]
                if (claimed & (rule.input_grid != 0)).any():
                    continue
                claimed |= rule.output_grid != 0
                rule._write(g[i:i + 3, j:j + 3])
                step.append([k, i + 1, j + 1, grid_array[i:i + 3, j:j + 3].reshape(-1).tolist()])
        self.updates.append(step)
        return g


class SynchronousRuleSet(RuleSet):
    """
    Classical cellular automaton: in every step each pixel looks at its 3x3 window at the start of the step, and
    the first rule that matches gives its next state. Only the centre of a rule's output is used, so pixels
    never compete. ``updates`` as in ``AtomicRuleSet``.
    """
    def __init__(self, rules: Iterable[Rule]):
        super().__init__(rules)
        self.updates: List[list] = []

    def apply(self, grid_array: np.ndarray) -> np.ndarray:
        g = grid_array.copy()
        done = np.zeros(g.shape, dtype=bool)
        step = []
        for k, rule in enumerate(self.rules):
            for i, j in AtomicRuleSet._matches(rule, grid_array):
                if not done[i + 1, j + 1]:
                    done[i + 1, j + 1] = True
                    g[i + 1, j + 1] = rule.output_grid[1, 1]
                    step.append([k, i + 1, j + 1, grid_array[i:i + 3, j:j + 3].reshape(-1).tolist()])
        self.updates.append(step)
        return g
