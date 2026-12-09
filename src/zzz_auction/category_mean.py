"""Condition a dense, outlined board on one category's rounded average price."""
from collections import defaultdict
from math import gcd

import numpy as np

from .mean_clues import mean_totals, slot_weights


class CategoryMean:
    @classmethod
    def for_board(cls, board, pools, catalog, clues):
        # Other aggregate rules must be solved jointly by the general solver.
        if (len(clues.by_category) != 1 or clues.by_quality or clues.by_cell_size
                or clues.largest_item_values or clues.highest_quality_cells is not None):
            return None
        category, row = next(iter(clues.by_category.items()))
        if row.avg_value is None or row.total_cells is not None:
            return None
        slots = []
        for b, pool in zip(board, pools):
            compatible = [it for it in pool if (it.rows, it.cols) == (b.rows, b.cols)
                          and b.category_id in (None, it.category_id)
                          and b.quality in (None, it.quality)
                          and it.quality <= (clues.highest_quality or 5)]
            if not compatible:
                return None
            slots.append(compatible)
        return cls(category, row, slots, catalog)

    def __init__(self, category, row, slots, catalog):
        self.category = category
        self.row = row
        self.unit = gcd(*(it.value for it in catalog.items if it.category_id == category)) or 1
        self.fixed_count = 0
        self.fixed_min = 0
        self.fixed_mass = np.ones(1)
        self.other = []
        self.optional = []
        for slot in slots:
            prices = [defaultdict(float), defaultdict(float)]
            for it, weight in zip(slot, slot_weights(slot, catalog.item_weight, observed=True)):
                if weight:
                    prices[it.category_id == category][it.value] += weight
            distributions = []
            for group in prices:
                weights = np.array(list(group.values()))
                distributions.append((list(group), weights / weights.sum()) if group else None)
            other, member = distributions
            if member is None:
                self.other.append(other)
            elif other is not None:
                member_mass = sum(prices[1].values())
                prob = member_mass / (member_mass + sum(prices[0].values()))
                self.optional.append((prob, member, other))
            else:
                # Only the group subtotal affects box value. Convolve the prior
                # for mandatory members once, without enumerating item tuples.
                values, probs = member
                low = min(values)
                width = (max(values) - low) // self.unit
                mass = np.zeros(len(self.fixed_mass) + width)
                for value, p in zip(values, probs):
                    i = (value - low) // self.unit
                    mass[i:i + len(self.fixed_mass)] += p * self.fixed_mass
                self.fixed_mass = mass
                self.fixed_min += low
                self.fixed_count += 1

        # Count distribution for each suffix of optional visible slots.
        self.count_mass = [np.ones(1)]
        for p, _, _ in reversed(self.optional):
            self.count_mass.append(np.convolve([1 - p, p], self.count_mass[-1]))
        self.count_mass.reverse()

    def sample(self, tails, rng):
        """Return box totals and prior likelihood of the clue for each legal tail."""
        n = len(tails)
        other_value = np.array([sum(it.value for it in t if it.category_id != self.category)
                                for t in tails], dtype=np.int64)
        category_value = np.array([sum(it.value for it in t if it.category_id == self.category)
                                   for t in tails], dtype=np.int64)
        hidden_count = np.array([sum(it.category_id == self.category for it in t) for t in tails])
        target = np.zeros(n, dtype=np.int64)
        remaining = np.zeros(n, dtype=np.int64)
        weights = np.zeros(n)
        for h in np.unique(hidden_count):
            options, masses = [], []
            for k, probability in enumerate(self.count_mass[0]):
                count = self.fixed_count + k + h
                if not count or probability == 0 or self.row.count not in (None, count):
                    continue
                for value in mean_totals(self.row.avg_value, int(count)):
                    if value % self.unit == 0 and self.row.total_value in (None, value):
                        options.append((k, value))
                        masses.append(probability)
            if options:
                rows = np.flatnonzero(hidden_count == h)
                mass = sum(masses)
                chosen = rng.choice(len(options), len(rows), p=np.array(masses)/mass)
                remaining[rows], target[rows] = np.array(options)[chosen].T
                weights[rows] = mass

        for values, probs in self.other:
            other_value += rng.choice(values, n, p=probs)
        for i, (p, member, other) in enumerate(self.optional):
            suffix = self.count_mass[i+1]
            take_prob = p * suffix[np.maximum(0, remaining-1)] / self.count_mass[i][remaining]
            take = (remaining == len(suffix)) | ((remaining > 0) & (rng.random(n) < take_prob))
            remaining -= take
            category_value[take] += rng.choice(member[0], take.sum(), p=member[1])
            other_value[~take] += rng.choice(other[0], (~take).sum(), p=other[1])

        residual = target - category_value - self.fixed_min
        index = residual // self.unit
        valid = (residual % self.unit == 0) & (index >= 0) & (index < len(self.fixed_mass))
        weights[~valid] = 0
        weights[valid] *= self.fixed_mass[index[valid]]
        return target + other_value, weights
