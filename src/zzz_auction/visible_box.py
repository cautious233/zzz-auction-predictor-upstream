"""Value a box conditional on every item having a visible, complete outline."""
from collections import defaultdict
from functools import lru_cache
from math import inf

import numpy as np

from .mean_clues import slot_weights


def visible_box_samples(board, pools, catalog, clues, rng, n, *, with_mass=False, ranks=None):
    """Sample catalog combinations conditional on all supported aggregate clues."""
    if clues.total_items is not None and clues.total_items != len(board):
        return None
    choices = []
    for b, pool in zip(board, pools):
        compatible = [it for it in pool if (it.rows, it.cols) == (b.rows, b.cols)
                      and b.quality in (None, it.quality)
                      and b.category_id in (None, it.category_id)
                      and (clues.highest_quality is None or it.quality <= clues.highest_quality)]
        if not compatible:
            return None
        choices.append(compatible)

    # Each rule bounds an additive property of the selected catalog entries.
    rules = []
    for field, table in (("quality", clues.by_quality), ("category_id", clues.by_category),
                         ("occupied_cells", clues.by_cell_size)):
        for key, row in table.items():
            def member(it, field=field, key=key):
                return getattr(it, field) == key
            for attr, target in ((None, row.count), ("value", row.total_value),
                                 ("occupied_cells", row.total_cells)):
                if target is not None:
                    rules.append((target, target, lambda it, m=member, a=attr:
                                  (getattr(it, a) if a else 1) if m(it) else 0))
            if row.avg_value is not None and (row.count, row.avg_value) != (0, 0):
                cents = round(row.avg_value * 100)
                # The game displays a mean rounded to two decimal places.
                # Compare twice the sum in cents to (2*mean +/- 1) * count.
                rules.extend([
                    (1, inf, member),
                    (0, inf, lambda it, m=member, c=cents: (200*it.value-2*c+1) if m(it) else 0),
                    (0, inf, lambda it, m=member, c=cents: (2*c+1-200*it.value) if m(it) else 0),
                ])
    largest = max(b.cells for b in board)
    for value in clues.largest_item_values:
        rules.append((1, inf, lambda it, v=value: it.occupied_cells == largest and it.value == v))

    # Options with identical effects on the clues share the same continuation.
    groups = []
    for pool in choices:
        buckets = defaultdict(list)
        for it, weight in zip(pool, slot_weights(pool, catalog.item_weight, observed=True)):
            if weight:
                buckets[tuple(f(it) for _, _, f in rules)].append((it, weight))
        group = []
        for delta, pairs in buckets.items():
            items, weights = zip(*pairs)
            weights = np.asarray(weights)
            mass = float(weights.sum())
            group.append((delta, mass, items, weights / mass))
        total_mass = sum(option[1] for option in group)
        groups.append([(d, w/total_mass, v, p) for d, w, v, p in group])
    # Finish the most local constraints first (e.g. the three four-cell items)
    # before branching over a category whose members may span the entire board.
    varying = [{j for j,col in enumerate(zip(*(o[0] for o in g))) if min(col) != max(col)}
               for g in groups]
    reach = [sum(j in v for v in varying) for j in range(len(rules))]
    order = sorted(range(len(groups)), key=lambda i: (
        min((reach[j] for j in varying[i]), default=0), len(groups[i])))
    groups = [groups[i] for i in order]

    # Suffix bounds discard impossible branches before expanding them.
    dims = len(rules)
    lower = [(0,)*dims for _ in range(len(groups)+1)]
    upper = lower.copy()
    for i in reversed(range(len(groups))):
        columns = list(zip(*(option[0] for option in groups[i])))
        lower[i] = tuple(x + min(col) for x, col in zip(lower[i+1], columns))
        upper[i] = tuple(x + max(col) for x, col in zip(upper[i+1], columns))

    class SearchLimit(Exception):
        pass

    @lru_cache(maxsize=None)
    def mass(i, sums):
        if mass.cache_info().misses > 30000:
            raise SearchLimit
        for j, (lo, hi, _) in enumerate(rules):
            if sums[j] + lower[i][j] > hi or sums[j] + upper[i][j] < lo:
                return 0.0
        if i == len(groups):
            return 1.0
        return sum(w * mass(i+1, tuple(a+b for a,b in zip(sums,d)))
                   for d,w,_,_ in groups[i])

    zero = (0,)*dims
    try:
        evidence = mass(0, zero)
        if not evidence:
            return None
        samples = np.zeros(n)
        maxima = {kind: np.zeros(n) for _, kind in ranks or ()}
        ties = {kind: np.zeros(n, dtype=int) for kind in maxima}
        anchors = {key: np.zeros(n) for key in ranks or ()}
        batches = {zero: np.arange(n)}
        for i, group in enumerate(groups):
            following = defaultdict(list)
            for sums, indexes in batches.items():
                after = [tuple(a+b for a,b in zip(sums,d)) for d,_,_,_ in group]
                weights = np.array([opt[1]*mass(i+1, s) for opt,s in zip(group,after)])
                which = rng.choice(len(group), len(indexes), p=weights/weights.sum())
                for k in np.unique(which):
                    batch = indexes[which == k]
                    _, _, items, probs = group[k]
                    picks = rng.choice(len(items), len(batch), p=probs)
                    values = np.array([it.value for it in items])[picks]
                    samples[batch] += values
                    for kind, top in maxima.items():
                        rank = values if kind == "value" else np.array([it.quality for it in items])[picks]
                        if (order[i], kind) in anchors:
                            anchors[order[i], kind][batch] = rank
                        ties[kind][batch] = np.where(rank > top[batch], 1, ties[kind][batch] + (rank == top[batch]))
                        top[batch] = np.maximum(top[batch], rank)
                    following[after[k]].append(batch)
            batches = {s: np.concatenate(parts) for s,parts in following.items()}
        if ranks:
            weights = np.ones(n)
            for (_, kind), rank in anchors.items():
                weights *= (rank == maxima[kind]) / ties[kind]
            if not weights.any():
                return None
            return samples, weights, evidence
        return (samples, evidence) if with_mass else samples
    except SearchLimit:
        return None
    finally:
        mass.cache_clear()
