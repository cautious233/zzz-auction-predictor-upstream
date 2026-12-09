"""Condition catalog draws on the rounded mean shown by a clue."""
from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
from itertools import accumulate
import math


def slot_weights(items, item_weight, *, observed):
    weights = [item_weight(item) for item in items]
    if observed and not any(weights):
        return [1.0] * len(items)
    return weights


def mean_totals(mean, count):
    """Integer totals whose mean rounds to the displayed two decimal places."""
    cents = round(mean * 100)
    return range(((2*cents - 1)*count + 199)//200, ((2*cents + 1)*count - 1)//200 + 1)


def needs_hidden(size, mean, pools):
    # Keep count as well as total: an optional member changes both sides
    # of the mean equation. Ignoring overlap here enlarges the feasible set,
    # so a failed match still proves the lower bound.
    groups = []
    for pool in pools:
        values = {it.value for it in pool if it.occupied_cells == size}
        if values:
            groups.append((values, any(it.occupied_cells != size for it in pool)))
    sums = {(0, 0)}
    ceiling = mean_totals(mean, len(groups)).stop
    for values, optional in groups:
        if len(sums)*len(values) > 100000:
            return False
        added = {(n+1, s+v) for n,s in sums for v in values if s+v < ceiling}
        sums = sums | added if optional else added
    return not any(n and s in mean_totals(mean, n) for n,s in sums)


class MeanSampler:
    def __init__(self, pools, item_weight, rng, observed_count):
        self.rng = rng
        self.by_value = {}
        for key, pool in pools.items():
            shapes = defaultdict(list)
            weights = slot_weights(pool, item_weight, observed=key < observed_count)
            for it, weight in zip(pool, weights):
                if weight:
                    shapes[it.rows, it.cols].append((it, weight))
            for shape, items in shapes.items():
                total = sum(weight for _, weight in items)
                values = defaultdict(list)
                for it, weight in items:
                    values[it.value].append((it, weight/total))
                self.by_value[key, shape] = values
        self.cache = {}
        self.group_cache = {}
        self.group_states = 0

    def exact_group(self, keys, mean):
        """Return prior mass and a sampler conditional on the entire group sum."""
        if (keys, mean) in self.group_cache:
            return self.group_cache[keys, mean]
        if self.group_states >= 40000:
            return None
        groups = [self.by_value[key] for key in keys]
        lo = [0]*(len(keys)+1)
        hi = lo.copy()
        for i in reversed(range(len(keys))):
            lo[i] = lo[i+1]+min(groups[i])
            hi[i] = hi[i+1]+max(groups[i])
        class Limit(Exception):
            pass

        @lru_cache(None)
        def branches(i, total):
            self.group_states += 1
            if i == len(keys):
                return (), [float(total == 0)]
            if self.group_states > 40000 or branches.cache_info().misses > 12000:
                raise Limit
            options, weights = [], []
            for value, items in groups[i].items():
                rest = total-value
                if not lo[i+1] <= rest <= hi[i+1]:
                    continue
                mass = branches(i+1, rest)[1][-1]
                if mass:
                    for item, weight in items:
                        options.append(item)
                        weights.append(weight*mass)
            return options, list(accumulate(weights)) or [0.0]

        targets = mean_totals(mean, len(keys))
        try:
            cdf = list(accumulate(branches(0, v)[1][-1] for v in targets))
        except Limit:
            branches.cache_clear()
            self.group_cache[keys, mean] = None
            return None
        def sample():
            total = targets[bisect_right(cdf, self.rng.random()*cdf[-1])]
            result = []
            for i in range(len(keys)):
                items, weights = branches(i, total)
                item = items[bisect_right(weights, self.rng.random()*weights[-1])]
                result.append(item)
                total -= item.value
            return result
        result = (cdf[-1] if cdf else 0.0), sample
        self.group_cache[keys, mean] = result
        return result

    def condition(self, members, mean):
        """Redraw up to two slots exactly; return their evidence and replacements.

        Other slots retain their prior draws. A zero weight excludes a combination
        that cannot reach the clue, including one with no members at all.
        """
        if not members:
            return 0.0, ()
        slots = sorted(members, key=lambda m: (len(self.by_value[m[2]]), m[2]))
        group = self.exact_group(tuple(m[2] for m in slots), mean)
        if group is not None:
            mass, draw = group
            return (mass, zip(slots, draw())) if mass else (0.0, ())
        slots.reverse()
        pivots = slots[:2]
        remainder = sum(it.value for _, it, _ in slots[2:])
        targets = mean_totals(mean, len(slots))
        keys = tuple(m[2] for m in pivots)
        cache_key = (keys, targets.start-remainder, targets.stop-remainder)
        if cache_key not in self.cache:
            options = []
            weights = []
            first = self.by_value[keys[0]]
            for target in targets:
                need = target-remainder
                if len(keys) == 1:
                    for it, w in first.get(need, ()):
                        options.append((it,))
                        weights.append(w)
                else:
                    for value, group in self.by_value[keys[1]].items():
                        for a, wa in first.get(need-value, ()):
                            for b, wb in group:
                                options.append((a, b))
                                weights.append(wa*wb)
            self.cache[cache_key] = options, list(accumulate(weights))
        options, cdf = self.cache[cache_key]
        if not options:
            return 0.0, ()
        choice = options[bisect_right(cdf, self.rng.random()*cdf[-1])]
        return cdf[-1], zip(pivots, choice)


def packed_hidden_draws(solid_mask, pool, catalog, min_cells, max_cells, rng, markers):
    """Sample hidden rectangles in a densely revealed, row-major packed board.

    Weight each legal packing by its original catalog mass. Conditioning every
    single hidden draw on S/Z without this factor heavily favors long, rare tails.
    """
    rows, cols = solid_mask.shape
    occupied = sum(1 << i for i, v in enumerate(solid_mask.flat) if v)
    by_shape = defaultdict(list)
    marker_bits = {}
    shape_weights = defaultdict(list)
    denominators = {-1: sum(catalog.item_weight(it) for it in catalog.items)}
    for source, (r,c,items) in markers.items():
        marker_bits[1 << (r*cols+c)] = source
        weights = slot_weights(items, catalog.item_weight, observed=True)
        denominators[source] = sum(weights)
        for it, weight in zip(items, weights):
            if weight:
                by_shape[source,it.rows,it.cols].append(it)
                shape_weights[source,it.rows,it.cols].append(weight)
    for it in pool:
        weight = catalog.item_weight(it)
        if weight:
            by_shape[-1,it.rows,it.cols].append(it)
            shape_weights[-1,it.rows,it.cols].append(weight)
    anchors = sum(marker_bits)
    cdfs = {shape: list(accumulate(weights)) for shape, weights in shape_weights.items()}
    rectangles = [[] for _ in range(rows*cols)]
    for i, options in enumerate(rectangles):
        r, c = divmod(i, cols)
        for key, cdf in cdfs.items():
            source,h,w = key
            if r+h <= rows and c+w <= cols:
                mask = sum(((1 << w)-1) << (i+j*cols) for j in range(h))
                covered = mask & anchors
                if not mask & occupied and ((source == -1 and not covered) or
                                            marker_bits.get(covered) == source):
                    options.append((mask, key, cdf[-1]/denominators[source]))

    class PackingLimit(Exception):
        pass

    @lru_cache(None)
    def branches(free):
        if branches.cache_info().misses > 12000:
            raise PackingLimit
        i = (free & -free).bit_length()-1
        options, weights = [], []
        for mask, shape, prob in rectangles[i]:
            if free & mask == mask:
                rest = free ^ mask
                mass = prob*(branches(rest)[1][-1] if rest else 1)
                if mass:
                    options.append((rest, shape))
                    weights.append(mass)
        return options, list(accumulate(weights)) or [0.0]

    ends, weights = [], []
    for end in range(max(min_cells, (occupied | anchors).bit_length()), max_cells+1):
        free = ((1 << end)-1) ^ occupied
        try:
            mass = branches(free)[1][-1] if free else 1
        except PackingLimit:
            branches.cache_clear()
            return None
        # Discrete analogue of the existing triangular box-size prior.
        mode = min(max_cells, max(min_cells, 110))
        area_prior = min((end-min_cells+1)/(mode-min_cells+1),
                         (max_cells-end+1)/(max_cells-mode+1))
        if mass > 0 and math.isfinite(mass):
            ends.append((end, free))
            weights.append(mass*area_prior)
    if not ends:
        return None
    cdf = list(accumulate(weights))

    def draw():
        end, free = ends[bisect_right(cdf, rng.random()*cdf[-1])]
        items = []
        revealed = {}
        while free:
            options, weights = branches(free)
            free, shape = options[bisect_right(weights, rng.random()*weights[-1])]
            item_cdf = cdfs[shape]
            it = by_shape[shape][bisect_right(item_cdf, rng.random()*item_cdf[-1])]
            if shape[0] == -1:
                items.append(it)
            else:
                revealed[shape[0]] = it
        return end, items, revealed
    return draw
