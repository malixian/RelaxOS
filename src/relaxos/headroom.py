"""Per-board soft memory target for decisions at drained wave boundaries."""
import math


class MemoryGuard:
    """Back off quickly on uncertain peaks and recover only with measurements.

    Positive prediction errors are summed across simultaneous workers. The
    sampled peak minus the drained usage can reflect those same allocations,
    so reserve the larger signal once. Live lease checks remain authoritative.
    """

    def __init__(self, adaptive=False):
        self.adaptive = adaptive
        self.limit = .85
        self.stable = 0
        self.samples = 0
        self.undercount = 0.

    @property
    def growth_limit(self):
        return round(self.limit - .05, 8)

    def room(self, snap, high):
        return min(snap['free_budget_gib'], self.limit * snap['total_gib'] - high)

    def record(self, predicted, observed):
        if self.adaptive and observed and math.isfinite(observed) and observed > 0:
            self.undercount += max(0., observed - predicted)
            self.samples += 1

    def update(self, snap, high, pressure, jobs):
        if not self.adaptive:
            return {}
        total = snap['total_gib']
        swing = max(0., high - snap['used_gib'])
        # Allow 1% of board capacity for noise. Keep a gap below the 88%
        # lease throttle even after a long sequence of predictable waves.
        error = max(swing, self.undercount) / total
        stressed = pressure or high >= .88 * total
        if stressed or error > .01:
            ceiling = .80 if stressed else .85
            self.limit = min(self.limit, ceiling, max(.75, .86 - error))
            self.stable = 0
        elif self.samples == jobs and high < self.limit * total:
            self.stable += 1
            if self.stable >= 3:
                self.limit = min(.87, self.limit + .01)
        else:
            self.stable = 0
        data = dict(limit=self.limit, growth_limit=self.growth_limit, stable_waves=self.stable,
                    undercount_gib=self.undercount, peak_swing_gib=swing, samples=self.samples)
        self.samples = 0
        self.undercount = 0.
        return dict(guard=data)
