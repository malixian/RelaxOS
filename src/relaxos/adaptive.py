"""Pure scheduling policy; no GPU imports or CUDA side effects."""

import math


class GraphCost:
    """Same conservative feature model used by the physical-call lease adapter."""

    def __init__(self, coefficients=(.067385535, 0, .719550527, .842574568), residual=.028936028):
        if len(coefficients) != 4 or any(not math.isfinite(x) or x < 0 for x in coefficients):
            raise ValueError('Expected four nonnegative finite coefficients')
        if not math.isfinite(residual) or residual < 0:
            raise ValueError('Invalid residual')
        self.coefficients = tuple(coefficients)
        self.residual = residual
        self.factor = 1.0

    def predict(self, atoms, edges, angles):
        values = (atoms, edges, angles)
        if any(not math.isfinite(x) or x < 0 for x in values):
            raise ValueError('Invalid graph features')
        features = (1, atoms / 512, edges / 10000, angles / 10000)
        return self.factor * (1.25 * (sum(a*b for a, b in zip(features, self.coefficients))
                                     + self.residual) + .25)

    def observe(self, predicted, observed):
        if not all(math.isfinite(x) and x > 0 for x in (predicted, observed)):
            raise ValueError('Invalid memory observation')
        # Never lower the safety factor based on a cheaper subsequent structure.
        self.factor *= max(1, observed / predicted)


def plan_cohort(items, budget_gib, model, atom_ceiling=None):
    """Pack a prefix conservatively using worst graph density in a short lookahead.

    Cohorts contain up to four atom budgets, allowing native inflight refill.
    max_atoms bounds simultaneous real atoms, not structures. An unfit first
    structure returns None so the controller can reduce concurrency or fail.
    """
    if not math.isfinite(budget_gib) or budget_gib <= 0:
        raise ValueError('Invalid batch memory budget')
    if not items:
        return None
    # Bounded lookahead keeps scheduling overhead independent of dataset length.
    candidates = items[:64]
    for item in candidates:
        n = item['natoms']
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError('natoms must be a positive integer')
        model.predict(n, item['edges'], item['angles'])
    base = model.predict(0, 0, 0)
    if budget_gib < base:
        return None
    cap, edge_density, angle_density, accepted = 0, 0, 0, []
    for candidate in candidates:
        prefix = accepted+[candidate]
        e = max(x['edges']/x['natoms'] for x in prefix)
        a = max(x['angles']/x['natoms'] for x in prefix)
        slope = model.predict(1, e, a)-base
        total = sum(x['natoms'] for x in prefix)
        new_cap = total if slope == 0 else math.floor((budget_gib-base)/slope)
        if atom_ceiling is not None:
            new_cap = min(new_cap, int(atom_ceiling))
        if new_cap < max(x['natoms'] for x in prefix):
            break
        cap, edge_density, angle_density = min(new_cap, total), e, a
        accepted = prefix
    if not accepted:
        return None
    chosen, atoms = [], 0
    for item in accepted:
        if item['natoms'] > cap or atoms + item['natoms'] > cap * 4:
            break
        chosen.append(item)
        atoms += item['natoms']
    return dict(items=chosen, max_atoms=cap, budget_gib=budget_gib,
                predicted_gib=model.predict(cap, cap*edge_density, cap*angle_density))


class RefillPolicy:
    """Tune steps between refill checks, applied to the next completed cohort."""

    def __init__(self):
        self.frequency = 1

    def update(self, refill_fraction, occupancy, pressure):
        if not 0 <= refill_fraction <= 1 or not 0 <= occupancy <= 1:
            raise ValueError('Invalid refill feedback')
        if pressure or (refill_fraction > .1 and occupancy > .8):
            self.frequency = min(16, self.frequency * 2)
        elif occupancy < .7:
            self.frequency = max(1, self.frequency // 2)
        return self.frequency


class PoolPolicy:
    """A conservative, one-worker-at-a-time throughput hill climb."""

    def __init__(self, ceiling):
        if ceiling < 1:
            raise ValueError('Invalid pool ceiling')
        self.ceiling = ceiling
        self.active = 1
        self.best_rate = None
        self.growing = True
        self.settled = 0

    def observe(self, rate, memory_available, tail=False, pressure=False):
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('Invalid throughput observation')
        if pressure:
            self.active = max(1, self.active - 1)
            self.growing = False
            self.settled = 0
            self.best_rate = rate
            return self.active
        if not self.growing:
            self.settled += 1
            if self.settled >= 5 and memory_available and not tail:
                self.growing = True
                self.settled = 0
                self.best_rate = None
        if self.growing and self.best_rate is not None and rate < self.best_rate * .95:
            self.active = max(1, self.active - 1)
            self.growing = False
            self.settled = 0
        elif self.growing and self.best_rate is not None and rate < self.best_rate * 1.03:
            # A noisy or marginal improvement does not justify another resident model.
            self.growing = False
            self.settled = 0
        self.best_rate = max(rate, self.best_rate or 0)
        if not memory_available:
            self.growing = False
        if self.growing and memory_available and not tail and self.active < self.ceiling:
            self.active += 1
        if self.active >= self.ceiling:
            self.growing = False
        return self.active
