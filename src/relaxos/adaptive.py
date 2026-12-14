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

    def observe(self, predicted, observed, *, dispatch_factor=None):
        if dispatch_factor is None:
            dispatch_factor = self.factor
        if not all(math.isfinite(x) and x > 0 for x in (predicted, observed, dispatch_factor)):
            raise ValueError('Invalid memory observation')
        # Concurrent predictions can use the same, now stale, safety factor.
        # Apply each observation to its own baseline exactly once.
        self.factor = max(self.factor, dispatch_factor * (observed / predicted))


def bootstrap_capacity(*,free,resident,predicted,observed,context,ceiling,useful_workers):
    """Bound early staffing by guarded graph peaks and observed CUDA overhead.

    GraphCost already includes its prediction margin; do not multiply that margin
    a second time. The measured peak receives a separate 25% uncertainty margin.
    """
    values=(free,resident,predicted,observed,context)
    if any(not math.isfinite(x) or x<0 for x in values) or ceiling<1 or useful_workers<1:
        raise ValueError('Invalid bootstrap observations')
    per_worker=max(predicted,observed*1.25)+context+.25
    return max(1,min(ceiling,useful_workers,math.floor((free+resident)/per_worker)))


def _item_bound(items,model):
    """Fractional knapsack upper bound: every crystal is available at most once."""
    base=model.predict(0,0,0)
    ranked=sorted(((model.predict(x['natoms'],x['edges'],x['angles'])-base)/x['natoms'],
                   x['natoms']) for x in items)[::-1]
    def bound(atoms):
        cost=base
        for density,count in ranked:
            take=min(atoms,count)
            cost+=take*density;atoms-=take
            if atoms<=0:break
        return cost
    return bound


def forecast_cohort_peak(items,atom_cap,slots,model,lookahead=256):
    """Operational staffing forecast over planned contiguous candidate windows.

    It forecasts initial graphs, not future relaxed geometries or a hard VRAM
    limit. Runtime leases remain responsible for every actual model call.
    """
    if not items or atom_cap<1 or slots<1 or lookahead<1:
        raise ValueError('Invalid staffing forecast')
    width=min(lookahead,math.ceil(len(items)/slots))
    return max(_item_bound(items[i:i+width],model)(atom_cap) for i in range(0,len(items),width))


def plan_cohort(items, budget_gib, model, atom_ceiling=None,cohort_batches=4,lookahead=64,bound_items=False):
    """Pack a prefix conservatively using worst graph density in a short lookahead.

    Cohorts contain up to four atom budgets, allowing native inflight refill.
    max_atoms bounds simultaneous real atoms, not structures. An unfit first
    structure returns None so the controller can reduce concurrency or fail.
    """
    if not math.isfinite(budget_gib) or budget_gib <= 0:
        raise ValueError('Invalid batch memory budget')
    if not isinstance(cohort_batches,int) or cohort_batches<1 or not isinstance(lookahead,int) or lookahead<1:
        raise ValueError('Invalid cohort limits')
    if not items:
        return None
    # Bounded lookahead keeps scheduling overhead independent of dataset length.
    candidates = items[:lookahead]
    for item in candidates:
        n = item['natoms']
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError('natoms must be a positive integer')
        model.predict(n, item['edges'], item['angles'])
    base = model.predict(0, 0, 0)
    if budget_gib < base:
        return None
    if bound_items:
        accepted=candidates
        while accepted:
            bound=_item_bound(accepted,model)
            lo,hi=0,sum(x['natoms'] for x in accepted)
            if atom_ceiling is not None:hi=min(hi,int(atom_ceiling))
            while lo<hi:
                middle=(lo+hi+1)//2
                if bound(middle)<=budget_gib:lo=middle
                else:hi=middle-1
            cap=lo
            invalid=next((i for i,x in enumerate(accepted) if x['natoms']>cap),None)
            if invalid is None:break
            if invalid==0:
                if len(accepted)==1:return None
                accepted=accepted[:1]
            else:accepted=accepted[:invalid]
        chosen=[];atoms=0
        for item in accepted:
            if atoms+item['natoms']>cap*cohort_batches:break
            chosen.append(item);atoms+=item['natoms']
        return dict(items=chosen,max_atoms=cap,budget_gib=budget_gib,predicted_gib=bound(cap))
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
        if item['natoms'] > cap or atoms + item['natoms'] > cap * cohort_batches:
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
