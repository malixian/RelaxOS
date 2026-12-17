"""Profile-seeded scheduling at drained cohort boundaries, without GPU imports."""
import math


def resident_growth(worker, residents, graph_gib, atoms):
    """Extra GiB above this PID's current reservation at a drained barrier.

    Cache held by a different process cannot satisfy this worker's allocations.
    A missing or trimmed PID gets no credit from an old worker report.
    """
    resident = residents.get(worker['process'].pid, 0.)
    ratio = atoms / worker.get('last_atoms', atoms)
    allocated = worker.get('last_allocated_gib', 0.)
    # GraphCost already includes its own margin. For a larger shape, allow
    # the cache to grow with it even when the live tensor peak fits today.
    # A parked worker may have last run at a smaller cap than its peers.
    required = max(graph_gib, 1.25 * allocated * max(1., ratio), resident * ratio)
    return max(0., required - resident)


class BatchMonitor:
    """Weigh fill by dispatched capacity and refill time by worker seconds."""

    def __init__(self):
        self.atoms = self.capacity = self.calls = 0
        self.seconds = self.refill_seconds = 0.

    def add(self, cap, metrics, seconds):
        calls = metrics.get('model_calls', 0)
        if calls <= 0:
            return
        capacity = cap * calls
        self.calls += calls
        self.capacity += capacity
        self.atoms += metrics.get('atom_steps', capacity * metrics.get('occupancy', 1))
        self.refill_seconds += metrics.get('refill_fraction', 0) * seconds
        self.seconds += seconds

    @property
    def fill(self):
        return min(1., self.atoms / self.capacity) if self.capacity else 1.

    @property
    def mean_atoms(self):
        return self.atoms / max(1, self.calls)

    @property
    def refill_cost(self):
        return self.refill_seconds / self.seconds if self.seconds else 0.


class JointScheduler:
    """Rank feasible neighbors, then accept or undo a single measured change.

    Predictions only order trials. The pool still checks memory before staffing
    and dispatch, and the lease server admits the live graph on every forward.
    """

    def __init__(self, performance, *, match_supply=False):
        self.match_supply = match_supply
        self.profile = performance
        self.observed = {}
        self.blocked = set()
        self.transient_peak = False
        self.reset()

    def reset(self):
        self.trial = None
        self.refill = 1
        self.proposals = []

    def choose(self, ceiling, remaining, budget, graph_peak, startup):
        """Prefer comparable measured relaxation points to pure inference peaks."""
        measured, static = [], []
        candidates = self.profile.points
        if self.match_supply:
            # A validated production trial can sit between two calibration rows.
            # Keep interpolation available for subsequent online adjustments.
            candidates = set(candidates).union(
                key for key in self.profile.history if self.profile.predict(*key) is not None)
        for workers, atoms in candidates:
            if (workers > ceiling or workers * atoms > remaining
                    or not self.profile.allowed(workers, atoms)):
                continue
            # Keep automatic choices consistent with the bootstrap supply cap.
            if self.match_supply and workers > math.ceil(remaining/(4*atoms)):
                continue
            key = workers, atoms
            estimate = self.profile.history.get(key) or self.profile.predict(*key)
            memory = max(estimate.memory, workers * (startup + graph_peak(atoms)))
            if memory > budget:
                continue
            # Enough work to keep refill effective, even in a short job.
            supply = min(1., remaining / (4 * workers * atoms))
            score = estimate.rate * math.sqrt(supply)
            group = measured if key in self.profile.history else static
            group.append((score, -memory, key))
        options = measured or static
        if not options:
            return None
        best = max(x[0] for x in options)
        # Break near ties by headroom instead of adding more processes.
        return max((mem, rate, key) for rate, mem, key in options if rate >= .97*best)[2]

    def _trial(self, p, rate, target, reason):
        self.trial = (p.active, p.atoms, self.refill, rate, False)
        p.active, p.atoms, self.refill = target
        p.reason = reason

    def observe(self, p, rate, *, fill, refill_cost, tail, allow_worker, headroom,
                remaining, cold_seconds, atom_limit=None, mean_atoms=None, constrained=False,
                growth_gib=None):
        if not math.isfinite(rate) or rate <= 0 or not (0 <= fill <= 1 and 0 <= refill_cost <= 1):
            raise ValueError('Invalid scheduler measurements')
        self.proposals = []
        key = p.active, p.atoms, self.refill
        if tail:
            self.trial = None
            p.reason = 'tail'
            return
        if constrained:
            # The requested shape did not actually run. Do not credit its rate
            # or make a decision on an outstanding trial until it does.
            p.reason = 'limited'
            return
        self.observed[key] = .5 * self.observed.get(key, rate) + .5 * rate
        if self.trial:
            workers, atoms, refill, previous, weak = self.trial
            if rate < previous * 1.02:
                if not weak:
                    self.trial = workers, atoms, refill, previous, True
                    p.reason = 'confirm'
                else:
                    self.blocked.add(key)
                    p.active, p.atoms, self.refill = workers, atoms, refill
                    self.trial = None
                    p.reason = 'rollback'
                return
            self.trial = None
            p.reason = 'accepted'
        # More frequent checks only help if we were skipping refill opportunities.
        if fill < .70 and self.refill > 1:
            self.refill = 1
            p.reason = 'refill_now'
            return
        if refill_cost > .10 and fill > .80 and self.refill < 8:
            target = p.active, p.atoms, self.refill * 2
            if target not in self.blocked:
                self._trial(p, rate, target, 'probe_refill')
                return
        if fill < .70:
            target = p.active, max(p.min_atoms, int(.8*p.atoms)), self.refill
            if target != key and target not in self.blocked:
                self._trial(p, rate, target, 'probe_smaller_batch')
                return
            p.reason = 'low_fill'
            return

        # Estimate marginal speed using the static surface around the *effective*
        # batch. Re-anchor at the current relaxation rate, not raw MLIP speed.
        effective = mean_atoms if mean_atoms is not None else p.atoms*fill
        base = self.profile.predict(p.active, effective)
        if base is None:
            # At the smallest profiled batch, any imperfect fill can put us
            # below the interpolation range. Compare nominal shapes instead.
            effective = p.atoms
            base = self.profile.predict(p.active, effective)
        upper = min(p.max_atoms, math.ceil(1.25*p.atoms))
        if atom_limit is not None:
            upper = min(upper, atom_limit)
        options = []
        if allow_worker and p.active < p.ceiling:
            options.append((p.active+1, p.atoms, 'workers'))
        if upper > p.atoms:
            options.append((p.active, upper, 'atoms'))
        for workers, atoms, axis in options:
            target = workers, atoms, self.refill
            if (target in self.blocked or remaining < 2*workers*atoms
                    or not self.profile.allowed(workers, atoms)):
                continue
            est = self.profile.predict(workers, effective*atoms/p.atoms)
            proposed = self.profile.predict(workers, atoms)
            current = self.profile.predict(p.active, p.atoms)
            if not all((base, est, current, proposed)):
                continue
            extra = max(0., proposed.memory-current.memory)
            if growth_gib is not None and axis in growth_gib:
                # A static worker delta includes a fresh CUDA context, which
                # is already resident for a parked or prewarmed process.
                live = growth_gib[axis]
                extra = live if axis == 'workers' else max(extra, live)
            if extra > headroom:
                continue
            projected = self.observed.get(target, rate*est.rate/base.rate)
            gain = projected-rate
            if gain < .02*rate:
                continue
            if axis == 'workers' and cold_seconds:
                # Even at 100 remaining steps per atom a cold launch must pay off.
                if remaining*100*(1/rate - 1/projected) <= cold_seconds:
                    continue
            self.proposals.append(dict(axis=axis, workers=workers, atoms=atoms,
                                       gain=gain, extra_gib=extra, score=gain/max(.25,extra)))
        if self.proposals:
            pick = max(self.proposals, key=lambda x: x['score'])
            self._trial(p, rate, (pick['workers'], pick['atoms'], self.refill), 'probe_'+pick['axis'])
        else:
            p.reason = 'hold'
