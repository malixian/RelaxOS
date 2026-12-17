"""Opt-in elastic scheduling at safe cohort boundaries, backed by runtime leases."""
import math
import time
from statistics import median

from .adaptive import plan_cohort, forecast_cohort_peak
from .headroom import MemoryGuard
from .joint import BatchMonitor, JointScheduler, resident_growth
from .pool import AdaptivePool
from .standby import Standby


class ElasticPolicy:
    """Explore one parameter at a time. Pressure always overrides exploration."""

    def __init__(self, workers, atoms, ceiling, *, adaptive_guard=False):
        if any(type(x) is not int or x < 1 for x in (workers, atoms, ceiling)):
            raise ValueError('Positive integer capacities required')
        self.active = min(workers, ceiling)
        self.ceiling = ceiling
        self.guard = MemoryGuard(adaptive_guard)
        self.atoms = atoms
        self.max_atoms = atoms * 2
        self.min_atoms = max(1, atoms // 2)
        self.pressure_level = 0
        self.trial = None
        self.cooldown = 0
        self.axis = 'workers'
        self.reason = 'initial'

    def observe(self, rate, utilization, fits, tail=False, pressure=False):
        if not math.isfinite(rate) or rate <= 0 or not math.isfinite(utilization) or utilization < 0:
            raise ValueError('Invalid elastic feedback')
        level = 2 if utilization >= .9 else int(pressure or utilization >= self.guard.limit)
        if level > self.pressure_level:
            self.pressure_level = level
            self.active = max(1, math.floor(self.active * (.7 if level == 2 else .85)))
            self.atoms = max(self.min_atoms, int(.8 * self.atoms))
            self.cooldown, self.trial, self.axis = 1, None, 'workers'
            self.reason = 'pressure'
            return
        if self.pressure_level and (level or utilization >= self.guard.growth_limit):
            self.reason = 'hold_pressure'
            return
        self.pressure_level = 0
        if self.cooldown:
            self.cooldown -= 1
            self.reason = 'cooldown'
            return
        if self.trial:
            old_workers, old_atoms, previous, weak = self.trial
            if rate < 1.02 * previous:
                if not weak:
                    self.trial = (old_workers, old_atoms, previous, True)
                    self.reason = 'confirm'
                    return
                self.active, self.atoms = old_workers, old_atoms
                self.axis = 'atoms' if self.axis == 'workers' else 'workers'
                self.cooldown = int(self.axis == 'workers')
                self.trial = None
                self.reason = 'rollback'
                return
            self.trial = None
        if tail or not fits or utilization >= self.guard.growth_limit:
            self.reason = 'tail' if tail else 'headroom'
            return
        old = (self.active, self.atoms, rate, False)
        if self.axis == 'workers' and self.active < self.ceiling:
            self.active += 1
        elif self.atoms < self.max_atoms:
            self.axis = 'atoms'
            self.atoms = min(self.max_atoms, math.ceil(1.25 * self.atoms))
        else:
            self.reason = 'ceiling'
            return
        self.trial = old
        self.reason = 'probe_' + self.axis


class ElasticPool(AdaptivePool):
    """Use a profiled start, reversible trials and pressure-sensitive dispatch.

    Requires a dynamically registered lease server with elastic gating enabled.
    The cohort planner can lower the requested atom target for dense structures.
    """

    waves = 1
    tune_refill = False

    def __init__(self, *args, initial_workers=10, initial_atoms=512, max_standby=0,
                 performance=None, adaptive_guard=False, **kwargs):
        super().__init__(*args, **kwargs)
        if type(max_standby) is not int or max_standby < 0:
            raise ValueError('Expected a nonnegative standby limit')
        self.standby = Standby(self, max_standby) if max_standby else None
        self.policy = ElasticPolicy(initial_workers, initial_atoms, self.ceiling,
                                    adaptive_guard=adaptive_guard)
        self.cohort_batches, self.lookahead, self.bound_items = 12, 512, True
        self.rates = []
        self.work = 0
        self.reservation = 0.0
        self.joint = JointScheduler(performance) if performance is not None else None
        self.monitor = BatchMonitor()
        self.worker_growth = {}

    def _start(self):
        started = time.perf_counter()
        super()._start()
        self.first_start_seconds = time.perf_counter()-started

    def _wait_in_wave(self, busy, pending, snapshot, pressure):
        if self.standby is None:
            return super()._wait_in_wave(busy, pending, snapshot, pressure)
        return self.standby.poll(busy, pending, snapshot, pressure)

    def _epoch(self, pending, active, atom_target, output):
        if self.standby is None:
            return super()._epoch(pending, active, atom_target, output)
        self.standby.begin()
        try:
            result = super()._epoch(pending, active, atom_target, output)
            self.standby.drain()
            return result
        finally:
            self.standby.cancel()

    def _save_result(self, worker, message, plan, output):
        pressure = super()._save_result(worker, message, plan, output)
        metrics = message['result'].get('metrics', {})
        self.policy.guard.record(plan['predicted_gib'], metrics.get('peak_allocated_gib'))
        if self.policy.guard.adaptive and metrics.get('num_alloc_retries'):
            pressure = True
        if self.joint:
            self.monitor.add(plan['max_atoms'], metrics, message['seconds'])
            self.remaining_atoms -= sum(x['natoms'] for x in plan['items'])
            worker['last_atoms'] = plan['max_atoms']
            worker['last_allocated_gib'] = metrics.get('peak_allocated_gib') or 0.
        work = metrics.get('atom_steps') or sum(x['natoms'] for x in plan['items'])
        self.work += work
        self.rates.append(work / max(1e-6, message['seconds']))
        return pressure

    def _grow(self, target, per_worker, probe, config):
        # The first model has already been measured. Subsequent groups start
        # only at idle barriers, within a conservative simultaneous-start budget.
        while len(self.workers) < target:
            snapshot = self.resource.snapshot()
            room = snapshot['free_budget_gib']
            if self.policy.guard.adaptive:
                room = self.policy.guard.room(snapshot, snapshot['used_gib'])
            count = min(target-len(self.workers), 4, int(room // per_worker))
            if count < 1:
                break
            group = [self._launch() for _ in range(count)]
            for worker in group:
                self._await_ready(worker)
                self.emit('ready', rank=worker['rank'], pid=worker['process'].pid,
                          startup_gib=self.startup_gib)
            after = self.resource.snapshot()
            self.startup_gib = max(self.startup_gib,
                                   (after['used_gib'] - snapshot['used_gib']) / count)
            if after['free_budget_gib'] < count * config['predicted_gib']:
                raise RuntimeError('Insufficient memory for safe group warmup')
            for w in group:
                if w['supports_profile']:
                    w['pipe'].send(dict(operation='profile', items=probe,
                                        config=dict(config, _profile_steps=1)))
            for w in group:
                if w['supports_profile']:
                    if not w['pipe'].poll(self.timeout):
                        raise TimeoutError('Elastic warmup timed out')
                    response = self._receive(w)
                    if response['event'] != 'profiled':
                        raise RuntimeError('Invalid warmup response')
                    self.emit('profiled', rank=w['rank'], seconds=response['seconds'],
                              memory=response['memory'])
            per_worker = max(per_worker, self.startup_gib + config['predicted_gib'] * 1.25)

    def _seed(self, pending, snap):
        from functools import lru_cache
        p = self.policy
        self.remaining_atoms = sum(x['natoms'] for x in pending)
        budget = p.guard.room(snap, snap['used_gib'])
        window = pending[:self.lookahead]

        @lru_cache(None)
        def peak(cap):
            return forecast_cohort_peak(window, cap, 1, self.model, lookahead=self.lookahead)

        pair = self.joint.choose(self.ceiling, self.remaining_atoms, budget + self.startup_gib,
                                 peak, self.startup_gib)
        if pair:
            p.active, p.atoms = pair
            # Keep nominal targets inside the measured batch domain so trials
            # can resume after pressure subsides. Dispatch can still pack less.
            floor = min(b for _, b in self.joint.profile.points)
            p.min_atoms, p.max_atoms = max(floor, p.atoms//2), p.atoms*2
        else:
            p.active = 1
            p.atoms = max(pending[0]['natoms'], p.min_atoms)
        self.emit('profile_choice', workers=p.active, atoms=p.atoms,
                  source=('fallback' if not pair else 'history' if pair in self.joint.profile.history
                          else 'static'), headroom_gib=budget, profile=self.joint.profile.gpu)

    def _worker_increment(self, snap, forecast, cold):
        """Forecast only storage missing from the next active set."""
        p = self.policy
        hot = p.active < len(self.workers)
        residents = snap['residents']
        # The model adapter requests 10% additional credit before live graphs.
        graph = 1.10 * forecast
        active_growth = sum(resident_growth(w, residents, graph, p.atoms)
                            for w in self.workers[:p.active])
        if hot:
            candidate = self.workers[p.active]
            resident = residents.get(candidate['process'].pid, 0.)
            # Reuse a parked production worker even with max_standby=0.
            # Its context and cache have already been counted on the board.
            extra = .5 + resident_growth(candidate, residents, graph, p.atoms)
        else:
            resident = 0.
            extra = max(cold, self.startup_gib + .5 + graph)
        return dict(reuse_worker=hot, candidate_resident_gib=resident,
                    active_growth_gib=active_growth, worker_increment_gib=extra+active_growth)

    def _adjust(self, rate, snap, high, fits, pressure, tail, pending, jobs):
        p = self.policy
        used = high / snap['total_gib']
        if not self.joint:
            p.observe(rate, used, fits, tail=tail, pressure=pressure)
            return {}
        joint = self.joint
        previous = joint.refill
        mon = self.monitor
        limited = jobs < p.active or mon.capacity < .98 * p.atoms * mon.calls
        headroom = p.guard.room(snap, high)
        growth = {}
        if 'worker_increment_gib' in self.worker_growth:
            growth['workers'] = self.worker_growth['worker_increment_gib']
        # Freeze on an isolated cache spike only if it cleared at the barrier.
        # The live lease gate, sustained pressure and repeated peaks still win.
        transient = (p.guard.limit <= used < .88
                     and snap['used_gib'] < p.guard.growth_limit * snap['total_gib']
                     and not (pressure or p.pressure_level or p.cooldown or joint.transient_peak))
        joint.transient_peak = transient
        if transient:
            joint.proposals = []
            p.reason = 'hold_peak'
        elif pressure or used >= p.guard.limit or p.pressure_level or p.cooldown:
            joint.reset()
            p.observe(rate, used, False, tail=tail, pressure=pressure)
        else:
            upper = min(p.max_atoms, math.ceil(1.25*p.atoms))
            if not tail and used < p.guard.growth_limit and upper > p.atoms:
                required = forecast_cohort_peak(pending[:self.lookahead*p.active], upper,
                                                 p.active, self.model, lookahead=self.lookahead)
                growth['atoms'] = sum(resident_growth(w, snap['residents'], 1.10*required, upper)
                                      for w in self.workers[:p.active])
            else:
                upper = p.atoms
            joint.observe(p, rate, fill=self.monitor.fill, refill_cost=self.monitor.refill_cost,
                          mean_atoms=mon.mean_atoms if mon.calls else None, constrained=limited,
                          tail=tail, allow_worker=fits and used < p.guard.growth_limit, headroom=headroom,
                          growth_gib=growth,
                          remaining=self.remaining_atoms, atom_limit=upper,
                          cold_seconds=0. if p.active < len(self.workers) else self.cold_seconds)
        return dict(fill=self.monitor.fill, mean_batch=self.monitor.mean_atoms,
                    refill_cost=self.monitor.refill_cost, refill=previous,
                    next_refill=joint.refill, proposals=joint.proposals, limited=limited,
                    headroom_gib=headroom, growth_gib=growth, **self.worker_growth)

    def _startup_capacity(self, target, room, per_worker, residents):
        return min(target, 1 + int(room / per_worker))

    def _schedule(self, pending, output):
        p = self.policy
        snap = self.resource.snapshot()
        if self.joint:
            self._seed(pending, snap)
        target = max(p.atoms, pending[0]['natoms'])
        plan = plan_cohort(pending, max(.01, snap['free_budget_gib']), self.model,
                           atom_ceiling=target, cohort_batches=1, bound_items=True,
                           lookahead=self.lookahead if self.joint else 64)
        if not plan:
            raise RuntimeError('Insufficient budget for initial batch')
        config = dict(max_atoms=plan['max_atoms'], refill=1, predicted_gib=plan['predicted_gib'])
        first = self.workers[0]
        probe_pressure = False
        if first['supports_profile']:
            probe = self._profile(first, plan['items'], dict(config, _profile_steps=5))
            if p.guard.adaptive:
                metrics = probe.get('metrics') or {}
                p.guard.record(config['predicted_gib'], metrics.get('peak_allocated_gib'))
                probe_pressure = metrics.get('pressure') or metrics.get('num_alloc_retries')
        snap = self.resource.snapshot()
        high = max(snap['used_gib'], snap.get('peak_used_gib', 0))
        guard_event = p.guard.update(snap, high, probe_pressure or snap.get('pressure_level'), 1)
        forecast = forecast_cohort_peak(pending, target, p.active, self.model)
        per_worker = self.startup_gib + max(1.25 * first['memory']['peak_gib'], forecast) + .5
        remaining_atoms = sum(x['natoms'] for x in pending)
        useful = max(1, math.ceil(remaining_atoms / (4 * target)))
        room = p.guard.limit * snap['free_budget_gib']
        if p.guard.adaptive:
            room = min(room, max(0., p.guard.room(snap, high)))
        p.active = self._startup_capacity(min(p.active, useful), room, per_worker,
                                          snap['residents'])
        self.emit('bootstrap_target', target=p.active, predicted_peak_gib=forecast,
                  observed_peak_gib=first['memory']['peak_gib'], per_worker_gib=per_worker,
                  **guard_event)
        before_growth = time.perf_counter()
        self._grow(p.active, per_worker, plan['items'], config)
        groups = max(1, math.ceil((len(self.workers)-1)/4))
        self.cold_seconds = max(self.first_start_seconds, (time.perf_counter()-before_growth)/groups)
        p.active = len(self.workers)
        if self.standby:
            self.standby.probe, self.standby.config = plan['items'], config
            warm_peak = max(first['memory']['peak_gib'], config['predicted_gib'])
        last_throttles = 0
        while pending:
            if self.standby:
                self.standby.cost = max(per_worker, self.startup_gib + .5 +
                                        1.25 * warm_peak * self.model.factor)
            self.rates.clear()
            self.work = 0
            if self.joint:
                self.monitor = BatchMonitor()
                for w in self.workers[:p.active]:
                    w['refill'].frequency = self.joint.refill
            old_active, old_atoms = p.active, p.atoms
            n = len(pending)
            start = time.perf_counter()
            _, jobs, pressure = self._epoch(pending, p.active, p.atoms, output)
            elapsed = max(1e-9, time.perf_counter()-start)
            if not jobs:
                if p.active <= 1:
                    raise RuntimeError('Next structure exceeds single-worker budget')
                p.active -= 1
                p.trial = None
                if self.joint:
                    self.joint.reset()
                self.emit('reduce_for_memory', active=p.active)
                continue
            if hasattr(self.resource, 'update_prediction'):
                self.resource.update_prediction(self.model.factor)
            snap = self.resource.snapshot()
            high = max(snap['used_gib'], snap.get('peak_used_gib', 0))
            throttles = snap.get('throttles', 0)
            pressure |= throttles > last_throttles or bool(snap.get('pressure_level', 0))
            last_throttles = throttles
            guard_event = p.guard.update(snap, high, pressure, jobs)
            # The board already includes all hot standbys. Estimate additional
            # headroom from the worst recent allocator peak, with slow decay.
            reserved = max(w['memory']['peak_gib'] for w in self.workers[:p.active])
            self.reservation = max(self.reservation * .95, reserved)
            if pending:
                next_atoms = p.atoms
                if p.axis == 'atoms' or p.active == p.ceiling:
                    next_atoms = min(p.max_atoms, math.ceil(1.25 * p.atoms))
                forecast = forecast_cohort_peak(pending[:self.lookahead*(p.active+1)],
                                                next_atoms, p.active+1, self.model,
                                                lookahead=self.lookahead)
            per_worker = self.startup_gib + max(forecast, 1.25 * self.reservation) + .5
            increment = per_worker
            worker_trial = p.axis == 'workers' and p.active < p.ceiling
            self.worker_growth = {}
            if self.joint and worker_trial and pending:
                self.worker_growth = self._worker_increment(snap, forecast, per_worker)
                increment = self.worker_growth['worker_increment_gib']
            elif self.standby and worker_trial and p.active < len(self.workers):
                # Both the context and the actual current reservation are
                # already included in this board snapshot, even after a trim.
                hot = self.workers[p.active]
                resident = snap['residents'].get(hot['process'].pid, hot['memory']['reserved_gib'])
                increment = max(0., per_worker - self.startup_gib - resident)
            fits = (snap['free_budget_gib'] >= increment and
                    high + increment <= p.guard.limit * snap['total_gib'])
            if self.standby and worker_trial and p.active == len(self.workers):
                # Never turn a denied speculation into a blocking cold start.
                fits = False
            tail = len(pending) <= max(p.active * 8, (n - len(pending)) * .65)
            # A slow tail can erase gains suggested by typical worker speeds.
            # Bound that estimate using actual wall time across this wave.
            rate = min(median(self.rates) * jobs, self.work / elapsed)
            extra = self._adjust(rate, snap, high, fits, pressure, tail, pending, jobs)
            if self.standby:
                if p.active > old_active:
                    promoted = self.workers[p.active-1]
                    self.emit('standby_promoted', rank=promoted['rank'],
                              pid=promoted['process'].pid, increment_gib=increment)
                    promoted['standby'] = False
                # Only discard unused speculative slots. Production workers
                # remain available for pressure recovery with their old PIDs.
                if pressure or high >= p.guard.limit * snap['total_gib'] or tail or p.reason == 'rollback':
                    while len(self.workers) > p.active and self.workers[-1].get('standby'):
                        self.standby.retire(p.reason)
            self.emit('epoch_done', active=old_active, next_active=p.active, rate=rate,
                      atom_target=old_atoms, next_atoms=p.atoms, reason=p.reason,
                      seconds=elapsed, completed=n-len(pending), remaining=len(pending),
                      pressure=pressure, memory=snap, worker_budget_gib=per_worker,
                      **guard_event, **extra)
            if not self.standby and p.active > len(self.workers) and pending:
                self._grow(p.active, per_worker, plan['items'], config)
                if len(self.workers) < p.active:
                    p.active = len(self.workers)
                    p.trial = None
                    if self.joint:
                        self.joint.reset()
