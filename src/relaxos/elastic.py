"""Opt-in elastic scheduling at safe cohort boundaries, backed by runtime leases."""
import math
import time
from statistics import median

from .adaptive import plan_cohort, forecast_cohort_peak
from .pool import AdaptivePool
from .standby import Standby


class ElasticPolicy:
    """Explore one parameter at a time. Pressure always overrides exploration."""

    def __init__(self, workers, atoms, ceiling):
        if any(type(x) is not int or x < 1 for x in (workers, atoms, ceiling)):
            raise ValueError('Positive integer capacities required')
        self.active = min(workers, ceiling)
        self.ceiling = ceiling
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
        level = 2 if utilization >= .9 else int(pressure or utilization >= .85)
        if level > self.pressure_level:
            self.pressure_level = level
            self.active = max(1, math.floor(self.active * (.7 if level == 2 else .85)))
            self.atoms = max(self.min_atoms, int(.8 * self.atoms))
            self.cooldown, self.trial, self.axis = 1, None, 'workers'
            self.reason = 'pressure'
            return
        if self.pressure_level and (level or utilization >= .8):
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
        if tail or not fits or utilization >= .8:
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

    def __init__(self, *args, initial_workers=10, initial_atoms=512, max_standby=0, **kwargs):
        super().__init__(*args, **kwargs)
        if type(max_standby) is not int or max_standby < 0:
            raise ValueError('Expected a nonnegative standby limit')
        self.standby = Standby(self, max_standby) if max_standby else None
        self.policy = ElasticPolicy(initial_workers, initial_atoms, self.ceiling)
        self.cohort_batches, self.lookahead, self.bound_items = 12, 512, True
        self.rates = []
        self.work = 0
        self.reservation = 0.0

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
        work = metrics.get('atom_steps') or sum(x['natoms'] for x in plan['items'])
        self.work += work
        self.rates.append(work / max(1e-6, message['seconds']))
        return pressure

    def _grow(self, target, per_worker, probe, config):
        # The first model has already been measured. Subsequent groups start
        # only at idle barriers, within a conservative simultaneous-start budget.
        while len(self.workers) < target:
            snapshot = self.resource.snapshot()
            count = min(target-len(self.workers), 4,
                        int(snapshot['free_budget_gib'] // per_worker))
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

    def _schedule(self, pending, output):
        p = self.policy
        snap = self.resource.snapshot()
        target = max(p.atoms, pending[0]['natoms'])
        plan = plan_cohort(pending, max(.01, snap['free_budget_gib']), self.model,
                           atom_ceiling=target, cohort_batches=1, bound_items=True)
        if not plan:
            raise RuntimeError('Insufficient budget for initial batch')
        config = dict(max_atoms=plan['max_atoms'], refill=1, predicted_gib=plan['predicted_gib'])
        first = self.workers[0]
        if first['supports_profile']:
            self._profile(first, plan['items'], dict(config, _profile_steps=5))
        snap = self.resource.snapshot()
        forecast = forecast_cohort_peak(pending, target, p.active, self.model)
        per_worker = self.startup_gib + max(1.25 * first['memory']['peak_gib'], forecast) + .5
        remaining_atoms = sum(x['natoms'] for x in pending)
        useful = max(1, math.ceil(remaining_atoms / (4 * target)))
        p.active = min(p.active, useful, 1 + int(.85 * snap['free_budget_gib'] / per_worker))
        self.emit('bootstrap_target', target=p.active, predicted_peak_gib=forecast,
                  observed_peak_gib=first['memory']['peak_gib'], per_worker_gib=per_worker)
        self._grow(p.active, per_worker, plan['items'], config)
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
                self.emit('reduce_for_memory', active=p.active)
                continue
            if hasattr(self.resource, 'update_prediction'):
                self.resource.update_prediction(self.model.factor)
            snap = self.resource.snapshot()
            high = max(snap['used_gib'], snap.get('peak_used_gib', 0))
            throttles = snap.get('throttles', 0)
            pressure |= throttles > last_throttles or bool(snap.get('pressure_level', 0))
            last_throttles = throttles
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
            if self.standby and worker_trial and p.active < len(self.workers):
                # Both the context and the actual current reservation are
                # already included in this board snapshot, even after a trim.
                hot = self.workers[p.active]
                resident = snap['residents'].get(hot['process'].pid, hot['memory']['reserved_gib'])
                increment = max(0., per_worker - self.startup_gib - resident)
            fits = (snap['free_budget_gib'] >= increment and
                    high + increment <= .85 * snap['total_gib'])
            if self.standby and worker_trial and p.active == len(self.workers):
                # Never turn a denied speculation into a blocking cold start.
                fits = False
            tail = len(pending) <= max(p.active * 8, (n - len(pending)) * .65)
            # A slow tail can erase gains suggested by typical worker speeds.
            # Bound that estimate using actual wall time across this wave.
            rate = min(median(self.rates) * jobs, self.work / elapsed)
            p.observe(rate, high / snap['total_gib'], fits, tail=tail, pressure=pressure)
            if self.standby:
                if p.active > old_active:
                    promoted = self.workers[p.active-1]
                    self.emit('standby_promoted', rank=promoted['rank'],
                              pid=promoted['process'].pid, increment_gib=increment)
                    promoted['standby'] = False
                # Only discard unused speculative slots. Production workers
                # remain available for pressure recovery with their old PIDs.
                if pressure or high >= .85 * snap['total_gib'] or tail or p.reason == 'rollback':
                    while len(self.workers) > p.active and self.workers[-1].get('standby'):
                        self.standby.retire(p.reason)
            self.emit('epoch_done', active=old_active, next_active=p.active, rate=rate,
                      atom_target=old_atoms, next_atoms=p.atoms, reason=p.reason,
                      seconds=elapsed, completed=n-len(pending), remaining=len(pending),
                      pressure=pressure, memory=snap, worker_budget_gib=per_worker)
            if not self.standby and p.active > len(self.workers) and pending:
                self._grow(p.active, per_worker, plan['items'], config)
                if len(self.workers) < p.active:
                    p.active = len(self.workers)
                    p.trial = None
