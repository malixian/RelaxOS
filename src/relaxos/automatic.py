"""Measure actual worker groups on a cold start. Production always restarts from CIFs."""
import json
import time

from .adaptive import _item_bound
from .elastic import ElasticPool
from .joint import JointScheduler
from .performance import Estimate, PerformanceModel


def observations(events):
    """Do not conflate partial, throttled or different-refill waves with refill=1."""
    rows = []
    for event in events:
        if (event['event']!='epoch_done' or event.get('limited', True)
                or event['pressure'] or not event['remaining'] or event.get('refill')!=1
                or event['reason'] in ('tail', 'pressure', 'hold_peak', 'cooldown')):
            continue
        mem = event['memory']
        rows.append(dict(p=event['active'], b=event['atom_target'], rate=event['rate'],
                         peak=max(mem['used_gib'], mem.get('peak_used_gib', 0))))
    return rows


def _batches(items, workers, atoms, slots):
    """Distinct, contiguous one-batch samples. Do not pad by replicating small datasets."""
    groups, index = [], 0
    for _ in range(workers):
        start, total = index, 0
        while index < len(items):
            size = items[index]['natoms'] + (slots if index>start else 0)
            if total+size > atoms:
                break
            total += size
            index += 1
        if start==index or (total < .6*atoms and (workers>1 or groups)):
            return []
        groups.append(items[start:index])
    return groups


class AutoPool(ElasticPool):
    """A short measured grid first, then the existing reversible joint policy."""

    def __init__(self, *args, store, refresh=False, probe_steps=8, atom_limit=2048,
                 cell_slots=0, **kwargs):
        super().__init__(*args, adaptive_guard=True, **kwargs)
        self.store = store
        self.refresh = refresh
        self.probe_steps = probe_steps
        self.atom_limit = atom_limit
        self.cell_slots = cell_slots

    def _factor(self, factor):
        self.model.factor = max(self.model.factor, factor)
        if hasattr(self.resource, 'update_prediction'):
            self.resource.update_prediction(self.model.factor)

    def _measure(self, groups, atoms):
        snap = self.resource.snapshot()
        predictions = [_item_bound(batch, self.model)(atoms) for batch in groups]
        needed = sum(max(0., 1.1*pred - snap['residents'].get(w['process'].pid, 0))
                     for w, pred in zip(self.workers, predictions))
        if needed > self.policy.guard.room(snap, snap['used_gib']):
            return None
        # Launch concurrently. The elapsed time includes graph construction, force
        # evaluations, FIRE updates and the slowest rank, never model loading.
        start = time.perf_counter()
        for w, batch, pred in zip(self.workers, groups, predictions):
            config = dict(max_atoms=atoms, predicted_gib=pred, refill=1,
                          _profile_steps=self.probe_steps)
            w['pipe'].send(dict(operation='profile', items=batch, config=config))
        work, unsafe, factor = 0, False, self.model.factor
        for w, pred in zip(self.workers, predictions):
            if not w['pipe'].poll(self.timeout):
                raise TimeoutError('Calibration timed out')
            message = self._receive(w)
            if message['event']!='profiled':
                raise RuntimeError('Unexpected calibration response')
            m = message['metrics']
            work += m['atom_steps']
            unsafe |= bool(m.get('num_ooms') or m.get('num_alloc_retries') or m.get('pressure'))
            self.model.observe(pred, m['peak_allocated_gib'], dispatch_factor=factor)
        elapsed = max(1e-9, time.perf_counter()-start)
        self._factor(self.model.factor)
        after = self.resource.snapshot()
        peak = max(after['used_gib'], after.get('peak_used_gib', 0))
        if (unsafe or after.get('pressure_level') or
                after.get('throttles',0)>snap.get('throttles',0) or
                peak > self.policy.guard.limit*after['total_gib']):
            self.emit('calibration_pressure', workers=len(groups), atoms=atoms, peak=peak)
            return None
        measurement = Estimate(work/elapsed, peak)
        self.emit('calibration_point', workers=len(groups), atoms=atoms, rate=measurement.rate,
                  peak=peak, seconds=elapsed, atom_steps=work)
        return measurement

    def _calibrate(self, pending, capacity):
        """Increase a single axis at a time, bounding launches by real free memory."""
        start = time.monotonic()
        grid = {}
        total = sum(x['natoms'] for x in pending)
        first = self.workers[0]
        minimum = max(1, min(256, total), pending[0]['natoms'])
        sample = _batches(pending, 1, minimum, self.cell_slots)[0]
        pred = _item_bound(sample, self.model)(minimum)
        snap = self.resource.snapshot()
        if pred > self.policy.guard.room(snap, snap['used_gib']):
            raise RuntimeError('Insufficient memory budget for the first probe')
        config = dict(max_atoms=minimum, refill=1, predicted_gib=pred)
        warm = self._profile(first, sample, dict(config, _profile_steps=1))
        self.model.observe(pred, warm['metrics']['peak_allocated_gib'])
        self._factor(self.model.factor)
        levels = sorted({p for p in (1,2,4,8,12,16,capacity) if p<=capacity})
        for p in levels:
            # A 144-atom crystal leaves 256 underfilled but three fit into 512.
            # Test the full batch axis before concluding there is too little work.
            candidates = {}
            for b in sorted({minimum,512,1024,2048}):
                if minimum<=b<=min(self.atom_limit,total//p):
                    groups = _batches(pending,p,b,self.cell_slots)
                    if groups:
                        candidates[b] = groups
            if not candidates:
                capacity = max(n for n,_ in grid)
                break
            if p>1:
                base = _item_bound(sample, self.model)(minimum)
                # New ranks warm up on the minimum sample. A larger probe's cache
                # remains charged to the original rank in the live board reading.
                cost = self.startup_gib+.5+1.25*max(base, warm['memory']['peak_gib'])
                snap = self.resource.snapshot()
                if (p-len(self.workers))*cost > self.policy.guard.room(snap,snap['used_gib']):
                    break
                self._grow(p,cost,sample,dict(config,predicted_gib=base))
                if len(self.workers)!=p:
                    break
            for b,batches in candidates.items():
                point = self._measure(batches,b)
                if point is None:
                    break
                grid[p,b] = point
            if (p,next(iter(candidates))) not in grid:
                break
        if not grid:
            raise RuntimeError('No safe calibration point in the current memory budget')
        self.store.save(grid, capacity, self.model.factor, refresh=self.refresh)
        self.emit('profile_calibrated', points=len(grid), seconds=time.monotonic()-start,
                  factor=self.model.factor, path=str(self.store.path))
        return PerformanceModel(self.store.key['device'], self.store.key['model'],
                                {(p,b,'mix'):v for (p,b),v in grid.items()}, {})

    def _startup_capacity(self, target, room, per_worker, residents):
        # Calibration workers are already resident. Each can reuse only its own credit.
        for rank in range(1, target):
            resident = (residents.get(self.workers[rank]['process'].pid, 0.)
                        if rank < len(self.workers) else 0.)
            room -= max(0., per_worker-resident)
            if room < 0:
                return rank
        return target

    def _seed(self, pending, snap):
        # A new grid includes workers that have already loaded a model. Rank
        # configurations against the one-worker baseline, not their total twice.
        super()._seed(pending, self._baseline or snap)
        self.policy.max_atoms = min(self.policy.max_atoms, self.atom_limit)

    def _grow(self, target, per_worker, probe, config):
        # Probes can end at a higher concurrency than the winning configuration.
        # Retire only excess probe workers and retain the warmed production ranks.
        while len(self.workers)>target:
            worker = self.workers.pop()
            try:
                worker['pipe'].send(None)
            finally:
                self._join(worker)
            if hasattr(self.resource, 'wait_for_exit'):
                self.resource.wait_for_exit(worker['rank'], self.timeout)
            self.emit('probe_retired', rank=worker['rank'])
        super()._grow(target, per_worker, probe, config)

    def _schedule(self, pending, output):
        if max(x['natoms'] for x in pending)>self.atom_limit:
            raise ValueError('A single crystal exceeds the adapter atom limit')
        capacity = min(self.ceiling, max(1, sum(x['natoms'] for x in pending)//1024))
        found = None if self.refresh else self.store.load(capacity)
        self._baseline = None
        if found is None:
            self._baseline = self.resource.snapshot()
            profile = self._calibrate(pending,capacity)
        else:
            profile, factor = found
            self._factor(factor)
            self.emit('profile_hit', path=str(self.store.path), points=len(profile.points),
                      factor=factor)
        self.joint = JointScheduler(profile, match_supply=True)
        super()._schedule(pending, output)

    def run(self, items):
        summary = super().run(items)
        with (self.root/'pool_events.jsonl').open() as f:
            rows = observations(json.loads(line) for line in f)
        self.store.update(rows, self.model.factor)
        return summary
