"""Look ahead at wave boundaries and warm one extra process at a time."""
import math
import time
from multiprocessing.connection import wait


def standby_target(*, limit, active, available_slots, remaining, issued, headroom,
                   cost, wave_seconds, startup_seconds):
    """Bound new starts by future full waves, byte headroom and overlap time.

    The first wave can probe one speculative start without a timing history.
    Later waves must be long enough to hide most of the measured startup.
    Each additional worker needs at least one future promotion opportunity.
    """
    if remaining <= max(8 * active, .65 * issued) or issued <= 0:
        return 0
    future = math.floor(remaining / issued + .35)
    overlap = (1 if wave_seconds is None or startup_seconds <= 0 else
               math.floor(wave_seconds / max(.001, startup_seconds)))
    return max(0, min(limit, available_slots, future, overlap, math.floor(headroom / cost)))


class Standby:
    """Drive speculative worker pipes from the pool's existing event loop.

    No extra controller thread or live GPU snapshot is needed. A child is only
    eligible for dispatch after warmup, idle reporting and the next barrier.
    """

    def __init__(self, pool, limit):
        self.pool = pool
        self.limit = limit
        self.wave_seconds = None
        self.startup_seconds = 0.0
        self.child = None
        self.disabled = False

    def begin(self):
        self.wave_start = time.perf_counter()
        self.target = None
        self.blocked = False

    def _plan(self, busy, pending, snapshot):
        pool, p = self.pool, self.pool.policy
        high = max(snapshot['used_gib'], snapshot.get('peak_used_gib', 0))
        room = min(snapshot['free_budget_gib'], .85 * snapshot['total_gib'] - high)
        # Allow every dispatched process to reach its projected peak before
        # considering a standby. Its current reservation is already on board.
        for w, plan, _ in busy.values():
            resident = snapshot['residents'].get(w['process'].pid, w['memory']['reserved_gib'])
            # Only the candidate is charged the pool-wide worst peak. For an
            # existing worker use its own high-water mark and next graph cost.
            required = max(w['memory']['peak_gib'], 1.25 * plan['predicted_gib'])
            room -= max(0., required - resident)
        count = 0
        if (not self.disabled and p.axis == 'workers' and not p.cooldown and
                p.reason not in ('pressure', 'hold_pressure', 'hold_peak', 'confirm', 'rollback') and
                not snapshot.get('pressure_level') and high < .8 * snapshot['total_gib']
                and len(busy) == p.active):
            count = standby_target(
                limit=self.limit, active=p.active, available_slots=p.ceiling-p.active,
                remaining=len(pending), issued=sum(len(v[1]['items']) for v in busy.values()),
                headroom=room, cost=self.cost, wave_seconds=self.wave_seconds,
                startup_seconds=self.startup_seconds)
        self.target = p.active + count
        pool.emit('standby_plan', active=p.active, target=count,
                  resident=len(pool.workers)-p.active, headroom_gib=room,
                  startup_gib=self.cost, wave_seconds=self.wave_seconds,
                  startup_seconds=self.startup_seconds)

    def _start(self):
        pool = self.pool
        rank = len(pool.workers)
        if not pool.resource.try_reserve_startup(rank, self.cost):
            self.blocked = True
            pool.emit('standby_denied', rank=rank)
            return
        self.started = time.perf_counter()
        try:
            self.child = pool._launch()
        except OSError as exc:
            pool.resource.finish_startup(rank)
            self.blocked = self.disabled = True
            pool.emit('standby_failed', rank=rank, error=str(exc))
            return
        except BaseException:
            pool.resource.finish_startup(rank)
            raise
        self.phase = 'ready'
        pool.emit('standby_start', rank=rank, budget_gib=self.cost)

    def _advance(self):
        pool, w = self.pool, self.child
        msg = pool._receive(w)
        if msg['event'] != self.phase:
            raise RuntimeError('Invalid background worker response')
        if self.phase == 'ready':
            w['supports_profile'] = msg.get('supports_profile', False)
            pool.emit('ready', rank=w['rank'], pid=w['process'].pid,
                      startup_gib=pool.startup_gib, background=True)
            if w['supports_profile']:
                w['pipe'].send(dict(operation='profile', items=self.probe,
                                    config=dict(self.config, _profile_steps=1)))
                self.phase = 'profiled'
                return
        else:
            pool.emit('profiled', rank=w['rank'], seconds=msg['seconds'],
                      memory=msg['memory'], background=True)
        self.startup_seconds = time.perf_counter() - self.started
        pool.resource.finish_startup(w['rank'])
        self.child = None
        w['standby'] = True
        pool.emit('standby_ready', rank=w['rank'], seconds=self.startup_seconds)

    def retire(self, reason):
        pool = self.pool
        w = pool.workers[-1]
        try:
            w['pipe'].send(None)
        except (OSError, EOFError):
            pass
        pool._join(w)
        pool.workers.pop()
        pool.resource.wait_for_exit(w['rank'], pool.timeout)
        pool.emit('standby_retired', rank=w['rank'], reason=reason)

    def cancel(self):
        if self.child is not None:
            rank = self.child['rank']
            try:
                self.retire('cancelled')
            finally:
                self.child = None
                self.pool.resource.finish_startup(rank)

    def _service(self, readable):
        """A failed speculation may not invalidate already running cohorts."""
        try:
            if time.perf_counter() - self.started >= self.pool.timeout:
                raise TimeoutError('Background worker initialization timed out')
            if readable:
                self._advance()
        except (EOFError, OSError, RuntimeError) as exc:
            if self.child is None:
                raise
            rank = self.child['rank']
            self.cancel()
            self.blocked = True
            self.disabled = 'Background startup cancelled:' not in str(exc)
            event = 'standby_failed' if self.disabled else 'standby_cancelled'
            self.pool.emit(event, rank=rank, error=str(exc))

    def poll(self, busy, pending, snapshot, pressure):
        if self.target is None:
            self._plan(busy, pending, snapshot)
        if pressure or len(busy) < self.pool.policy.active:
            self.blocked = True
        if not self.blocked and self.child is None and len(self.pool.workers) < self.target:
            elapsed = time.perf_counter() - self.wave_start
            if self.wave_seconds is None or elapsed + self.startup_seconds <= self.wave_seconds:
                self._start()
        pipes = [w['pipe'] for w, _, _ in busy.values()]
        if self.child is not None:
            pipes.append(self.child['pipe'])
        ready = wait(pipes, timeout=.2)
        if self.child is not None:
            self._service(self.child['pipe'] in ready)
        return ready

    def drain(self):
        # The lease server only recalibrates when no startup is in flight.
        end = time.perf_counter()
        self.wave_seconds = end - self.wave_start
        if self.child is None:
            return
        while self.child is not None:
            remaining = self.pool.timeout - (time.perf_counter() - self.started)
            self._service(remaining > 0 and self.child['pipe'].poll(remaining))
        self.pool.emit('standby_wait', seconds=time.perf_counter()-end)
