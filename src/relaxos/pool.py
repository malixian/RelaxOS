"""Persistent spawn workers with serial initialization and cohort-boundary tuning."""

import importlib
import json
import math
import multiprocessing as mp
import os
import time
import traceback
from multiprocessing.connection import wait
from pathlib import Path

from .adaptive import GraphCost, PoolPolicy, RefillPolicy, plan_cohort, bootstrap_capacity,forecast_cohort_peak


def _worker_main(connection, factory, context, environment):
    runner = None
    try:
        os.environ.update(environment)
        if 'RELAXOS_EXPECTED_DEVICE_UUID' in environment:
            from .gpu import verify_worker_device
            verify_worker_device()
        os.environ.setdefault('OMP_NUM_THREADS', '1')
        os.environ.setdefault('MKL_NUM_THREADS', '1')
        module, name = factory.split(':', 1)
        runner = getattr(importlib.import_module(module), name)(context)
        connection.send(dict(event='ready', pid=os.getpid(), memory=runner.memory(),
                             supports_profile=hasattr(runner,'profile')))
        while True:
            while not connection.poll(.1):
                # A hot standby still owns caches and must cooperate with the
                # lease manager even when it receives no new scientific work.
                if hasattr(runner, 'service_idle'):
                    runner.service_idle()
            message = connection.recv()
            if message is None:
                break
            begun = time.monotonic()
            if message.get('operation')=='profile':
                metrics=runner.profile(message['items'],message['config'])
                if hasattr(runner,'idle'):runner.idle()
                connection.send(dict(event='profiled',metrics=metrics,seconds=time.monotonic()-begun,
                                     memory=runner.memory()))
                continue
            result = runner.run(message['items'], message['config'])
            if hasattr(runner, 'idle'):
                runner.idle()
            connection.send(dict(event='done', result=result,
                                 seconds=time.monotonic()-begun, memory=runner.memory()))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        try:
            connection.send(dict(event='error', error=traceback.format_exc()))
        except (OSError, EOFError):
            pass
    finally:
        try:
            if runner is not None:
                runner.close()
        finally:
            connection.close()


def cpu_capacity():
    count = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    # Resource ceiling only: workers are still initialized one at a time.
    return max(1, count // 2)


class AdaptivePool:
    """Runner factory API: memory(), run(items, config), close(), optional idle().

    The resource supplies snapshot() and environment(rank). A GPU resource must
    keep resident allocations of ALL hot workers in snapshot(), including idle
    workers. Worker count is learned from complete, drained observation epochs.
    """

    def __init__(self, factory, resource, root, context=None, ceiling=None,
                 model=None, timeout=600,start_method='spawn',preload=()):
        self.factory, self.resource = factory, resource
        self.root = Path(root)
        self.context = context or {}
        self.ceiling = ceiling or cpu_capacity()
        self.model = model or GraphCost()
        self.timeout = timeout
        if self.ceiling < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Invalid pool limits')
        self.processes, self.workers = [], []
        self.ctx = mp.get_context(start_method)
        if start_method=='forkserver' and preload:
            self.ctx.set_forkserver_preload(list(preload))
        self.startup_gib = 0
        self.completed = set()
        self.events = None
        self.cohort_batches,self.lookahead=4,64
        self.bound_items=False

    def emit(self, event, **values):
        self.events.write(json.dumps(dict(event=event, epoch=time.time(), **values))+'\n')
        self.events.flush()

    def _receive(self, worker):
        message = worker['pipe'].recv()
        if message['event'] == 'error':
            raise RuntimeError(message['error'])
        worker['memory'] = message['memory']
        return message

    def _start(self):
        before = self.resource.snapshot()
        worker = self._launch()
        self._await_ready(worker)
        after = self.resource.snapshot()
        self.startup_gib = max(self.startup_gib,
            after['used_gib']-before['used_gib'], worker['memory']['peak_gib'])
        self.emit('ready', rank=worker['rank'], pid=worker['process'].pid, startup_gib=self.startup_gib)

    def _launch(self):
        rank = len(self.workers)
        parent, child = self.ctx.Pipe()
        process = self.ctx.Process(target=_worker_main,
            args=(child, self.factory, dict(self.context, rank=rank), self.resource.environment(rank)))
        worker = dict(process=process, pipe=parent, memory={}, refill=RefillPolicy(), rank=rank)
        self.emit('initializing', rank=rank)
        try:
            process.start()
            self.processes.append(process)
            self.workers.append(worker)
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        return worker

    def _await_ready(self, worker):
        parent = worker['pipe']
        if not parent.poll(self.timeout):
            raise TimeoutError('Worker initialization timed out')
        message = self._receive(worker)
        if message['event'] != 'ready':
            raise RuntimeError('Invalid worker initialization response')
        worker['supports_profile']=message.get('supports_profile',False)

    def _profile(self,worker,items,config):
        worker['pipe'].send(dict(operation='profile',items=items,config=config))
        if not worker['pipe'].poll(self.timeout):raise TimeoutError('Warmup profile timed out')
        message=self._receive(worker)
        if message['event']!='profiled':raise RuntimeError('Invalid warmup profile response')
        self.emit('profiled',rank=worker['rank'],seconds=message['seconds'],memory=message['memory'])
        return message

    def _bootstrap(self,pending,plan,policy):
        first=self.workers[0]
        if not first['supports_profile'] or plan is None:return None
        # A disposable short native run measures allocation without waiting for
        # an entire 100-step production cohort before each new initialization.
        probe=[];atoms=0
        for item in plan['items']:
            if atoms+item['natoms']>plan['max_atoms']:break
            probe.append(item);atoms+=item['natoms']
        config={k:v for k,v in plan.items() if k!='items'}
        config['refill']=1
        before=first['memory']['reserved_gib']
        self._profile(first,probe,config)
        snapshot=self.resource.snapshot()
        observed=first['memory']['peak_gib']
        context=max(0,self.startup_gib-before)
        useful=max(1,math.ceil(sum(x['natoms'] for x in pending)/(plan['max_atoms']*8)))
        target=bootstrap_capacity(free=snapshot['free_budget_gib'],resident=first['memory']['reserved_gib'],
            predicted=plan['predicted_gib'],observed=observed,context=context,
            ceiling=policy.ceiling,useful_workers=useful)
        predicted=plan['predicted_gib'];seen=set()
        for _ in range(4):
            predicted=forecast_cohort_peak(pending,plan['max_atoms'],2*target,self.model)
            capacity=bootstrap_capacity(free=snapshot['free_budget_gib'],resident=first['memory']['reserved_gib'],
                predicted=predicted,observed=observed,context=context,
                ceiling=policy.ceiling,useful_workers=useful)
            if capacity==target:break
            if capacity in seen:
                target=min(target,capacity);break
            seen.add(target);target=capacity
        self.emit('bootstrap_target',target=target,observed_peak_gib=observed,
                  predicted_peak_gib=predicted,seed_peak_gib=plan['predicted_gib'],context_gib=context)
        while len(self.workers)<target:
            snapshot=self.resource.snapshot()
            needed=max(predicted,observed*1.25)+context+.25
            if snapshot['free_budget_gib']<needed:break
            self._start()
            self._profile(self.workers[-1],probe,dict(config,_profile_steps=1))
            observed=max(observed,self.workers[-1]['memory']['peak_gib'])
        policy.active=len(self.workers)
        self.cohort_batches,self.lookahead=16,256
        self.bound_items=True
        snapshot=self.resource.snapshot()
        budget=min(snapshot['residents'].get(w['process'].pid,w['memory']['reserved_gib'])
                   +snapshot['free_budget_gib']/policy.active for w in self.workers)
        # Grow only one geometric rung after a low-memory warmup; the exact
        # candidate-count bound still caps growth within the assigned budget.
        cap=math.ceil(plan['max_atoms']*math.sqrt(2)) if observed<plan['predicted_gib']*.5 else plan['max_atoms']
        steady=plan_cohort(pending,budget,self.model,atom_ceiling=cap,
                           lookahead=self.lookahead,bound_items=True)
        return steady['max_atoms'] if steady else plan['max_atoms']

    def _save_result(self, worker, message, plan, output):
        rows = message['result']['rows']
        expected = {x['id'] for x in plan['items']}
        actual = [x['id'] for x in rows]
        if len(actual) != len(expected) or set(actual) != expected or self.completed.intersection(actual):
            raise RuntimeError('Result coverage mismatch: missing or duplicate input IDs')
        # Validate the entire cohort before publishing any of its rows.
        encoded = [json.dumps(dict(row, worker_rank=worker['rank']), allow_nan=False)+'\n'
                   for row in rows]
        for line in encoded:
            output.write(line)
        output.flush()
        os.fsync(output.fileno())
        self.completed.update(actual)
        metrics = message['result'].get('metrics', {})
        pressure = bool(metrics.get('pressure', False))
        if self.tune_refill:
            worker['refill'].update(metrics.get('refill_fraction', 0), metrics.get('occupancy', 1), pressure)
        peak = metrics.get('peak_allocated_gib')
        if peak:
            self.model.observe(plan['predicted_gib'], peak, dispatch_factor=plan['dispatch_factor'])
        self.emit('cohort_done', rank=worker['rank'], count=len(rows), seconds=message['seconds'],
                  max_atoms=plan['max_atoms'], refill=plan['refill'], budget_gib=plan['budget_gib'],
                  next_refill=worker['refill'].frequency, metrics=metrics, completed=len(self.completed))
        return pressure

    tune_refill = True
    waves = 2

    def _wait_in_wave(self, busy, pending, snapshot, pressure):
        return wait([w['pipe'] for w, _, _ in busy.values()], timeout=.2)

    def _epoch(self, pending, active, atom_target, output):
        snapshot = self.resource.snapshot()
        workers = self.workers[:active]
        budgets = {w['rank']: snapshot['residents'].get(w['process'].pid, w['memory']['reserved_gib'])
                   + snapshot['free_budget_gib']/active for w in workers}
        busy, issued, done_work, pressure = {}, 0, 0, False
        begun = time.monotonic()
        max_jobs = self.waves * active
        while pending or busy:
            idle = [w for w in workers if w['rank'] not in busy]
            for index, w in enumerate(idle):
                if not pending or issued >= max_jobs:
                    continue
                # A later larger crystal can grow the atom ceiling, but must still
                # pass the graph-memory budget. No structure is forced into memory.
                cap = max(atom_target, pending[0]['natoms'])
                # Reserve a fair input share for every currently idle worker,
                # including a newly initialized worker near the dataset tail.
                slots = max_jobs-issued
                share = math.ceil(len(pending)/slots)
                plan = plan_cohort(pending[:share], budgets[w['rank']], self.model, cap,
                                   cohort_batches=self.cohort_batches,lookahead=self.lookahead,
                                   bound_items=self.bound_items)
                if plan is None:
                    continue
                plan['refill'] = w['refill'].frequency
                config = {k: v for k, v in plan.items() if k != 'items'}
                plan['dispatch_factor'] = self.model.factor
                w['pipe'].send(dict(items=plan['items'], config=config))
                del pending[:len(plan['items'])]
                busy[w['rank']] = (w, plan, time.monotonic())
                issued += 1
                self.emit('dispatch', rank=w['rank'], count=len(plan['items']), **config)
            if not busy:
                break
            ready = self._wait_in_wave(busy, pending, snapshot, pressure)
            for rank, (w, plan, started) in list(busy.items()):
                if w['pipe'] in ready:
                    message = self._receive(w)
                    if message['event'] != 'done':
                        raise RuntimeError('Invalid task response')
                    pressure |= self._save_result(w, message, plan, output)
                    # Feature-weighted work reduces atom-count-only comparisons
                    # between chemically different cohorts; this is still heuristic.
                    done_work += sum(self.model.predict(x['natoms'], x['edges'], x['angles'])/self.model.factor
                                     for x in plan['items'])
                    del busy[rank]
                elif not w['process'].is_alive():
                    raise RuntimeError(f'Worker {rank} exited unexpectedly')
                elif time.monotonic()-started > self.timeout:
                    raise TimeoutError(f'Worker {rank} task timed out')
            if issued >= max_jobs and not busy:
                break
        return done_work/max(time.monotonic()-begun, 1e-9), issued, pressure

    @staticmethod
    def _join(worker):
        p = worker['process']
        p.join(3)
        if p.is_alive():
            p.terminate()
            p.join(3)
        if p.is_alive():
            p.kill()
            p.join()
        worker['pipe'].close()

    def _close(self):
        for w in self.workers:
            try:
                w['pipe'].send(None)
            except (OSError, EOFError):
                pass
        for w in self.workers:
            self._join(w)

    def run(self, items):
        if self.workers or self.completed:
            raise RuntimeError('Use a fresh pool for each run')
        pending = list(items)
        ids = [x['id'] for x in pending]
        if not pending or any(not isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
            raise ValueError('Input must contain nonempty, unique string IDs')
        # Validate all metadata before spawning a model or publishing output.
        for item in pending:
            plan_cohort([item], 1e30, self.model)
        self.root.mkdir(parents=True, exist_ok=True)
        if (self.root/'results.jsonl').exists():
            raise FileExistsError('Use a fresh output directory')
        summary = dict(status='failed', total=len(pending), completed=0)
        began = time.monotonic()
        with (self.root/'pool_events.jsonl').open('x') as self.events, \
                (self.root/'results.jsonl').open('x') as output:
            try:
                self._start()
                self._schedule(pending, output)
                if len(self.completed) != len(ids):
                    raise RuntimeError('Final result coverage mismatch')
                summary['status'] = 'complete'
            except BaseException as exc:
                summary['error'] = str(exc)
                raise
            finally:
                self._close()
                summary.update(completed=len(self.completed), workers_started=len(self.processes),
                               seconds=time.monotonic()-began, memory_safety_factor=self.model.factor)
                (self.root/'pool_summary.json').write_text(json.dumps(summary, indent=2))
        return summary

    def _schedule(self, pending, output):
        policy = PoolPolicy(min(self.ceiling, len(pending)))
        atom_target = pending[0]['natoms']
        # Bootstrap from graph cost within a conservative fraction of
        # available memory, rather than inheriting the first CIF's size.
        snapshot = self.resource.snapshot()
        bootstrap = plan_cohort(pending, max(.01, snapshot['free_budget_gib']*.1), self.model)
        if bootstrap is not None:
            atom_target = bootstrap['max_atoms']
        profiled_target=self._bootstrap(pending,bootstrap,policy)
        if profiled_target is not None:atom_target=profiled_target
        while pending:
            rate, jobs, pressure = self._epoch(pending, policy.active, atom_target, output)
            if hasattr(self.resource, 'update_prediction'):
                self.resource.update_prediction(self.model.factor)
            if not jobs:
                if policy.active > 1:
                    policy.active -= 1
                    policy.growing = False
                    self.emit('reduce_for_memory', active=policy.active)
                    continue
                raise RuntimeError('Next structure does not fit the predicted single-worker budget')
            snapshot = self.resource.snapshot()
            enough = snapshot['free_budget_gib'] >= self.startup_gib*1.25+.25
            # Avoid loading a model just for the last few cohorts.
            tail = len(pending) <= 8 * policy.active
            old_active = policy.active
            target = policy.observe(rate, enough, tail, pressure=pressure)
            self.emit('epoch_done', active=old_active, next_active=target, rate=rate,
                      remaining=len(pending), pressure=pressure, memory=snapshot)
            if target > len(self.workers) and pending:
                self._start()
            if not policy.growing:
                atom_target = max(1, int(atom_target*(.8 if pressure else 1.25)))
