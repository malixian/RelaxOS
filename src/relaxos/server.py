"""Coarse leases, background sampling and pressure-only cooperative reclaim."""
import json,math,mmap,threading,time,traceback
from collections import OrderedDict
from multiprocessing.connection import Listener
from pathlib import Path
from .budget import LeaseBudget,PressureGate,ReclaimPolicy,choose_yield

class LeaseServer:
    def __init__(self,socket,key,root,workers=14,limit=68,guard=1.5,gpu_index=0,memory_provider=None,dynamic=False,elastic=False):
        if memory_provider is None:
            import pynvml
            pynvml.nvmlInit();self.nvml=pynvml;self.device=pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            self.read_memory=lambda:self.nvml.nvmlDeviceGetMemoryInfo(self.device)
        else:self.read_memory=memory_provider
        self.root=Path(root);self.workers=workers;self.condition=threading.Condition();self.dynamic=dynamic
        self.ledger=LeaseBudget(limit,guard,0);self.policy=ReclaimPolicy(15,1);self.startup_policy=ReclaimPolicy(1,.05)
        self.registered={};self.warmed=set();self.warm_calibration_done=dynamic;self.waiters=OrderedDict();self.peaks={};self.handlers=[]
        self.startup_rank = None
        self.startup_started = False
        self.last_trim=0;self.closing=False;self.stop=threading.Event()
        self.control_file=(self.root/'control.bin').open('w+b');self.control_file.truncate(2*workers)
        self.control=mmap.mmap(self.control_file.fileno(),2*workers)
        self.log=(self.root/'lease_events.jsonl').open('w',buffering=65536)
        self.counts=dict(grants=0,denials=0,trims=0,released_GiB=0,trim_seconds=0,peak_active=0,
            lease_requests=0,blocked_requests=0,wait_worker_seconds=0,forced_yields=0,
            peak_model_calls_sampled=0,nvml_samples=0,external_calibrated_GiB=0)
        self.memory=self.read_memory()
        self.gate = PressureGate() if elastic else None
        self.peak_used_gib = self.memory.used / 2**30
        if self.gate:
            self.counts.update(throttles=0, pressure_yields=0)
        if self.dynamic:
            self.counts.update(startup_admissions=0, startup_denials=0, startup_cancellations=0)
        self.prediction_factor=1.0
        if dynamic:self.ledger.external=self.memory.used/2**30+.25
        self.listener=Listener(str(socket),family='AF_UNIX',authkey=key)
        threading.Thread(target=self.accept,daemon=True).start()
        self.monitor=threading.Thread(target=self.sample,daemon=True);self.monitor.start()
    def emit(self,kind,**values):
        self.log.write(json.dumps(dict(epoch=time.time(),event=kind,committed_GiB=self.ledger.committed,**values))+'\n')
    def sample(self):
        flushed=0
        while not self.stop.wait(.1):
            try:memory=self.read_memory()
            except Exception:continue
            with self.condition:
                if self.closing:return
                self.memory=memory;self.counts['nvml_samples']+=1
                if self.gate:
                    self.update_pressure()
                busy=sum(self.control[self.workers:2*self.workers])
                if self.dynamic:self.emit('memory_sample',used_GiB=memory.used/2**30,busy=busy,registered=len(self.registered))
                self.counts['peak_model_calls_sampled']=max(self.counts['peak_model_calls_sampled'],busy)
                self.signal_pressure()
                if time.monotonic()-flushed>1:self.log.flush();flushed=time.monotonic()
                self.condition.notify_all()
    def update_pressure(self):
        """Request safe returns of excess leases; never revoke running work."""
        used = self.memory.used / 2**30
        self.peak_used_gib = max(self.peak_used_gib, used)
        if not self.registered:
            return
        prior = self.gate.level
        credits = self.ledger.credits
        demand = len(credits) + len(self.waiters)
        self.gate.update(self.memory.used, self.memory.total, demand or len(self.registered))
        cap = self.gate.cap
        if prior != self.gate.level:
            if self.gate.level > prior:
                self.counts['throttles'] += 1
            self.emit('pressure_level', level=self.gate.level, lease_cap=cap, used_GiB=used)
        if cap is None or len(credits) <= cap:
            return
        # Workers already flagged for trim or yield will return their leases.
        holders = [p for p in credits if self.control[self.registered[p]] == 0]
        excess = len(holders) - cap
        if excess > 0:
            holders.sort(key=lambda p: (self.control[self.workers + self.registered[p]],
                                        self.ledger.residents[p] - credits[p]))
            for pid in holders[:excess]:
                self.control[self.registered[pid]] = 2
                self.counts['forced_yields'] += 1
                self.counts['pressure_yields'] += 1

    def accept(self):
        while not self.closing:
            try:connection=self.listener.accept()
            except (OSError,EOFError):return
            with self.condition:
                if self.closing:connection.close();return
                handler=threading.Thread(target=self.serve,args=(connection,),daemon=True)
                handler.start();self.handlers.append(handler)
    def try_reserve_startup(self, rank, gib):
        """Atomically approve one speculative launch without a pool barrier."""
        if type(rank) is not int or not 0 <= rank < self.workers or not math.isfinite(gib) or gib <= 0:
            raise ValueError('Invalid startup rank or budget')
        with self.condition:
            if not self.dynamic or self.closing:
                return False
            self.memory = self.read_memory()
            used = self.memory.used / 2**30
            total = self.memory.total / 2**30
            self.peak_used_gib = max(self.peak_used_gib, used)
            projected = max(used, self.ledger.committed) + gib
            if (self.startup_rank is not None or rank in self.registered.values()
                    or self.waiters or (self.gate and self.gate.level)
                    or used >= .80 * total or projected > .85 * total
                    or projected + self.ledger.guard > self.ledger.limit):
                self.counts['startup_denials'] += 1
                self.emit('startup_denied', rank=rank, budget_GiB=gib, used_GiB=used)
                return False
            self.startup_rank = rank
            self.startup_started = False
            self.ledger.startup_gib = gib
            self.counts['startup_admissions'] += 1
            self.emit('startup_reserved', rank=rank, budget_GiB=gib, used_GiB=used)
            return True

    def finish_startup(self, rank):
        with self.condition:
            if self.startup_rank != rank:
                raise RuntimeError('No matching startup reservation')
            self.ledger.finish_startup()
            self.startup_rank = None
            self.emit('startup_finished', rank=rank)
            self.condition.notify_all()

    def startup_veto(self, rank, peak=None):
        """A speculative child yields before registration or its first grant.

        Never interrupt an active call or its graph-dependent credit top-ups.
        Return an ordinary client failure so the controller can retire just the
        speculative slot. This is a scheduling decision, not a server exception.
        """
        self.memory = self.read_memory()
        used = self.memory.used / 2**30
        self.peak_used_gib = max(self.peak_used_gib, used)
        projected = (max(used, self.ledger.committed) if peak is None else
                     self.ledger.projected(self.ledger.startup_pid, peak, used))
        if self.waiters:
            reason = 'production lease pending'
        elif (self.gate and self.gate.level) or projected > .85 * self.memory.total / 2**30:
            reason = 'GPU memory pressure'
        elif projected + self.ledger.guard > self.ledger.limit:
            reason = 'GPU byte budget exceeded'
        else:
            return None
        self.counts['startup_cancellations'] += 1
        self.emit('startup_cancelled', rank=rank, reason=reason, used_GiB=used)
        return dict(action='error', error=f'Background startup cancelled: {reason}')

    def calibrate(self,stage):
        self.memory=self.read_memory()
        # Only called at barriers, with all workers' allocator reports fresh and
        # no physical model evaluation in flight. Never infer this from stale R.
        self.ledger.external=max(0,self.memory.used/2**30-sum(self.ledger.residents.values()))+.25
        self.counts['external_calibrated_GiB']=self.ledger.external
        self.emit('calibration',stage=stage,external_GiB=self.ledger.external)
    def barrier(self,predicate):
        deadline=time.monotonic()+300
        while not predicate():
            if self.closing:raise RuntimeError('Manager shutting down')
            if time.monotonic()>deadline:raise TimeoutError('Startup barrier timeout')
            self.condition.wait(.2)
    def quiescent_snapshot(self):
        """Controller-only calibration after every dispatched cohort is complete."""
        with self.condition:
            if (self.startup_rank is not None or self.ledger.credits or self.waiters
                    or any(self.control[self.workers:])):
                raise RuntimeError('Workers must be idle before pool reconfiguration')
            deadline=time.monotonic()+5
            while any(self.control[r]==1 for r in self.registered.values()):
                if time.monotonic()>deadline:raise TimeoutError('Idle cache reclaim did not complete')
                self.condition.wait(.1)
            self.calibrate('pool_idle')
            snapshot = dict(used_gib=self.memory.used/2**30,total_gib=self.memory.total/2**30,
                committed_gib=self.ledger.committed,residents=dict(self.ledger.residents),
                free_budget_gib=max(0,self.ledger.limit-self.ledger.guard-
                    max(self.ledger.committed,self.memory.used/2**30)))
            if self.gate:
                snapshot.update(peak_used_gib=max(self.peak_used_gib, snapshot['used_gib']),
                                throttles=self.counts['throttles'], lease_cap=self.gate.cap,
                                pressure_level=self.gate.level)
                self.peak_used_gib = snapshot['used_gib']
            return snapshot
    def signal_pressure(self):
        if not self.registered:return
        now=time.monotonic();used=self.memory.used/2**30
        oldest=max((now-v['begun'] for v in self.waiters.values()),default=0)
        physical=used+self.ledger.guard>self.ledger.limit
        if self.gate and (self.memory.used >= .85 * self.memory.total or self.gate.level):
            physical = True
        if oldest>.1:
            flags={p:self.control[r] for p,r in self.registered.items()}
            busy={p:bool(self.control[self.workers+r]) for p,r in self.registered.items()}
            pid=choose_yield(self.ledger.credits,self.ledger.residents,flags,set(self.waiters),busy)
            if pid is not None:
                self.control[self.registered[pid]]=2;self.counts['forced_yields']+=1
        if not physical and oldest<.5:return
        pending={p for p,r in self.registered.items() if self.control[r]==1}
        if pending or now-self.last_trim<2:return
        residents={p:(r,self.ledger.allocated[p]) for p,r in self.ledger.residents.items()
            if physical or r-max(self.ledger.allocated[p],self.peaks.get(p,r))>.75 or
            (p in self.waiters and now-self.waiters[p]['begun']>2) or
            (p in self.warmed and not self.warm_calibration_done)}
        policy=self.policy if self.warm_calibration_done else self.startup_policy
        pid=policy.choose(residents,self.peaks,True,now,pending)
        # At the hard guard even a zero-growth lease can stall. Several small
        # caches can add up to enough memory to unblock the next evaluation.
        if pid is None and self.gate and self.gate.level == 2 and self.waiters:
            policy = self.startup_policy
            pid = policy.choose(residents, self.peaks, True, now, pending)
        if pid is not None:
            self.control[self.registered[pid]]=1;policy.mark(pid,now);self.last_trim=now
            self.emit('request_trim',pid=pid,used_GiB=used)
    def eligible(self,pid):
        if not self.waiters:return False
        if self.gate and self.gate.cap is not None and len(self.ledger.credits) >= self.gate.cap:
            return False
        first=next(iter(self.waiters));now=time.monotonic()
        if first!=pid and now-self.waiters[first]['begun']>2:return False
        used=self.memory.used/2**30
        for other,request in self.waiters.items():
            if other==pid:break
            if self.ledger.can_fit(other,request['peak'],used):return False
        return self.ledger.can_fit(pid,self.waiters[pid]['peak'],used)
    def handle(self,q,peer_closed=None):
        pid=q['pid'];op=q['operation']
        if op=='register':
            rank=q['rank']
            if pid in self.registered or not 0<=rank<self.workers or rank in self.registered.values():raise ValueError('Duplicate or invalid rank')
            background = self.startup_rank == rank
            if self.dynamic and not background and (self.startup_rank is not None
                    or self.ledger.credits or self.waiters or any(self.control[self.workers:])):
                raise RuntimeError('Dynamic initialization requires quiescent workers')
            if background:
                veto = self.startup_veto(rank)
                if veto:
                    return veto
            if self.dynamic:
                # A later process reusing the rank writes the same stats path.
                # Preserve the previous holder's calls in the final summary.
                previous = self.root/f'lease_stats_rank{rank}.json'
                if previous.is_file():
                    previous.rename(self.root/f'lease_stats_rank{rank}_{time.time_ns()}.json')
            self.registered[pid]=rank;self.ledger.report(pid,q['reserved'],q['allocated'])
            if background:
                self.ledger.startup_pid = pid
                self.emit('startup_registered', rank=rank, pid=pid)
                return dict(action='ready')
            if self.dynamic:
                self.calibrate('dynamic_registered');return dict(action='ready')
            if len(self.registered)==self.workers:self.calibrate('registered');self.condition.notify_all()
            self.barrier(lambda:len(self.registered)==self.workers)
            return dict(action='ready')
        if pid not in self.registered:raise ValueError('Unregistered worker')
        rank=self.registered[pid]
        if op=='idle' and self.dynamic:
            if self.control[self.workers+rank]:raise RuntimeError('Cannot idle during a model call')
            self.ledger.drop_lease(pid,q['reserved'],q['allocated']);self.control[rank]=0
            self.condition.notify_all();return dict(action='ready')
        if op=='warm_done':
            self.ledger.drop_lease(pid,q['reserved'],q['allocated']);self.warmed.add(pid)
            if self.dynamic:
                self.condition.notify_all()
                return dict(action='ready')
            deadline=time.monotonic()+300
            while True:
                if self.closing:raise RuntimeError('Manager shutting down')
                pending_trim=any(self.control[r]==1 for r in self.registered.values())
                if len(self.warmed)==self.workers and not pending_trim and not self.warm_calibration_done:
                    self.calibrate('warmed');self.warm_calibration_done=True;self.condition.notify_all()
                if self.warm_calibration_done:return dict(action='ready')
                # Completed warmups remain responsive: their cached blocks may
                # be needed to admit another worker's warmup.
                if self.control[rank]==1:return dict(action='trim')
                if time.monotonic()>deadline:raise TimeoutError('Warm barrier timeout')
                self.condition.wait(.1)
        if op=='trimmed':
            self.ledger.drop_lease(pid,q['reserved'],q['allocated']);self.control[rank]=0
            self.counts['trims']+=1;self.counts['released_GiB']+=q['released_GiB'];self.counts['trim_seconds']+=q['trim_seconds']
            self.emit('trimmed',pid=pid,released_GiB=q['released_GiB'],seconds=q['trim_seconds'])
            self.condition.notify_all();return dict(action='ok')
        if op!='lease':raise ValueError('Unknown operation')
        if self.dynamic:
            factor=q.get('prediction_factor',1)
            if not math.isfinite(factor) or factor<1:raise ValueError('Invalid prediction factor')
            q=dict(q,peak=q['peak']*max(1,self.prediction_factor/factor))
        self.counts['lease_requests']+=1
        self.ledger.drop_lease(pid,q['reserved'],q['allocated']);self.peaks[pid]=q['peak']
        if self.control[rank]==2:self.control[rank]=0
        if rank == self.startup_rank and not self.startup_started:
            veto = self.startup_veto(rank, q['peak'])
            if veto:
                return veto
        begun=time.monotonic();blocked=False
        if self.waiters:
            self.condition.notify_all()
        self.waiters[pid]=dict(peak=q['peak'],begun=begun)
        while True:
            if self.closing:raise RuntimeError('Manager shutting down')
            # Clients send exactly one request and wait for its response.
            # Readability while blocked means the controller closed the child.
            if blocked and peer_closed and peer_closed():
                raise EOFError
            if self.control[rank]==1:
                self.waiters.pop(pid,None);return dict(action='trim')
            if self.eligible(pid):
                granted=self.ledger.try_lease(pid,q['peak'],q['reserved'],q['allocated'],self.memory.used/2**30)
                if not granted:raise RuntimeError('Eligible lease failed atomic accounting check')
                if rank == self.startup_rank:
                    self.startup_started = True
                self.waiters.pop(pid);self.counts['grants']+=1
                self.counts['wait_worker_seconds']+=time.monotonic()-begun
                self.counts['peak_active']=max(self.counts['peak_active'],len(self.ledger.credits))
                self.emit('grant',pid=pid,credit_GiB=self.ledger.credits[pid],wait_seconds=time.monotonic()-begun)
                self.condition.notify_all()
                return dict(action='grant',credit=self.ledger.credits[pid],duration=1.0,calls=8,
                    prediction_factor=self.prediction_factor)
            if not blocked:
                self.counts['denials']+=1;self.counts['blocked_requests']+=1;blocked=True
            if time.monotonic()-begun>300:raise TimeoutError('Lease admission timeout')
            self.signal_pressure();self.condition.wait(.1)
    def disconnect(self, pid):
        """Called with the condition held. Slots and PIDs can both be reused."""
        rank = self.registered.pop(pid, None)
        if rank is not None:
            self.control[rank] = 0
            self.control[self.workers + rank] = 0
        if self.ledger.startup_pid == pid:
            self.ledger.startup_pid = None
        self.warmed.discard(pid)
        self.peaks.pop(pid, None)
        self.policy.last.pop(pid, None)
        self.startup_policy.last.pop(pid, None)
        self.ledger.remove(pid)
        self.waiters.pop(pid, None)
        self.condition.notify_all()

    def serve(self,connection):
        pid=None
        try:
            while True:
                q=connection.recv();pid=q['pid']
                with self.condition:reply=self.handle(q, connection.poll)
                connection.send(reply)
        except (EOFError,ConnectionResetError,BrokenPipeError):pass
        except Exception as exc:
            with self.condition:
                if not self.closing:self.emit('error',pid=pid,error=traceback.format_exc())
            try:connection.send(dict(action='error',error=repr(exc)))
            except (OSError,EOFError):pass
        finally:
            with self.condition:
                if pid is not None:
                    self.disconnect(pid)
            connection.close()
    def finish(self):
        self.stop.set();self.monitor.join(2)
        with self.condition:
            self.closing=True;self.condition.notify_all();self.listener.close()
        for handler in self.handlers:handler.join(timeout=1)
        with self.condition:
            self.log.flush()
            clients=[json.loads(p.read_text()) for p in self.root.glob('lease_stats_rank*.json')]
            self.counts['model_calls']=sum(s['model_calls'] for s in clients)
            self.counts['fast_path_calls']=sum(s['fast_path_calls'] for s in clients)
            self.counts['policy']=dict(limit_GiB=self.ledger.limit,guard_GiB=self.ledger.guard,lease_seconds=1,lease_calls=8,
                per_worker_trim_cooldown_seconds=15,global_min_trim_interval_seconds=2,
                warm_barrier_min_reclaim_GiB=.05,warm_barrier_trim_cooldown_seconds=1,
                accounting='max(physical usage + growth, projected commitments including startup) + guard',
                peak_active_definition='leased workers, not necessarily simultaneous physical model calls',denials_definition='blocked lease requests, not client retry polls')
            if self.gate:
                self.counts['policy']['critical_fallback_min_reclaim_GiB'] = self.startup_policy.min_reclaim
            (self.root/'manager_summary.json').write_text(json.dumps(self.counts,indent=2))
            self.log.close();self.control.close();self.control_file.close()
