"""Single-counted commitments and rare cache-reclaim selection (GiB units)."""
import math


class PressureGate:
    """Soft concurrency cap on top of the hard byte budget, sampled at 10 Hz."""

    def __init__(self):
        self.level = 0
        self.cap = None
        self.cool_samples = 0
        self.participants = 0

    def update(self, used, total, participants):
        fraction = used / total
        level = 2 if fraction >= .93 else 1 if fraction >= .88 else 0
        if level > self.level:
            # Anchor the episode once. Repeated samples of the same pressure
            # must not keep reducing the cap as workers return their credits.
            if not self.level:
                self.participants = max(1, participants)
            self.level = level
            self.cool_samples = 0
        elif self.level and fraction < (.86 if self.level == 2 else .80):
            self.cool_samples += 1
            if self.cool_samples < 5:
                return
            self.level = 0 if fraction < .80 else 1
            self.cool_samples = 0
        else:
            self.cool_samples = 0
            return
        if self.level:
            self.cap = max(1, int(self.participants * (.50 if self.level == 2 else .75)))
        else:
            self.cap = None


def choose_yield(credits,residents,flags,waiters,busy):
    if any(flag==2 for flag in flags.values()):return None
    candidates=[(credit-residents[pid],not busy.get(pid,False),pid) for pid,credit in credits.items()
        if pid not in waiters and flags.get(pid,0)==0 and credit-residents[pid]>.1]
    return max(candidates)[2] if candidates else None

class LeaseBudget:
    def __init__(self,limit,guard,external):
        self.limit=limit;self.guard=guard;self.external=external
        self.residents={};self.allocated={};self.credits={}
        # One background start at a time. The envelope includes CUDA context
        # and warmup costs, even before the new process has a PID.
        self.startup_gib = 0.0
        self.startup_pid = None
    def report(self,pid,reserved,allocated):
        if not (math.isfinite(reserved) and math.isfinite(allocated) and 0<=allocated<=reserved):
            raise ValueError('Invalid allocator counters')
        self.residents[pid]=reserved;self.allocated[pid]=allocated
    @property
    def committed(self):
        total = self.external + self.startup_gib
        for pid, resident in self.residents.items():
            charge = max(resident, self.credits.get(pid, 0))
            if pid == self.startup_pid:
                charge = max(0, charge - self.startup_gib)
            total += charge
        return total
    def finish_startup(self):
        # Preserve the unreported part of the envelope until the next idle
        # calibration. No board-wide recalibration is safe during production.
        if self.startup_pid in self.residents:
            self.external += max(0, self.startup_gib - self.residents[self.startup_pid])
        self.startup_gib = 0.0
        self.startup_pid = None
    def drop_lease(self,pid,reserved,allocated):
        self.report(pid,reserved,allocated);self.credits.pop(pid,None)
    def projected(self, pid, peak, actual_used):
        reserved=self.residents[pid]
        covered = max(reserved, self.startup_gib) if pid == self.startup_pid else reserved
        expected = self.committed + max(0, peak - covered)
        # A promise covers future bytes in the ledger only. NVML measures
        # current physical usage, so growth above the resident is still real.
        actual = (actual_used or 0) + max(0, peak - reserved)
        return max(expected, actual)
    def can_fit(self,pid,peak,actual_used=None):
        return self.projected(pid, peak, actual_used) + self.guard <= self.limit
    def try_lease(self,pid,peak,reserved,allocated,actual_used=None):
        if not math.isfinite(peak) or peak<0:raise ValueError('Invalid predicted peak')
        self.drop_lease(pid,reserved,allocated)
        candidate=max(peak,reserved)
        if not self.can_fit(pid,peak,actual_used):return False
        self.credits[pid]=candidate;return True
    def remove(self,pid):
        for d in (self.residents,self.allocated,self.credits):d.pop(pid,None)

class ReclaimPolicy:
    def __init__(self,cooldown=15,min_reclaim=1):
        self.cooldown=cooldown;self.min_reclaim=min_reclaim;self.last={}
    def mark(self,pid,now):self.last[pid]=now
    def choose(self,residents,next_peaks,pressure,now,pending):
        if not pressure or pending:return None
        candidates=[]
        for pid,(r,a) in residents.items():
            if r-a<self.min_reclaim or now-self.last.get(pid,float('-inf'))<self.cooldown:continue
            score=(r-max(a,next_peaks.get(pid,r)),r-a)
            candidates.append((score,pid))
        return max(candidates)[1] if candidates else None
