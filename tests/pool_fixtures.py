"""CPU runners for testing the real spawn/pipe process lifecycle."""
from contextlib import nullcontext
import json
import os
import time
from pathlib import Path


class Runner:
    def __init__(self, context):
        self.context = context
        self.calls = 0
        self.event('init_start')
        if context.get('idle_handshake') and context['rank']==1:
            request=Path(context['trace']).with_suffix('.request')
            ack=Path(context['trace']).with_suffix('.ack')
            request.touch()
            deadline=time.monotonic()+2
            while not ack.exists() and time.monotonic()<deadline:
                time.sleep(.01)
            if not ack.exists():
                raise RuntimeError('Hot standby did not service idle pressure')
        time.sleep(.03)
        if context.get('fail_init'):
            raise RuntimeError('intentional initialization failure')
        self.event('init_end')

    def event(self, kind,**values):
        # On Windows two workers appending close events can corrupt a JSON line.
        with self.context.get('trace_lock', nullcontext()), Path(self.context['trace']).open('a') as f:
            f.write(json.dumps(dict(event=kind, pid=os.getpid(),**values)) + '\n')

    def memory(self):
        return dict(reserved_gib=.5, peak_gib=1)

    def service_idle(self):
        request=Path(self.context['trace']).with_suffix('.request')
        if self.context['rank']==0 and request.exists():
            Path(self.context['trace']).with_suffix('.ack').touch()

    def run(self, items, config):
        if '_profile_steps' in config:raise RuntimeError('Warmup setting leaked into production')
        self.calls += 1
        time.sleep(.02)
        if any(x['id'] == 'fail' for x in items):
            raise RuntimeError('intentional task failure')
        rows = [dict(id=x['id'], pid=os.getpid(), calls=self.calls,
                     max_atoms=config['max_atoms'], refill=config['refill']) for x in items]
        if self.context.get('missing_result'):
            rows = rows[:-1]
        return dict(rows=rows, metrics=dict(refill_fraction=.2, occupancy=.95))

    def close(self):
        self.event('closed')


class Memory:
    def snapshot(self):
        return dict(used_gib=2, total_gib=16, committed_gib=2,
                    free_budget_gib=10, residents={})

    def environment(self, rank):
        return {}


class ProfileRunner(Runner):
    def profile(self, items, config):
        self.event('profile',steps=config.get('_profile_steps',5))
        return dict(peak_allocated_gib=.7)


class TorchProfileRunner(ProfileRunner):
    def __init__(self,context):
        import torch
        if torch.cuda.is_initialized():raise RuntimeError('CUDA was inherited')
        if not torch.equal(torch.ones(3,3)@torch.ones(3,3),torch.full((3,3),3.)):
            raise RuntimeError('CPU tensor execution failed after preload')
        super().__init__(context)
