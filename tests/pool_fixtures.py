"""CPU runners for testing the real spawn/pipe process lifecycle."""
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

    def event(self, kind):
        with Path(self.context['trace']).open('a') as f:
            f.write(json.dumps(dict(event=kind, pid=os.getpid())) + '\n')

    def memory(self):
        return dict(reserved_gib=.5, peak_gib=1)

    def service_idle(self):
        request=Path(self.context['trace']).with_suffix('.request')
        if self.context['rank']==0 and request.exists():
            Path(self.context['trace']).with_suffix('.ack').touch()

    def run(self, items, config):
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
