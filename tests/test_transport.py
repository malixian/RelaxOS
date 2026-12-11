"""CPU-only real IPC tests on Linux; no CUDA context is created."""
import mmap,os,sys,tempfile,threading,time,unittest
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Client
from pathlib import Path
from types import SimpleNamespace
from relaxos.server import LeaseServer

@unittest.skipIf(sys.platform=='win32','AF_UNIX multiprocessing transport runs on the Linux worker host')
class TransportTests(unittest.TestCase):
    def test_dynamic_registration_does_not_wait_for_unstarted_slots(self):
        with tempfile.TemporaryDirectory(prefix='relaxos_dynamic_') as folder:
            root=Path(folder);key=b'dynamic-test';socket=root/'socket'
            used=[3.0]
            read=lambda:SimpleNamespace(used=int(used[0]*2**30),total=16*2**30)
            manager=LeaseServer(socket,key,root,workers=8,limit=15,guard=1,
                                memory_provider=read,dynamic=True)
            c=Client(str(socket),family='AF_UNIX',authkey=key)
            def send(op,**extra):
                c.send(dict(operation=op,pid=123,rank=0,reserved=1,allocated=.5,**extra))
                self.assertTrue(c.poll(2),'Dynamic worker waited for unstarted slots')
                return c.recv()
            try:
                self.assertEqual(send('register')['action'],'ready')
                manager.prediction_factor=2
                grant=send('lease',peak=2,prediction_factor=1)
                self.assertEqual(grant['prediction_factor'],2)
                self.assertGreaterEqual(grant['credit'],4)
                self.assertEqual(send('warm_done')['action'],'ready')
                self.assertEqual(send('lease',peak=2)['action'],'grant')
                with self.assertRaises(RuntimeError):manager.quiescent_snapshot()
                self.assertEqual(send('idle')['action'],'ready')
                snapshot=manager.quiescent_snapshot()
                self.assertAlmostEqual(snapshot['committed_gib'],3.25)
                self.assertEqual(snapshot['residents'],{123:1})
            finally:
                c.close();manager.finish()
    def test_warm_barrier_cooperates_with_cache_reclaim(self):
        self.warm_case(4,4,4,9)
    def test_small_warm_cache_can_be_reclaimed(self):
        self.warm_case(.5,1,.5,4.4)
    def warm_case(self,first_peak,second_peak,first_cache,limit):
        with tempfile.TemporaryDirectory(prefix='nvlease_warm_') as folder:
            root=Path(folder);key=b'warm-test';socket=root/'socket'
            reserved={0:.1,1:.1};first=threading.Event()
            def read():
                used=int((2+sum(reserved.values()))*2**30)
                return SimpleNamespace(used=used,free=80*2**30-used,total=80*2**30)
            manager=LeaseServer(socket,key,root,workers=2,limit=limit,guard=1,memory_provider=read)
            def worker(rank):
                c=Client(str(socket),family='AF_UNIX',authkey=key);pid=200+rank
                def send(op,**extra):
                    c.send(dict(operation=op,pid=pid,reserved=reserved[rank],allocated=.1,**extra))
                    self.assertTrue(c.poll(5),'Warm barrier did not cooperate with reclaim')
                    result=c.recv();self.assertNotEqual(result['action'],'error');return result
                try:
                    self.assertEqual(send('register',rank=rank)['action'],'ready')
                    if rank==1:self.assertTrue(first.wait(5))
                    self.assertEqual(send('lease',peak=(first_peak if rank==0 else second_peak))['action'],'grant')
                    reserved[rank]=first_cache if rank==0 else .5
                    if rank==0:first.set()
                    reply=send('warm_done')
                    while reply['action']=='trim':
                        before=reserved[rank];reserved[rank]=.1
                        self.assertEqual(send('trimmed',released_GiB=before-.1,trim_seconds=.001)['action'],'ok')
                        reply=send('warm_done')
                    self.assertEqual(reply['action'],'ready')
                finally:c.close()
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures=[pool.submit(worker,i) for i in range(2)]
                    for future in futures:future.result(timeout=10)
                self.assertGreaterEqual(manager.counts['trims'],1)
            finally:manager.finish()
    def test_barriers_and_blocked_request_wake_without_client_polling(self):
        with tempfile.TemporaryDirectory(prefix='nvlease_') as folder:
            root=Path(folder);key=b'cpu-test-auth';socket=root/'socket'
            read=lambda:SimpleNamespace(used=5*2**30,free=75*2**30,total=80*2**30)
            manager=LeaseServer(socket,key,root,workers=2,limit=10,guard=1,memory_provider=read)
            first=threading.Event()
            def worker(rank):
                c=Client(str(socket),family='AF_UNIX',authkey=key);pid=100+rank
                def send(op,**extra):
                    c.send(dict(operation=op,pid=pid,reserved=extra.pop('reserved',1),allocated=.1,**extra))
                    self.assertTrue(c.poll(5),'Server response timeout')
                    reply=c.recv();self.assertNotEqual(reply['action'],'error');return reply
                try:
                    self.assertEqual(send('register',rank=rank,reserved=.1)['action'],'ready')
                    self.assertEqual(send('lease',peak=1)['action'],'grant')
                    self.assertEqual(send('warm_done')['action'],'ready')
                    if rank==0:
                        self.assertEqual(send('lease',peak=4.5)['action'],'grant');first.set()
                        deadline=time.monotonic()+5
                        while manager.control[0]!=2 and time.monotonic()<deadline:time.sleep(.01)
                        self.assertEqual(manager.control[0],2)
                        self.assertEqual(send('lease',peak=1)['action'],'grant')
                    else:
                        self.assertTrue(first.wait(5))
                        self.assertEqual(send('lease',peak=4.5)['action'],'grant')
                finally:c.close()
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    jobs=[pool.submit(worker,i) for i in range(2)]
                    for job in jobs:job.result(timeout=10)
                self.assertGreaterEqual(manager.counts['blocked_requests'],1)
                self.assertEqual(manager.counts['trims'],0)
            finally:manager.finish()

if __name__=='__main__':unittest.main()
