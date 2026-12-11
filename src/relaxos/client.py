"""Local lease fast path; preserve the native CHGNet CPU-output boundary."""
import atexit,json,mmap,os,time
from pathlib import Path
from multiprocessing.connection import Client

class LeaseClient:
    def __init__(self):
        import torch
        self.torch=torch;self.root=Path(os.environ['MATRIS_BENCHMARK_DIR'])
        self.rank=int(os.environ['MATRIS_RANK']);self.workers=int(os.environ['MATRIS_WORLD_SIZE']);self.pid=os.getpid()
        self.file=(self.root/'control.bin').open('r+b');self.control=mmap.mmap(self.file.fileno(),2*self.workers)
        self.connection=Client(os.environ['MANAGED_SOCKET'],family='AF_UNIX',authkey=bytes.fromhex(os.environ['MANAGED_KEY']))
        self.model=json.loads(Path(os.environ['MEMORY_ESTIMATOR']).read_text())['graph_model']
        self.credit=0;self.deadline=0;self.remaining=0;self.closed=False;self.saved=0
        self.prediction_factor=1.0
        self.stats=dict(rank=self.rank,pid=self.pid,model_calls=0,fast_path_calls=0,lease_requests=0,
            lease_wait_seconds=0,trims=0,trim_seconds=0,released_GiB=0)
        # One startup synchronization, not one per evaluation.
        torch.cuda.current_stream().synchronize()
        reply=self.send('register',rank=self.rank)
        if reply['action']!='ready':raise RuntimeError('Registration failed')
        atexit.register(self.close)
    def send(self,operation,**values):
        self.connection.send(dict(operation=operation,pid=self.pid,
            reserved=self.torch.cuda.memory_reserved()/2**30,allocated=self.torch.cuda.memory_allocated()/2**30,**values))
        reply=self.connection.recv()
        if reply['action']=='error':raise RuntimeError(reply['error'])
        return reply
    def trim(self):
        before=self.torch.cuda.memory_reserved();begun=time.perf_counter()
        # Only called between model evaluations, with no physical model active.
        self.torch.cuda.current_stream().synchronize();self.torch.cuda.empty_cache()
        elapsed=time.perf_counter()-begun;released=(before-self.torch.cuda.memory_reserved())/2**30
        self.stats['trims']+=1;self.stats['trim_seconds']+=elapsed;self.stats['released_GiB']+=released
        self.send('trimmed',released_GiB=released,trim_seconds=elapsed)
        self.credit=0;self.deadline=0;self.remaining=0
    def acquire(self,peak):
        while True:
            begun=time.perf_counter();self.stats['lease_requests']+=1
            reply=self.send('lease',peak=peak,prediction_factor=self.prediction_factor)
            self.stats['lease_wait_seconds']+=time.perf_counter()-begun
            if reply['action']=='trim':self.trim();continue
            if reply['action']!='grant':raise RuntimeError('Invalid lease reply')
            self.credit=reply['credit'];self.deadline=time.monotonic()+reply['duration'];self.remaining=reply['calls']
            self.prediction_factor=reply.get('prediction_factor',1.0)
            return
    def assert_cpu_output(self,value):
        if isinstance(value,self.torch.Tensor) and value.is_cuda:
            raise RuntimeError('Lease adapter requires native predict_graph CPU outputs')
        if isinstance(value,dict):
            for item in value.values():self.assert_cpu_output(item)
        elif isinstance(value,(list,tuple)):
            for item in value:self.assert_cpu_output(item)
    def run_model(self,original,graphs,args,kwargs):
        self.control[self.workers+self.rank]=1
        try:return original(graphs,*args,**kwargs)
        finally:self.control[self.workers+self.rank]=0
    def evaluate(self,original,graphs,*args,**kwargs):
        items=graphs if isinstance(graphs,list) else [graphs]
        features=[1,sum(len(g.atomic_number) for g in items)/512,
            sum(len(g.atom_graph) for g in items)/10000,sum(len(g.bond_graph) for g in items)/10000]
        prediction=sum(a*b for a,b in zip(features,self.model['coefficients_GiB']))
        prediction=self.prediction_factor*(1.25*(prediction+self.model['train_max_positive_residual_GiB'])+.25)
        self.stats['model_calls']+=1
        self.stats['graph_atoms_total']=self.stats.get('graph_atoms_total',0)+int(features[1]*512)
        if self.stats['model_calls']==1:
            self.acquire(prediction)
            result=self.run_model(original,graphs,args,kwargs);self.assert_cpu_output(result)
            self.torch.cuda.current_stream().synchronize()
            reply=self.send('warm_done')
            while reply['action']=='trim':
                self.trim();reply=self.send('warm_done')
            if reply['action']!='ready':raise RuntimeError('Invalid warm barrier response')
            self.credit=0;self.deadline=0;self.remaining=0
            self.save();return result
        flag=self.control[self.rank]
        if flag==1:self.trim()
        reserved=self.torch.cuda.memory_reserved()/2**30
        fast=(flag==0 and max(prediction,reserved)<=self.credit and self.remaining>0 and time.monotonic()<self.deadline)
        if fast:self.stats['fast_path_calls']+=1
        else:self.acquire(prediction)
        self.remaining-=1
        # Native CHGNet converts e/f/s tensors to CPU NumPy arrays before return.
        # No extra cudaDeviceSynchronize or release RPC is inserted here.
        result=self.run_model(original,graphs,args,kwargs)
        if time.monotonic()-self.saved>5:self.save()
        return result
    def save(self):
        self.saved=time.monotonic()
        (self.root/f'lease_stats_rank{self.rank}.json').write_text(json.dumps(self.stats,indent=2))
    def idle(self):
        """Release a reusable lease at a completed dynamic-cohort boundary."""
        self.torch.cuda.current_stream().synchronize()
        if self.control[self.rank]==1:self.trim()
        reply=self.send('idle')
        if reply['action']!='ready':raise RuntimeError('Invalid idle reply')
        self.credit=0;self.deadline=0;self.remaining=0
        self.save()
    def service_idle(self):
        """Keep hot standby responsive without creating periodic RPC traffic."""
        flag=self.control[self.rank]
        if flag==1:self.trim();self.idle()
        elif flag==2:self.idle()
    def close(self):
        if self.closed:return
        self.closed=True
        try:self.save()
        finally:
            self.connection.close();self.control.close();self.file.close()
