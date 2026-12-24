"""Replay the installed allocator's methods without loading a model."""
import ast,hashlib,statistics,sys,random,time,os,types,functools
from pathlib import Path
import torch
acc='--device' in sys.argv
try:import resource
except ImportError:resource=None
here=Path(__file__).resolve().parent
if acc:
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    p=Path('/usr/local/lib/python3.10/dist-packages/sglang/srt/mem_cache/allocator/paged.py')
    from lc_ingress_cap import release_unique
else:
    torch.set_num_threads(1)
    p=Path(os.environ.get('KVSERVE_REFERENCE_ROOT',here.parent/'reference'))/'sglang/python/sglang/srt/mem_cache/allocator/paged.py'
    from p50_page import release_unique
dev='cuda'if acc else'cpu'
source=p.read_bytes()
tree=ast.parse(source)
target=next(c for c in tree.body if getattr(c,'name',None)=='PagedTokenToKVPoolAllocator')
methods=[m for m in target.body if getattr(m,'name',None)in('free','_release_page_ids')]
assert len(methods)==2 and b'torch.isin' in source
print('ALLOCATOR',hashlib.sha256(source).hexdigest(),'backend',dev)
class Pool:
    def __init__(self,n,free,held,sort):
        self.num_pages=n
        self.page_size=64
        self.is_not_in_free_group=True
        self.debug_mode=False
        self.need_sort=sort
        self.free_pages=free.clone();self.release_pages=held.clone()
        self.free_group=[]
    @staticmethod
    def _copy_for_free_group(x):return x.clone()
for fn in methods:
    ns={'torch':torch}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),ns)
    setattr(Pool,fn.name,ns[fn.name])
def go(pool,x,fast):
    if not fast or not release_unique(torch,pool,x):pool.free(x)
def barrier():
    if acc:torch.cuda.synchronize()
def faults():
    return resource.getrusage(resource.RUSAGE_THREAD).ru_minflt if resource else 0
rng=random.Random(149)
torch.manual_seed(150)
def array(a):return torch.tensor(a,dtype=torch.int64,device=dev)
def check(q,r):
    assert torch.equal(q.free_pages,r.free_pages)and torch.equal(q.release_pages,r.release_pages)
    assert len(q.free_group)==len(r.free_group)and all(torch.equal(u,v) for u,v in zip(q.free_group,r.free_group))
n=20456
free=array(list(range(16600,n+1)))
held=array(list(range(16400,16600)))
xs=[array(list(range((100+12*j)*64,(108+12*j)*64)))for j in range(16)]
def timed(fast,inputs):
    q=Pool(n,free,held,True);barrier()
    f0=faults();t0=time.perf_counter_ns()
    for idx in inputs:go(q,idx,fast)
    barrier();t=(time.perf_counter_ns()-t0)/1e6
    return t,faults()-f0,q
def phase(label,op):
    barrier()
    ft=faults();ns=time.perf_counter_ns();y=op();barrier()
    print('NATIVE_PHASE',label,round((time.perf_counter_ns()-ns)/1e6,4),'minflt',faults()-ft,flush=True)
    return y
if acc:
    p0=phase('page_divide',lambda:xs[0]//64)
    p1=phase('unique',lambda:torch.unique(p0))
    p2=phase('filter_positive',lambda:p1[p1>0])
    p3=phase('isin_free',lambda:torch.isin(p2,free))
    p4=phase('drop_free',lambda:p2[~p3])
    p5=phase('isin_release',lambda:torch.isin(p4,held))
    p6=phase('drop_release',lambda:p4[~p5])
    phase('cat',lambda:torch.cat((p6,held)))
cold=timed(False,xs[:1]);other=timed(True,xs[:1])
check(cold[2],other[2])
print('METHOD_CALL ms/faults',cold[:2],other[:2])
stats=[[],[]]
for i in range(8):
    got=[]
    for fast in ((False,True)if i%2==0 else (True,False)):
        t,f,q=timed(fast,xs);got.append(q);stats[int(fast)].append(t)
    check(*got)
print('BATCH_16_MS',*[[round(x,3)for x in per] for per in stats])
num=0
for n in (16,241,20456):
    for sort in [True,False]:
        free=array(range(1,n,11));held=array(range(2,n,13))
        for repeat in range(34):
            a=Pool(n,free,held,sort);b=Pool(n,free,held,sort)
            cnt=[0,1,9,63,64,65,128,129,500,512,8192,65536][repeat%12]
            x=torch.randint(low=-64,high=(n+1)*64,size=(cnt,),device=dev,dtype=torch.int32 if repeat%3==1 else torch.int64)
            if repeat==4:x[0]=(n+3)*64
            if repeat%5==4:x=x[::2]
            if repeat%7==1:a.is_not_in_free_group=b.is_not_in_free_group=False
            c=x.clone()
            for j in range(2):
                go(a,x,False);go(b,x,True)
                check(a,b);num+=1
            assert torch.equal(x,c)
q=Pool(32,array([]),array([]),False)
q.debug_mode=True
assert not release_unique(torch,q,array([80]))
print('PAGE_RETURN_EQUIVALENT',num,'including zero,dummy,unordered,duplicate,int32,int64,out-of-range,deferred and pending releases')
med=list(map(statistics.median,stats))
print('MEDIAN_PAGE_RETURN',med[0],med[1],med[0]/med[1])
if acc:
    assert med[1]<med[0] and sum(b<a for a,b in zip(*stats))>=6
    print('PAGE_COMPONENT_OK')
