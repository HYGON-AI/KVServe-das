"""Repeat index transitions against full sweeps. Metadata only, no accelerators."""
import os,sys,types,time,statistics,threading,importlib.util,random,collections,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
sys.modules.setdefault('torch',types.ModuleType('torch'))
if (here/'delta').is_dir():
    base=Path(os.environ.get('KVSERVE_REFERENCE_ROOT',here.parent/'reference'))/'kvserve/adapters/store'
    ext=here/'delta/kvserve/adapters/store/cpu_blocks'
    sys.path[:0]=[str(ext),str(base)]
    def bind(name,path):
        s=importlib.util.spec_from_file_location(name,path)
        mod=importlib.util.module_from_spec(s);sys.modules[name]=mod;s.loader.exec_module(mod);return mod
    bind('cpu_memory_io_core',ext/'cpu_memory_io.py')
    bind('grouped_storage_core',base/'grouped_storage_io.py')
    bind('cpu_memory_io',here/'p50_io.py')
    bind('grouped_storage_io',here/'p50_groups.py')
from types import SimpleNamespace as Obj
from collections import OrderedDict
import cpu_memory_io,cpu_memory_io_core,grouped_storage_core,grouped_storage_io
from hbm_arena import UnifiedHBMPool
from safe_leases import RequestLeases
class Bytes:
    def __init__(self,n):self.n=n
    def numel(self):return self.n
def create(opt,n):
    Core=(cpu_memory_io if opt else cpu_memory_io_core).CPUMemoryIO
    Group=(grouped_storage_io if opt else grouped_storage_core).grouped_backend(Core)
    core=Core.__new__(Core);g=Group.__new__(Group)
    core.backends={k:Obj(index=OrderedDict())for k in ['kv','state']}
    core.arena=UnifiedHBMPool(n*4096,'cpu',pin_memory=True,storage=Bytes(n*4096))
    g.base=core;g.backends=dict(core.backends);g.backends['kv']=Obj(index=OrderedDict())
    g.members={};g.alias={};g.lock=threading.RLock()
    g.leases=RequestLeases()
    core.arena.leases=grouped_storage_core.GroupLeases(g.leases,g.members)
    return g
def transaction(g,k,key,n,fail=False):
    c=g.base;a=c.arena
    with g.lock:
        if k=='kv':g._prune_cpu()
        with a.lock:
            if key in a.entries:return 'hit'
            try:
                z=a.reserve_many([key],n)
            except RuntimeError:return 'leased'
            if fail:a.rollback(z);return 'rollback'
            a.publish(z);c.backends[k].index[key]=(0,n)
            c._sync_index()
        if k=='kv':
            names=tuple(key+':'+str(i) for i in range(4))
            g.members[key]=names
            for i,name in enumerate(names):
                g.alias[name]=(key,i*n//4,n//4,(n//4,)*4)
                g.backends[k].index[name]=(0,n//4)
            g._prune_cpu()
def view(g):
    c=g.base;a=c.arena
    return (a.entries,a.evictions,a.total_free,a.reservations,a.free_by_offset,c.backends['kv'].index,
            c.backends['state'].index,g.backends['kv'].index,g.alias,g.members)
def tests():
    rng=random.Random(1715)
    checks=0;evicts=0
    for n in (7,23,127):
        left,right=create(0,n),create(1,n)
        for j in range(2200):
            kind=rng.choice(['kv','kv','state'])
            key=kind+str(rng.randrange(n+9))
            size=rng.randint(1,4*4096)
            hold='kv'+str(rng.randrange(n+9))+':1'
            fail=j%13==0
            for g in (left,right):
                if j%31==0:g.leases.replace('0',[hold])
                if j%37==0:g.leases.release('0')
            assert transaction(left,kind,key,size,fail)==transaction(right,kind,key,size,fail)
            assert view(left)==view(right)
            checks+=1
        evicts+=left.base.arena.evictions
        assert evicts>0
    print('LRU_EQUIVALENCE',checks,'including rollback, leases, fragmentation, evictions',evicts,flush=True)
def perf():
    ref=create(0,5000);new=create(1,5000)
    for g in (ref,new):
        a=g.base.arena
        for j in range(4224):
            k='kv' if j<4096 else 'state'
            key=k+hashlib.sha256(str(j).encode()).hexdigest()
            a.entries[key]=(j*4096,4096,1600)
            g.base.backends[k].index[key]=(0,1600)
            if k=='kv':g.members[key]=(key+'-0',key+'-1',key+'-2',key+'-3')
    def run(g):
        t=time.perf_counter_ns()
        for _ in range(256):
            with g.base.arena.lock:g.base._sync_index()
        for _ in range(256):
            with g.lock:g._prune_cpu()
        return (time.perf_counter_ns()-t)/1e6
    arr=[[],[]]
    for i in range(4):
        for mode in ([0,1]if i%2==0 else[1,0]):
            arr[mode].append(run([ref,new][mode]))
    assert view(ref)==view(new)
    print('INDEX_ONLY_CPU_MS',[[round(x,3) for x in h]for h in arr])
    # Retain all four interleaved timings; one scheduling outlier must not
    # outweigh the typical cost of the index operations.
    med=list(map(statistics.median,arr))
    print('MEDIAN_INDEX_CPU_MS',med[0],med[1])
    assert med[1]<med[0], ('Median index cost did not improve',med)
if __name__=='__main__':tests();perf()
