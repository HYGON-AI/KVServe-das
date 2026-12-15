"""Regression test for on-demand backing vs the old single-extent CPU LRU."""
from pathlib import Path
import sys
import importlib.util
import random
import torch

here=Path(__file__).resolve().parent
assert (here.parent/'safe_leases.py').exists()
sys.path[:0]=[str(here),str(here.parent)]
from pinned_blocks import PinnedBlocks
from hbm_arena import UnifiedHBMPool
from safe_leases import RequestLeases

def run():
    src=here.parent/'hbm_arena.py'
    spec=importlib.util.spec_from_file_location('original_pool',src)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.set_num_threads(1)
    torch.manual_seed(73542)
    rng=random.Random(76521)
    count=0
    evicted=0
    for size,block in [(128*1024,4096),(240*1024,32768),(1024*1024,65536)]:
        backing=PinnedBlocks(size,block,pin_memory=False,lazy=True)
        other=mod.UnifiedHBMPool(size,'cpu',pin_memory=False)
        new=UnifiedHBMPool(size,'cpu',pin_memory=True,storage=backing)
        for pool in (other,new):pool.leases=RequestLeases()
        for j in range(800):
            if j%17==0:
                leased=list(other.entries)[:2]
                for x in (other,new):x.leases.replace('test',leased)
            if j%17==9:
                for x in (other,new):x.leases.release('test')
            key='obj-'+str(j)
            n=rng.randint(1,min(24576,size//8))
            a=other.reserve_many([key],n)
            b=new.reserve_many([key],n)
            assert a==b
            off,charged,amount=a[key]
            assert amount==n
            if j%19==0:
                other.rollback(a)
                new.rollback(b)
            else:
                v=torch.randint(0,256,(n,),dtype=torch.uint8)
                other.buffer[off:off+n].copy_(v)
                backing.transfer(off,v,True)
                other.publish(a)
                new.publish(b)
            assert list(new.entries.items())==list(other.entries.items())
            assert new.evictions==other.evictions
            assert new.total_free==other.total_free and new.free_by_offset==other.free_by_offset
            assert 0<=size-new.total_free<=backing.backed_bytes<=size
            if new.entries:
                keys=rng.sample(list(other.entries), min(3,len(other.entries)))
                assert other.snapshot(keys)==new.snapshot(keys)
                for k in keys:
                    o,_,width=new.entries[k]
                    value=torch.empty(width,dtype=torch.uint8)
                    backing.transfer(o,value,False)
                    assert torch.equal(other.buffer[o:o+width],value)
                    count+=1
        assert new.evictions
        evicted+=new.evictions
    print('LRU_POLICY_OK',count,'reads',evicted,'evictions')
if __name__=='__main__':run()
