"""One cold and ten alternating warm validations. Invalid pages must still fail."""
import os,time,statistics
import torch
from idx_reference import _page_rows
from idx_rows import page_rows
os.environ.setdefault('KVSERVE_FP8_PAGE_ROWS','/src/libpage-rows.so')
torch.set_num_threads(2)
torch.cuda.set_device(0)
torch.manual_seed(37210)
count=0
def trial(pages):
    global count
    limit=65536
    ids=(torch.randperm(limit,device='cuda')[:pages,None]*64+torch.arange(64,device='cuda')).flatten()
    expected=ids[::64]//64
    temp=torch.full((pages+5,),-2,dtype=torch.int64,device='cuda')
    def run(j,bad=False):
        global count
        temp[:1].zero_()
        torch.cuda.synchronize()
        t=time.perf_counter_ns()
        if j:
            ok=page_rows(ids,temp,pages,limit)
            assert ok
        else:
            _page_rows[(pages,)](ids,temp,pages,limit,num_warps=1)
        torch.cuda.synchronize()
        elapsed=(time.perf_counter_ns()-t)/1e6
        assert (temp[0].item()==int(bad))
        assert bool((temp[pages+1:]==-2).all())
        if not bad:assert torch.equal(temp[1:pages+1],expected)
        count+=1
        return elapsed
    if pages>=4096:
        cold1=run(1);cold0=run(0)
        samples=[[],[]]
        for i in range(10):
            for j in (i%2,1-i%2): samples[j].append(run(j))
        print('INDEX_COMPONENT pages=%d first_triton=%.3f first_hip=%.3f warm_triton=%.4f warm_hip=%.4f ms'%(pages,cold0,cold1,*[statistics.median(v)for v in samples]),flush=True)
    else:run(1);run(0)
    # A malformed sequence, misaligned, out of range, or negative.
    for ix,val in ((1,-7),(-1,-1),(0,3),(0,64*limit),(0,-64),(0,2**63-1)):
        z=ids[ix].clone()
        ids[ix]=val
        run(1,True);run(0,True)
        ids[ix]=z
    assert not page_rows(ids,temp[:pages],pages,limit)
    assert not page_rows(ids[:-1],temp,pages,limit)
with torch.cuda.stream(torch.cuda.Stream()):
    for i in (8192,16384,4096,1,2,3,4,7,1024,11235):trial(i)
print('PAGE_ROWS_OK',count,flush=True)
