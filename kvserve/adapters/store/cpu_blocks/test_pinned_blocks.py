# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Check byte identity, row straddling, bounds, and the live pinned path."""
import argparse,random,sys,time
from pathlib import Path
import torch
from pinned_blocks import PinnedBlocks

def trial(cap,width,cuda):
    rng=random.Random(3137)
    device='cuda' if cuda else 'cpu'
    torch.manual_seed(463)
    t=time.perf_counter()
    b=PinnedBlocks(cap,width,pin_memory=cuda)
    alloc=time.perf_counter()-t
    assert b.numel()==cap and sum(x.numel()for x in b.blocks)==cap
    if cuda:assert all(x.is_pinned()for x in b.blocks)
    # The same data touches up to four blocks, including the final short one.
    size=min(cap,2*width+255,4<<20)
    starts=[0,1,cap-size,max(0,min(cap-size,width-31)),max(0,min(cap-size,width+1))]
    starts.extend(rng.randrange(cap-size+1) for _ in range(11))
    for start in starts:
        end=min(cap,start+size)
        src=torch.randint(0,256,(end-start,),dtype=torch.uint8,device=device)
        dst=torch.zeros_like(src)
        b.transfer(start,src,True)
        if cuda:torch.cuda.current_stream().synchronize()
        b.transfer(start,dst,False)
        if cuda:torch.cuda.current_stream().synchronize()
        assert torch.equal(src,dst)
    for start,size in [(-1,1),(cap-1,2),(cap,1),(1,0)]:
        try:b.transfer(start,torch.empty(size,dtype=torch.uint8,device=device),True)
        except ValueError:continue
        raise RuntimeError('Range validation failed')
    print('PIN_OK',cap,width,len(b.blocks),'alloc_s',round(alloc,4),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--hcu',action='store_true');a.add_argument('--full',action='store_true')
    args=a.parse_args()
    torch.set_num_threads(2)
    if args.hcu:torch.cuda.set_device(0)
    for n in (4096,65536,1<<20):
        trial(4*n+4095,n,args.hcu)
    if args.full:trial(16<<30,256<<20,args.hcu)
