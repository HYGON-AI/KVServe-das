"""Exercise nonsequential first touches, boundary copies and allocation failures."""
import random
import torch
from pinned_blocks import PinnedBlocks

def test():
    rng = random.Random(701)
    torch.set_num_threads(2)
    torch.manual_seed(8021)
    checks = 0
    for width, cap in [(1024,1025),(4096,65536+115),(2048,1024),(12288,123457),(256,4096)]:
        ref = torch.zeros(cap, dtype=torch.uint8)
        p = PinnedBlocks(cap, width, pin_memory=False, lazy=True)
        assert p.backed_bytes == min(width,cap) and p.numel()==cap
        chunks = list(range(len(p.blocks)))
        rng.shuffle(chunks)
        for i in chunks:
            a, b = i*width, min((i+1)*width,cap)
            if i:
                try:
                    p.transfer(a, torch.empty(b-a,dtype=torch.uint8), False)
                except RuntimeError:
                    assert p.blocks[i] is None
                else:
                    raise AssertionError('GET allocated a block')
            v=torch.randint(0,256,(b-a,),dtype=torch.uint8)
            p.transfer(a,v,True)
            ref[a:b]=v
        assert p.backed_bytes==cap and p.backed_blocks==len(chunks)
        for k in range(128):
            a=rng.randrange(cap)
            b=rng.randint(a+1,cap)
            value=torch.randint(0,256,(b-a,),dtype=torch.uint8)
            p.transfer(a,value,True)
            ref[a:b]=value
            x=torch.empty_like(ref)
            p.transfer(0,x,False)
            assert torch.equal(x,ref)
            checks+=1
        for a,n in ((-1,1),(cap,1),(cap-1,2),(0,0)):
            try:
                p.transfer(a,torch.empty(n,dtype=torch.uint8),True)
                raise AssertionError('bounds')
            except ValueError:
                pass
    p=PinnedBlocks(3*1024,1024,pin_memory=False,lazy=True)
    base=p.blocks[0].fill_(7).clone()
    orig=p._materialize
    def fail(i):
        if i==2:raise MemoryError('fixture')
        return orig(i)
    p._materialize=fail
    try:p.transfer(0,torch.zeros(3072,dtype=torch.uint8),True)
    except MemoryError:pass
    else:raise AssertionError('no allocation failure')
    assert torch.equal(p.blocks[0],base)
    p._materialize=orig
    p.transfer(0,torch.zeros(3072,dtype=torch.uint8),True)
    assert p.backed_bytes==3072
    print('CPU_FIRST_WRITE_OK',checks)
if __name__=='__main__':test()
