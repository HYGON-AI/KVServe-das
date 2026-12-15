import os,json,time,statistics as st
import torch
from cache_read import read_history
torch.set_num_threads(2)
torch.cuda.set_device(0)
torch.manual_seed(1456)
os.environ.setdefault('KVSERVE_FP8_CACHE_ND','/src/libcache-nd.so')
def ref(k,v,table,ids,lengths):
    ka=[];va=[]
    for i,r in enumerate(ids.tolist()):
        t=table[r,:lengths[i]].long()
        s=t//64;o=t%64
        ka.append(k[s,:,o,:]);va.append(v[s,:,:,o])
    lens=torch.tensor(lengths,device=k.device,dtype=torch.int32)
    cu=torch.nn.functional.pad(lens.cumsum(0),(1,0))
    return torch.cat(ka).contiguous(),torch.cat(va).contiguous(),lens,cu
n=21760
k=torch.randint(0,256,(n,1,64,256),device='cuda',dtype=torch.uint8).view(torch.float8_e5m2)
v=torch.randint(0,256,(n,1,256,64),device='cuda',dtype=torch.uint8).view(torch.float8_e5m2)
def one(B,L,ix64,r64,shuffle,timing):
    ids=torch.randperm(B+2,device='cuda',dtype=torch.int64 if r64 else torch.int32)[:B]
    stride=L+128
    tab=torch.empty((B+2,stride),device='cuda',dtype=torch.int64 if ix64 else torch.int32)
    pages=torch.randperm(n,device='cuda')[:B*((L+63)//64)].view(B,-1)
    seqs=(pages[:,:,None]*64+torch.arange(64,device='cuda')).reshape(B,-1)[:,:L]
    if shuffle:seqs=seqs[:,torch.randperm(L,device='cuda')]
    tab[ids,:L]=seqs.to(tab.dtype)
    args=k,v,tab,ids,[L]*B
    expected=ref(*args)
    out=read_history(*args)
    for a,b in zip(expected,out):
        assert a.dtype==b.dtype and a.shape==b.shape
        assert torch.equal(a.view(torch.uint8),b.view(torch.uint8)),(B,L,ix64,r64,shuffle,a.shape,a.dtype)
    del out,expected
    if not timing:return
    results=[[],[]]
    for i in range(10):
        for j in ((0,1) if i%2==0 else (1,0)):
            fn=(ref,read_history)[j]
            torch.cuda.synchronize()
            t=time.perf_counter()
            out=fn(*args)
            torch.cuda.synchronize()
            results[j].append((time.perf_counter()-t)*1000)
            del out
    a,b=results
    print('COMPONENT',json.dumps(dict(b=B,L=L,reference_ms=st.median(a),candidate_ms=st.median(b),faster=sum(y<x for x,y in zip(a,b)),trials=10,
                                     speedup=st.median(a)/st.median(b),byte_equal=True)),flush=True)
torch.cuda.synchronize()
with torch.cuda.stream(torch.cuda.Stream()):
    for j in range(4):
        for sh in (False,True):
            for L in (1,31,64,65,127,128,1024,2061):
                one(3,L,j&1,j&2,sh,False)
    for b in (4,8,12):one(b,66036,False,True,False,True)
    one(20,65536,False,True,False,True)
    one(20,65536,False,False,False,True)
print('FP8_GATHER_OK 69',flush=True)
