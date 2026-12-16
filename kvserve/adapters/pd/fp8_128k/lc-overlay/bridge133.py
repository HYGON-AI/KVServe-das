# Modified by Hygon Information Technology Co., Ltd., 2026.

"""P/D adapter to the qualified 12-layer R132 kernels. One DP reader, a fresh
slot allocated by the real SGLang pool on every step. Shared C and D math.
No replaced graph runner, decoder scheduling, output ids, or input metadata.
"""
import ctypes as C, os, torch, triton, logging, hashlib, time
from pathlib import Path
import triton.language as tl
from r133kernels import _enc130, _consume_v129
import math129 as tiles
log=logging.getLogger(__name__)
compact=os.getenv('KV133_LAYOUT')=='compact'
if os.getenv('KV133_LAYOUT')not in ('compact','expanded'):raise RuntimeError('explicit KV133 layout required')
root=Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])
P=C.c_void_p;I=C.c_int;F=C.c_float
_current=None

@triton.jit
def _put133(K,V,loc,lens,rid,owner,mask,slots,fault,counts,srcK,srcV,
            cap:tl.constexpr,stride:tl.constexpr,nreq:tl.constexpr,step:tl.constexpr):
    # The model allocator issues rows incrementally, unlike the preallocated
    # 1024-token test tail. Check the exact new slot before either store.
    tid=tl.program_id(0)
    j=tid*256+tl.arange(0,256)
    r=tl.load(rid)
    n=tl.load(lens)
    if (r<=0)|(n<=0):
        return
    if (r>=nreq)|(n>stride):
        tl.atomic_or(fault,1)
        return
    slot=tl.load(loc).to(tl.int64)
    page=(slot>>6).to(tl.int32)
    if (page<=0)|(page>=cap):
        tl.atomic_or(fault,2)
        return
    if n>131072:
        x=tl.load(slots+r*stride+n-1)
        if (tl.load(owner)!=r)|(n>132096)|(x!=slot)|(tl.load(mask+page)>=0):
            tl.atomic_or(fault,4)
            return
        if tid==0:
            tl.store(counts+step,tl.load(counts+step)+1)
            tl.store(counts+12+step,n)
    off=(slot&63).to(tl.int32)
    k=tl.load(srcK+j)
    v=tl.load(srcV+j)
    ck,bk=_enc130(k)
    cv,bv=_enc130(v)
    tl.store(srcK+j,bk)
    tl.store(srcV+j,bv)
    group=(page.to(tl.int64)*2+tid)*16384
    tl.store(K+group+off*256+j%256,ck)
    tl.store(V+group+(j%256)*64+off,cv)

class State:
    def __init__(self,dev,cap):
        if cap<2064:raise ValueError('wrong KV pool')
        self.dev=dev
        self.cap=cap
        self.order=torch.zeros(2048,dtype=torch.int32,device=dev)
        self.owner=torch.full((1,),-1,dtype=torch.int32,device=dev)
        self.mask=torch.full((cap,),-1,dtype=torch.int32,device=dev)
        self.fault=torch.zeros(1,dtype=torch.int32,device=dev)
        self.counts=torch.zeros(24,dtype=torch.int32,device=dev)
        def buf(n,dt=torch.float32):return torch.empty((130,n),dtype=dt,device=dev)
        self.work=buf(512),buf(16),buf(512,torch.bfloat16),buf(32)
        self.vbuf=torch.empty((2,8,2080,32),dtype=torch.bfloat16,device=dev)
        self.keys={};self.q={};self.room=None
        self.tracked=set();self.first=True
        so=root/'read129b.so'
        assert hashlib.sha256(so.read_bytes()).hexdigest()=='ef2f7a8285c83146a2e9376a8db77f93f02efcaa64b3077fbfa448f765f016a1'
        self.lib=C.CDLL(str(so));self.fn=self.lib.read129
        self.fn.argtypes=[P]*15+[I,I,F,F,I,I,I,P];self.fn.restype=I
    def qview(self,src):
        h=src.data_ptr()
        if h not in self.q:
            if src.dtype!=torch.bfloat16 or not src.is_contiguous()or src.shape[1:]!=(16,1,128)or len(self.q)>=12:
                raise ValueError(('QSA view',tuple(src.shape),src.dtype))
            self.q[h]=(torch.full((32768,64),136,dtype=torch.uint8,device=self.dev),
                       torch.ones((32768,),dtype=torch.float32,device=self.dev))
            log.info('KV133_INDEX layer=%d cap=%d',len(self.q),len(src))
        return self.q[h]
    def write_read(self,backend,layer,batch,q,k,v,ids,m):
        pool=backend.token_to_kv_pool
        a=pool.get_key_buffer(layer.layer_id);b=pool.get_value_buffer(layer.layer_id)
        table=backend.req_to_token_pool.req_to_token
        rid=m.row_req_pool_indices
        if rid is None:rid=batch.req_pool_indices
        lens=m.sequence_lengths
        count=m.fa2_valid_counts;cu=m.fa2_cu_seqlens_k;cuq=m.fa2_cu_seqlens_q
        loc=batch.out_cache_loc
        ks,vs=backend._kv_descales(layer,a.dtype)
        if (a.shape!=(self.cap,2,64,256)or b.shape!=(self.cap,2,256,64) or a.dtype!=torch.float8_e5m2 or b.dtype!=a.dtype
             or not a.is_contiguous()or not b.is_contiguous()or ks!=1. or vs!=1. or float(layer.scaling)!=.0625
             or q.numel()!=6144 or k.numel()!=512 or v.numel()!=512 or any(t.dtype!=torch.bfloat16 for t in (q,k,v))
             or table.ndim!=2 or table.shape[1]<132096 or not table.is_contiguous() or loc.numel()!=1 or loc.dtype not in (torch.int32,torch.int64)
             or ids.shape!=(1,2051) or any(t.dtype!=torch.int32 or not t.is_contiguous()for t in (table,count,cu,cuq,rid,lens))
             or count.numel()!=1 or rid.numel()!=1 or lens.numel()!=1 or cu.numel()!=2 or cuq.numel()!=2):
            raise RuntimeError(('KV133 ABI',[(tuple(x.shape),str(x.dtype),tuple(x.stride()))for x in (a,b,q,k,v,ids,table,count,cu,cuq,rid,lens,loc)],ks,vs,layer.scaling))
        if a.data_ptr()not in self.keys:
            if len(self.keys)>=12:raise RuntimeError('unexpected extra cache')
            self.keys[a.data_ptr()]=(len(self.keys),b.data_ptr(),int(layer.layer_id))
            log.info('KV133_PROJECTION side=%s layer=%d index=%d cap=%d scale=%.4f',int(compact),layer.layer_id,len(self.keys),self.cap,float(layer.scaling))
        step,bptr,lid=self.keys[a.data_ptr()]
        if bptr!=b.data_ptr() or lid!=layer.layer_id:raise ValueError('mismatched KV views')
        self.table=table
        q=q.reshape(1,24,256).contiguous()
        k=k.contiguous();v=v.contiguous()
        ids=ids.to(torch.int32).contiguous()
        _put133[(2,)](a.view(torch.uint8),b.view(torch.uint8),loc,lens,rid,self.owner,self.mask,
                       table,self.fault,self.counts,k,v,self.cap,table.stride(0),table.shape[0],step,
                       num_warps=1,num_stages=1)
        s,peak,probs,terms=self.work
        out=torch.empty_like(q)
        args=(a,b,self.order,self.owner,self.mask,table,rid,lens,ids,count,cu,q,s,peak,self.vbuf)
        ret=self.fn(*(x.data_ptr()for x in args),table.stride(0),self.cap,1.,1.,8,
                    11 if compact else 0,2,torch.cuda.current_stream(self.dev).cuda_stream)
        if ret:raise RuntimeError(('KV133 projection failed',ret))
        tiles._tile_probs[(65,2)](s,peak,cuq,count,probs,terms,2,65,True,num_warps=2,num_stages=1)
        _consume_v129[(8,2)](self.vbuf,count,probs,terms,out,False,num_warps=2,num_stages=2)
        return out.reshape(1,-1)

def state(t):
    global _current
    if _current is None:_current=State(t.device,t.shape[0])
    if _current.dev!=t.device or _current.cap!=t.shape[0]:raise ValueError(('KV133 cache mismatch',_current.dev,t.device,_current.cap,t.shape))
    return _current

def forward(backend,layer,batch,q,k,v,ids):
    m=backend._resolve_metadata(batch)
    if not m.is_cuda_graph or not batch.forward_mode.is_decode()or getattr(batch,'spec_info',None)is not None:
        return None
    a=backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
    return state(a).write_read(backend,layer,batch,q,k,v,ids,m)

def logits(default,q,cache,table,lens,width,k_cache_fp8=None):
    if not compact or q.shape[0]!=1 or k_cache_fp8 is not None:
        return default(q,cache,table,lens,width,k_cache_fp8=k_cache_fp8)
    from sglang.srt.layers.attention.qsa.boltops_mqa import _slice_padded_decode_heads
    import query122
    c=state(cache)
    u,b=c.qview(cache)
    return query122.packed_score(u,b,_slice_padded_decode_heads(q),cache,table,lens,width)

def admit(req,receiver):
    if len(req.origin_input_ids)!=131072:return
    z=_current
    if z is None or len(z.keys)!=12 or z.room is not None:
        raise RuntimeError(('KV133 graph not ready',len(z.keys)if z else None,z.room if z else None))
    start=time.perf_counter_ns()
    k=int(req.bootstrap_room);idx=int(req.req_pool_idx)
    if not 0<idx<z.table.shape[0]:raise ValueError(('KV133 rid',idx))
    z.owner.fill_(idx);z.counts.zero_();z.fault.zero_()
    z.room=k;z.row=idx
    if compact:
        from receive133 import commit
        commit(z,receiver)
    log.info('KV133_ACQUIRE room=%d row=%d compact=%d layers=%d qsa=%d us=%.1f',
             k,idx,int(compact),len(z.keys),len(z.q),(time.perf_counter_ns()-start)/1e3)

def release(req):
    z=_current
    if z is None or z.room is None or z.room!=getattr(req,'bootstrap_room',None):return
    start=time.perf_counter_ns()
    if int(req.req_pool_idx)!=z.row:raise RuntimeError('reader freed from another request')
    if compact:
        from receive133 import retire
        retire(z)
    z.owner.fill_(-1)
    v=z.counts.tolist()
    err=z.fault.item()
    log.info('KV133_RELEASE room=%d compact=%d low=%d high=%d last_min=%d last_max=%d errors=%d us=%.1f',
             z.room,int(compact),min(v[:12]),max(v[:12]),min(v[12:]),max(v[12:]),err,(time.perf_counter_ns()-start)/1e3)
    if err or min(v[:12])!=max(v[:12]) or min(v[12:])!=max(v[12:]):
        raise RuntimeError(('KV133 writer coverage',v,err))
    z.room=None
