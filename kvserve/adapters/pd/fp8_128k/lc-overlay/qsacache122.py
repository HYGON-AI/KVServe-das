"""Private, read-only KVServe QSA cache view. Only for a fully restored owner.
No change to transport, quantizer, QSA selection or ordinary writes. This
experimental loader only accepts a bit-exact re-indexing of BF16 INT4 values.
"""
import torch
import triton
import triton.language as tl
@triton.jit
def _q122(src,idx,codes,scale,bad,cap:tl.constexpr,lines:tl.constexpr):
    r=tl.program_id(0)*lines+tl.arange(0,lines)
    j=tl.arange(0,64)
    p=tl.load(idx+r//16)
    ok=(p>0)&(p<cap)
    row=tl.where(ok,p*16+(r%16),0)
    loc=row[:,None]*128+j[None,:]*2
    lo=tl.load(src+loc)
    hi=tl.load(src+loc+1)
    a=lo.to(tl.float32)
    b=hi.to(tl.float32)
    peak=tl.max(tl.maximum(tl.abs(a),tl.abs(b)),axis=1)
    sc=tl.where(peak>0.,peak/7.,1.)
    inv=1./sc
    u=(a*inv[:,None]+tl.where(a>=0.,.5,-.5)).to(tl.int32)
    v=(b*inv[:,None]+tl.where(b>=0.,.5,-.5)).to(tl.int32)
    packed=(u+8)|((v+8)<<4)
    tl.store(codes+r[:,None]*64+j[None,:],packed.to(tl.uint8))
    tl.store(scale+r,sc)
    aa=(((packed&15)-8).to(tl.float32)*sc[:,None]).to(tl.bfloat16)
    bb=((((packed>>4)&15)-8).to(tl.float32)*sc[:,None]).to(tl.bfloat16)
    err=(aa.to(tl.int16,bitcast=True)!=lo.to(tl.int16,bitcast=True))|(bb.to(tl.int16,bitcast=True)!=hi.to(tl.int16,bitcast=True))
    invalid=tl.max(err.to(tl.int32),axis=1)|(ok==0).to(tl.int32)
    if tl.max(invalid,axis=0)!=0:
        tl.atomic_or(bad,1)
class Cache122:
    def __init__(self,sources,table):
        self.source=tuple(sources)
        if len(self.source)!=12 or table.dtype!=torch.int32 or table.shape!=(1,2080)or not table.is_cuda or not table.is_contiguous():
            raise ValueError('requires an exclusive single-row QSA table and 12 layers')
        self.table=table
        self.dev=table.device
        self.stream=torch.cuda.current_stream(self.dev)
        self.cap=sources[0].size(0)
        if self.cap!=42279 or any(x.shape!=(self.cap,16,1,128)or x.dtype!=torch.bfloat16 or x.device!=self.dev or not x.is_contiguous()for x in self.source):
            raise ValueError('unsupported QSA layout')
        self.data=[(torch.empty((32768,64),device=self.dev,dtype=torch.uint8),torch.empty((32768,),device=self.dev,dtype=torch.float32)) for k in self.source]
        self.bad=torch.empty(1,dtype=torch.int32,device=self.dev)
        self.host=torch.empty(1,dtype=torch.int32,pin_memory=True)
        self.live=False
    def build(self):
        self.live=False
        if torch.cuda.current_stream(self.dev)!=self.stream:
            raise RuntimeError('wrong stream')
        self.bad.zero_()
        for k,(code,sc) in zip(self.source,self.data):
            _q122[(4096,)](k,self.table,code,sc,self.bad,self.cap,8,num_warps=4,num_stages=1)
        self.host.copy_(self.bad,non_blocking=True)
        self.stream.synchronize()
        self.live=self.host.item()==0
        if not self.live:
            raise RuntimeError('unsupported QSA values or page addresses; leave restored BF16 untouched')
