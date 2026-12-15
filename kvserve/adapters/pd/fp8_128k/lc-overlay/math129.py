"""Inactive candidate. Prepare QK tiles and their original online-softmax coefficients concurrently."""
import torch
import triton
import triton.language as tl

@triton.jit
def _score_and_max(q,k,start,qr,count,s,local,sm,qn:tl.constexpr,hn:tl.constexpr,heads:tl.constexpr,n:tl.constexpr):
    tile=tl.program_id(0)
    bh=tl.program_id(1)
    h,b=bh%hn,bh//hn
    qid=tl.load(qr+b)
    length=tl.load(count+b)
    if tile*32>=length or qid>=tl.load(qr+b+1):
        return
    first=tl.load(start+b).to(tl.int64)
    y=tl.arange(0,16)
    z=tl.arange(0,256)
    x=tl.arange(0,32)
    pos=tile*32+x
    query=tl.load(q+(qid*qn+h*heads+y[:,None])*256+z[None,:],mask=y[:,None]<heads,other=0.)
    query=(query*sm*1.4426950408).to(query.dtype)
    keys=tl.load(k+((first+pos[None,:])*hn+h)*256+z[:,None],mask=pos[None,:]<length,other=0.)
    dot=tl.dot(query,keys)
    dot=tl.where(pos[None,:]<length,dot,-float("inf"))
    off=bh*n+tile
    tl.store(s+off*512+y[:,None]*32+x[None,:],dot)
    tl.store(local+off*16+y,tl.max(dot,1))

@triton.jit
def _tile_probs(s,local,qr,count,probs,terms,hn:tl.constexpr,n:tl.constexpr,anchor:tl.constexpr):
    tile=tl.program_id(0)
    bh=tl.program_id(1)
    b=bh//hn
    if tile*32>=tl.load(count+b) or tl.load(qr+b)>=tl.load(qr+b+1):
        return
    lane=tl.arange(0,16)
    t=tl.arange(0,128)
    off=bh*n+tile
    idx=off*512+lane[:,None]*32+tl.arange(0,32)[None,:]
    raw=tl.load(s+idx)
    peak=tl.load(local+(bh*n+t[:,None])*16+lane[None,:],mask=t[:,None]<tile,other=-float('inf'))
    old=tl.max(peak,axis=0)
    mx=tl.maximum(old,tl.load(local+off*16+lane))
    a=tl.math.exp2(old-mx)
    if anchor:
        # Retain the native dot-accumulator layout for the row sum.
        raw=tl.dot(tl.full([16,16],0.,tl.bfloat16),tl.full([16,32],0.,tl.bfloat16),raw)
    p=tl.math.exp2(raw-mx[:,None])
    tl.store(probs+idx,p.to(tl.bfloat16))
    tl.store(terms+off*32+lane,a)
    tl.store(terms+off*32+16+lane,tl.sum(p,1))

@triton.jit
def _apply_v(v,start,qr,count,probs,terms,out,qn:tl.constexpr,hn:tl.constexpr,heads:tl.constexpr,n:tl.constexpr,w:tl.constexpr):
    bh=tl.program_id(1)
    b,h=bh//hn,bh%hn
    qid=tl.load(qr+b)
    if qid>=tl.load(qr+b+1):
        return
    length=tl.load(count+b)
    first=tl.load(start+b).to(tl.int64)
    y=tl.arange(0,16)
    z=tl.program_id(0)*w+tl.arange(0,w)
    x=tl.arange(0,32)
    norm=tl.zeros([16],tl.float32)
    acc=tl.zeros([16,w],tl.float32)
    for tile in range(0,tl.cdiv(length,32)):
        off=bh*n+tile
        pos=tile*32+x
        val=tl.load(v+((first+pos[:,None])*hn+h)*256+z[None,:],mask=pos[:,None]<length,other=0.)
        alpha=tl.load(terms+off*32+y)
        psum=tl.load(terms+off*32+16+y)
        weight=tl.load(probs+off*512+y[:,None]*32+x[None,:])
        acc=tl.dot(weight,val,acc*alpha[:,None])
        norm=norm*alpha+psum
    tl.store(out+(qid*qn+h*heads+y[:,None])*256+z[None,:],acc/norm[:,None],mask=y[:,None]<heads)

