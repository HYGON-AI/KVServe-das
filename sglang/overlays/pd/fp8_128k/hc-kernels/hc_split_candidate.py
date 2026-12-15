"""LC-only decode HC candidate: replace device-wide spin barriers with launches.

Same FP32 down accumulation, BF16 SiLU intermediate, FP32 up/gating math.
No change to attention states, compression format, or RAW implementation.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _down_split(X,W,P,M:tl.constexpr,K:tl.constexpr,R:tl.constexpr,
                SPLIT:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    s=tl.program_id(1)
    m=tl.arange(0,16)
    k=s*(K//SPLIT)+tl.arange(0,BK)
    acc=tl.full((16,BN),0,tl.float32)
    for t in range(tl.cdiv(K//SPLIT,BK)):
        kk=k+t*BK
        x=tl.load(X+m[:,None]*K+kk[None,:],(m[:,None]<M)&(kk[None,:]<(s+1)*(K//SPLIT)),0)
        w=tl.load(W+n[None,:]*K+kk[:,None],(n[None,:]<R)&(kk[:,None]<(s+1)*(K//SPLIT)),0)
        acc=tl.dot(x,w,acc)
    tl.store(P+(s*16+m[:,None])*R+n[None,:],acc,n[None,:]<R)

@triton.jit
def _down_reduce_silu(P,T,R:tl.constexpr,SPLIT:tl.constexpr,HC:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    v=tl.full((B,),0,tl.float32)
    for s in tl.static_range(SPLIT):v+=tl.load(P+s*16*R+i,i<16*R,0)
    v=v/HC
    tl.store(T+i,v*tl.sigmoid(v),i<16*R)

@triton.jit
def _up_gate(X,W,T,Y,M:tl.constexpr,R:tl.constexpr,HS:tl.constexpr,
             HC:tl.constexpr,BJ:tl.constexpr,BR:tl.constexpr):
    m=tl.arange(0,16)
    j=tl.program_id(0)*BJ+tl.arange(0,BJ)
    g=tl.arange(0,HC)
    gj=tl.reshape(g[:,None]*HS+j[None,:],(HC*BJ,))
    valid=tl.reshape(tl.broadcast_to(j[None,:]<HS,(HC,BJ)),(HC*BJ,))
    rr=tl.arange(0,BR)
    acc=tl.full((16,HC*BJ),0,tl.float32)
    for k in range(tl.cdiv(R,BR)):
        r=k*BR+rr
        a=tl.load(T+m[:,None]*R+r[None,:],r[None,:]<R,0)
        b=tl.load(W+gj[None,:]*R+r[:,None],(r[:,None]<R)&valid[None,:],0)
        acc=tl.dot(a,b,acc)
    gate=tl.sigmoid(tl.reshape(acc,(16,HC,BJ)))
    x=tl.load(X+m[:,None,None]*(HC*HS)+g[None,:,None]*HS+j[None,None,:],
              (m[:,None,None]<M)&(j[None,None,:]<HS),0).to(tl.float32)
    y=tl.sum(gate*x,axis=1)/HC
    tl.store(Y+m[:,None]*HS+j[None,:],y,(m[:,None]<M)&(j[None,:]<HS))

def split_hc_mix(x,down,up,hc,hs,split=8,bn=32,bk=256,bj=32,warps=4):
    m,k=x.shape;r=down.shape[0]
    assert 0<m<=16 and k%split==0 and k==hc*hs
    partial=torch.empty((split,16,r),device=x.device,dtype=torch.float32)
    t=torch.empty((16,r),device=x.device,dtype=x.dtype)
    out=torch.empty((m,hs),device=x.device,dtype=x.dtype)
    _down_split[(triton.cdiv(r,bn),split)](x,down,partial,m,k,r,split,bn,bk,num_warps=warps)
    _down_reduce_silu[(triton.cdiv(16*r,256),)](partial,t,r,split,hc,256,num_warps=4)
    _up_gate[(triton.cdiv(hs,bj),)](x,up,t,out,m,r,hs,hc,bj,64,num_warps=warps)
    return out
