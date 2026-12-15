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


import os
original=split_hc_mix
@triton.jit
def _active_silu(P,T,M:tl.constexpr,R:tl.constexpr,S:tl.constexpr,BS:tl.constexpr):
    i=tl.program_id(0)*BS+tl.arange(0,BS)
    v=tl.full((BS,),0.0,tl.float32)
    for s in tl.static_range(S):
        v+=tl.load(P+s*16*R+i,i<M*R,0)
    v=v*0.25
    tl.store(T+i,v*tl.sigmoid(v),i<M*R)

def launch_down(x,down,p,config):
    bn,bk,w=config
    _down_split[(320//bn,16)](x,down,p,x.shape[0],10240,320,16,bn,bk,num_warps=w)
def launch_silu(p,t,m,config):
    bs,w=config
    if bs==0:
        _down_reduce_silu[(20,)](p,t,320,16,4,256,num_warps=4)
    else:_active_silu[(triton.cdiv(m*320,bs),)](p,t,m,320,16,bs,num_warps=w)
def launch_up(x,up,t,y,config):
    bj,br,w=config
    _up_gate[(2560//bj,)](x,up,t,y,x.shape[0],320,2560,4,bj,br,num_warps=w)

@triton.jit
def _down_compact(X,W,P,M:tl.constexpr,K:tl.constexpr,R:tl.constexpr,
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
    tl.store(P+s*R+n[None,:]+(m[:,None]*0),acc,(m[:,None]==0)&(n[None,:]<R))

@triton.jit
def _gate_compact(X,W,P,Y,BJ:tl.constexpr,HS:tl.constexpr,BR:tl.constexpr):
    # Keep the same [16,4,BJ] reduction layout as the unjoined graph.
    # Broadcasting a 2-D x here reorders the four adds on this backend.
    m=tl.arange(0,16)
    j=tl.program_id(0)*BJ+tl.arange(0,BJ)
    g=tl.arange(0,4)
    gj=tl.reshape(g[:,None]*HS+j[None,:],(4*BJ,))
    valid=tl.reshape(tl.broadcast_to(j[None,:]<HS,(4,BJ)),(4*BJ,))
    rr=tl.arange(0,BR)
    acc=tl.full((16,4*BJ),0,tl.float32)
    for k in range(tl.cdiv(320,BR)):
        r=k*BR+rr
        val=tl.full((BR,),0.,tl.float32)
        for s in tl.static_range(16):
            val+=tl.load(P+s*320+r)
        val=val*0.25
        act=(val*tl.sigmoid(val)).to(tl.bfloat16)
        a=tl.broadcast_to(act[None,:],(16,BR))
        b=tl.load(W+gj[None,:]*320+r[:,None],(r[:,None]<320)&valid[None,:],0)
        acc=tl.dot(a,b,acc)
    gate=tl.sigmoid(tl.reshape(acc,(16,4,BJ)))
    x=tl.load(X+m[:,None,None]*(4*HS)+g[None,:,None]*HS+j[None,None,:],
            (m[:,None,None]<1)&(j[None,None,:]<HS),0).to(tl.float32)
    z=tl.sum(gate*x,axis=1)/4
    tl.store(Y+m[:,None]*HS+j[None,:],z,(m[:,None]<1)&(j[None,:]<HS))

def chosen(x,down,up):
    m=x.shape[0]
    assert m in (1,2,4,8)
    if m==1 and os.getenv("QWEN_HC_ONE_JOINED","0")=="1":
        p=torch.empty((16,320),device=x.device,dtype=torch.float32)
        y=x.new_empty((1,2560))
        _down_compact[(20,16)](x,down,p,1,10240,320,16,16,128,num_warps=1)
        _gate_compact[(320,)](x,up,p,y,8,2560,64,num_warps=1)
        return y
    p=torch.empty((16,16,320),device=x.device,dtype=torch.float32)
    y=x.new_empty((m,2560))
    launch_down(x,down,p,(16,128,1))
    # The BF16 store is intentional. Never allow a compiler to fold it
    # through the next projection. Exact agreement is required on both shapes.
    t=x.new_empty((16,320))
    launch_silu(p,t,m,(64,1))
    launch_up(x,up,t,y,(8,64,1))
    return y

def split_hc_mix(x,down,up,hc,hs,split=8,bn=32,bk=256,bj=32,warps=4):
    if (os.getenv('QWEN_HC_SMALL_DECODE','0')=='1' and x.is_cuda
        and x.ndim==2 and x.shape[0] in (1,2,4,8) and x.shape[1]==10240
        and (hc,hs,split,bn,bk,bj,warps)==(4,2560,16,32,256,32,4)
        and down.shape==(320,10240) and up.shape==(10240,320)
        and x.dtype==down.dtype==up.dtype==torch.bfloat16
        and x.is_contiguous() and down.is_contiguous() and up.is_contiguous()
        and x.device==down.device==up.device):
        if not globals().get("_store14_seen",False):
            globals()["_store14_seen"]=True
            print("STORE_MODEL_HIT HC",flush=True)
        return chosen(x,down,up)
    return original(x,down,up,hc,hs,split,bn,bk,bj,warps)
