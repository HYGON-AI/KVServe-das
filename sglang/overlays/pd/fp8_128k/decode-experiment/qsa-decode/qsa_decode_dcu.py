import os as _os
import torch
import triton
import triton.language as tl

@triton.jit
def _gather_selected_hcu(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    page_size: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    k_sp: tl.constexpr,
    k_sh: tl.constexpr,
    k_so: tl.constexpr,
    k_sd: tl.constexpr,
    v_sp: tl.constexpr,
    v_sh: tl.constexpr,
    v_so: tl.constexpr,
    v_sd: tl.constexpr,
    ok0: tl.constexpr,
    ok1: tl.constexpr,
    ok2: tl.constexpr,
    ov0: tl.constexpr,
    ov1: tl.constexpr,
    ov2: tl.constexpr,
    k_scale,
    v_scale,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DEQUANTIZE_FP8: tl.constexpr,
):
    """Gather selected tokens from HCU FA paged KV into packed NHD rows.

    K is (pages, heads, page, dim); V is (pages, heads, dim, page). Physical
    slots are page * page_size + offset, matching MHATokenToKVPool.set_kv_buffer
    under SGLANG_KV_LAYOUT_HCU_FA. This does not change the pool layout.
    """
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    ).to(tl.int64)
    page = slots // page_size
    off = slots % page_size
    k_ptrs = (
        k
        + page[:, None] * k_sp
        + head * k_sh
        + off[:, None] * k_so
        + dims[None, :] * k_sd
    )
    v_ptrs = (
        v
        + page[:, None] * v_sp
        + head * v_sh
        + off[:, None] * v_so
        + dims[None, :] * v_sd
    )
    dst = (pack_start + cols)[:, None]
    mask = valid[:, None] & (dims[None, :] < dim)
    k_dst = out_k + dst * ok0 + head * ok1 + dims[None, :] * ok2
    v_dst = out_v + dst * ov0 + head * ov1 + dims[None, :] * ov2
    k_values = tl.load(k_ptrs, mask=mask, other=0.0)
    v_values = tl.load(v_ptrs, mask=mask, other=0.0)
    if DEQUANTIZE_FP8:
        k_values = k_values.to(tl.float32) * k_scale
        v_values = v_values.to(tl.float32) * v_scale
    tl.store(k_dst, k_values, mask=mask)
    tl.store(v_dst, v_values, mask=mask)



@triton.jit
def _decode_vslice(
    q,
    k,
    v,
    out,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    k_scale,
    v_scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    VALUE_N: tl.constexpr,
    KV_IS_FP8: tl.constexpr,
):
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return
    k_start = tl.load(cu_k + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    row_topk = tl.minimum(topk, visible)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    out_d = tl.program_id(2) * VALUE_N + tl.arange(0,VALUE_N)
    q_values = tl.load(
        q
        + query * sq_m
        + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + k_start * sk_n + group * sk_h
    v_base = v + k_start * sv_n + group * sv_h
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, VALUE_N], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        # The packed K/V rows already follow QSA selection order.
        token = current
        valid = current < row_topk
        keys = tl.load(
            k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        if KV_IS_FP8:
            keys = keys.to(q_values.dtype)
        values = tl.load(
            v_base + token[:, None] * sv_n + out_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        if KV_IS_FP8:
            values = values.to(q_values.dtype)
        scores = tl.dot(q_values, keys)
        if KV_IS_FP8:
            scores *= k_scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        if KV_IS_FP8:
            accumulator = (
                accumulator * alpha[:, None]
                + tl.dot(probabilities.to(values.dtype), values) * v_scale
            )
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype), values, accumulator * alpha[:, None]
            )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + out_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def project(q,k,v,cuq,cuk,counts,sm,topk,width,warps,stages):
    batch,qn,dim=q.shape
    hn=k.shape[1]
    assert qn%hn==0 and 0<qn//hn<=16 and dim==256
    out=torch.empty_like(q)
    _decode_vslice[(1,batch*hn,256//width)](
        q,k,v,out,cuq,cuk,counts,sm,1.0,1.0,topk,
        *q.stride(),*k.stride(),*v.stride(),*out.stride(),
        hn,qn//hn,16,32,256,width,False,
        num_warps=warps,num_stages=stages)
    return out

def gather(k,v,table,rid,idx,lens,cuk,ko,vo,ks,vs,block,warps):
    pages,hn,ps,d=k.shape
    batch,top=idx.shape
    _gather_selected_hcu[(batch,hn,triton.cdiv(top,block))](
        k,v,table,rid,idx,lens,cuk,ko,vo,top,hn,d,ps,table.stride(0),idx.stride(0),
        *k.stride(),v.stride(0),v.stride(1),v.stride(3),v.stride(2),*ko.stride(),*vo.stride(),
        ks,vs,block,d,True,num_warps=warps)

def packed_decode(q,k,v,table,rid,idx,lens,cuq,cuk,counts,ko,vo,ks,vs,sm):
    if (_os.getenv("QWEN_QSA_CHECKED_COPY")=="1" and table.stride(1)==1
            and (idx.shape[0]>=4 or (idx.shape[0]==2 and k.shape[1]==2)) and
            all(t.is_contiguous() for t in (k,v,idx,ko,vo,rid,lens,cuk))):
        gather_blocks(k,v,table,rid,idx,lens,cuk,ko,vo,ks,vs,32,4,True)
    else:
        gather(k,v,table,rid,idx,lens,cuk,ko,vo,ks,vs,16,2)
    if _os.getenv("QWEN_QSA_ORDERED_TILES")=="1":
        return attend(q,ko,vo,cuq,cuk,counts,sm,idx.shape[1],32,2,2,2,2,True)
    return project(q,ko,vo,cuq,cuk,counts,sm,idx.shape[1],32,2,2)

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

def attend(q,k,v,cuq,cuk,counts,sm,topk,w,warps,stages,sw=2,pw=2,anchor=True):
    batch,qn,d=q.shape
    hn=k.shape[1];g=qn//hn
    n=triton.cdiv(topk,32)
    assert 0<g<=16 and g*hn==qn and d==256 and n<=128
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    size=batch*hn*n
    s=torch.empty((size,512),dtype=torch.float32,device=q.device)
    peaks=torch.empty((size,16),dtype=torch.float32,device=q.device)
    p=torch.empty((size,512),dtype=torch.bfloat16,device=q.device)
    terms=torch.empty((size,32),dtype=torch.float32,device=q.device)
    out=torch.empty_like(q)
    _score_and_max[(n,batch*hn)](q,k,cuk,cuq,counts,s,peaks,sm,qn,hn,g,n,num_warps=sw,num_stages=1)
    _tile_probs[(n,batch*hn)](s,peaks,cuq,counts,p,terms,hn,n,anchor,num_warps=pw,num_stages=1)
    _apply_v[(256//w,batch*hn)](v,cuk,cuq,counts,p,terms,out,qn,hn,g,n,w,num_warps=warps,num_stages=stages)
    return out

@triton.jit
def _pack_hcu(k,v,table,rid,idx,lens,cu,ko,vo,ks,vs,
        stride:tl.constexpr,top:tl.constexpr,H:tl.constexpr,N:tl.constexpr,span:tl.constexpr):
    r,h,b=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    row=tl.load(rid+r).to(tl.int64)
    length=tl.load(lens+r)
    first=tl.load(cu+r)
    count=tl.load(cu+r+1)-first
    pos=b*N+tl.arange(0,N)
    where=tl.load(idx+r*top+pos,mask=pos<top,other=-1)
    valid=(pos<count)&(where>=0)&(where<length)
    slot=tl.load(table+row*stride+tl.where(valid,where,0),mask=valid,other=0)
    page=slot//64
    ofs=slot%64
    d=tl.arange(0,256)
    target=(first+pos)*H+h
    base=page.to(tl.int64)*H+h
    key=tl.load(k+(base[:,None]*64+ofs[:,None])*256+d[None,:],mask=valid[:,None],other=0.)
    tl.store(ko+target[:,None]*256+d[None,:],key.to(tl.float32)*ks,mask=valid[:,None])
    # Physical slot numbers need not track logical adjacency. The vector
    # path requires all four slots in a group to match an aligned base.
    g=tl.reshape(slot//4,(N//4,4))
    prefix=tl.min(g,1)
    contig=(tl.min((valid & ((slot%4)==(pos%4))).to(tl.int32),0)!=0) & (tl.max(tl.max(g,1)-prefix,0)==0)
    if contig:
        src=(prefix.to(tl.int64)//16*H+h)*16384+(prefix%16)*4
        y=tl.arange(0,4)
        if span:
            view=tl.load(v+src[:,None,None]+64*d[None,:,None]+y[None,None,:])
            values=tl.reshape(tl.permute(view,0,2,1),(N,256))
        else:
            view=tl.load(v+src[:,None,None]+64*d[None,None,:]+y[None,:,None])
            values=tl.reshape(view,(N,256))
        tl.store(vo+target[:,None]*256+d[None,:],values.to(tl.float32)*vs)
    else:
        values0=tl.load(v+base[:,None]*16384+ofs[:,None]+64*d[None,:],mask=valid[:,None],other=0.)
        tl.store(vo+target[:,None]*256+d[None,:],values0.to(tl.float32)*vs,mask=valid[:,None])

def gather_blocks(k,v,table,rid,idx,lens,cuk,ko,vo,ks,vs,block,warps,span):
    rows,top=idx.shape;heads=k.shape[1]
    assert all(t.is_contiguous()for t in (k,v,idx,ko,vo,rid,lens,cuk)) and table.stride(1)==1
    _pack_hcu[(rows,heads,triton.cdiv(top,block))](k,v,table,rid,idx,lens,cuk,ko,vo,ks,vs,table.stride(0),top,heads,block,span,num_warps=warps)
    return ko,vo

@triton.jit
def _one_row_counts(lengths,idx,counts,out):
    x=tl.arange(0,4096)
    n=tl.load(lengths)
    positions=tl.load(idx+x,mask=x<2051,other=-1)
    size=tl.sum(((positions>=0)&(positions<n)).to(tl.int32),0)
    tl.store(counts,size)
    tl.store(out,0)
    tl.store(out+1,size)

def one_row_counts(lengths,idx,counts,out):
    _one_row_counts[(1,)](lengths,idx,counts,out,num_warps=8)
