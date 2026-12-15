import torch,triton
import triton.language as tl
@triton.jit
def _enc130(src):
    # Match finite BF16 clamp +/-57344 followed by RN-even conversion to E5M2.
    v=src.to(tl.uint16,bitcast=True).to(tl.int32)
    sign=(v>>8)&128
    a=v&32767
    e=a>>7
    m=(a&127)+128
    clipped=tl.minimum(a,18272)
    z=clipped-14336
    full=(z+15+((z>>5)&1))>>5
    shift=tl.maximum(6,tl.minimum(118-e,8))
    tiny=(m+((1<<(shift-1))-1)+((m>>shift)&1))>>shift
    positive=tl.where(e>=113,full,tl.where(e<110,0,tiny))
    code=sign|tl.where(a>32640,127,positive)
    bounded=tl.where(a>32640,a,clipped)|(v&32768)
    return code.to(tl.uint8),bounded.to(tl.uint16).to(tl.bfloat16,bitcast=True)

@triton.jit
def _consume_v129(V,Cnt,Probs,Terms,Out,fp8:tl.constexpr):
    # Keep the original 32-token order even for short and partial tails.
    h=tl.program_id(1)
    z=tl.program_id(0)
    n=tl.load(Cnt)
    y=tl.arange(0,16)
    z0=tl.arange(0,32)
    x=tl.arange(0,32)
    norm=tl.zeros([16],tl.float32)
    acc=tl.zeros([16,32],tl.float32)
    for tile in range(0,tl.cdiv(n,32)):
        off=h*65+tile
        pos=tile*32+x
        raw=tl.load(V+((h*8+z)*2080+pos[:,None])*32+z0[None,:],mask=pos[:,None]<n,other=0)
        if fp8:
            val=(raw.to(tl.uint16)<<8).to(tl.uint16).to(tl.float16,bitcast=True).to(tl.bfloat16)
        else:
            val=raw
        alpha=tl.load(Terms+off*32+y)
        ps=tl.load(Terms+off*32+16+y)
        weights=tl.load(Probs+off*512+y[:,None]*32+x[None,:])
        acc=tl.dot(weights,val,acc*alpha[:,None])
        norm=norm*alpha+ps
    tl.store(Out+(h*12+y[:,None])*256+z*32+z0[None,:],acc/norm[:,None],mask=y[:,None]<12)
