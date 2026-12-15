/* Rank-0 fast producer, 256 pages or less. The receiving protocol and the
   grouped K anchor still describe a fixed-stride page after unpacking. */
#include "group127_qsa_wave.hip"
/* Reversible in-register transpose between the channel layout and four
   eight-token symbol groups per worker. Every lane participates. */
namespace cell8 {
__device__ __forceinline__ unsigned transpose_lane(unsigned x,int delta,int move,unsigned lower){
    const unsigned y=__shfl_xor(x,delta,64);
    return (threadIdx.x & delta)? ((x&~lower)|((y>>move)&lower)) : ((x&lower)|((y&lower)<<move));
}
__device__ __forceinline__ unsigned nibble4(unsigned x){
    // Swap mask index bits (0,1) with (2,3), within each 16-bit half.
    unsigned a=(x^(x>>3))&0x0a0a0a0au; x^=a^(a<<3);
    unsigned b=(x^(x>>6))&0x00cc00ccu;return x^b^(b<<6);
}
__device__ __forceinline__ unsigned rearrange(unsigned x,bool key,bool inverse){
    if(key){
        x=transpose_lane(x,8,1,0x55555555u);
        x=transpose_lane(x,16,2,0x33333333u);
        return transpose_lane(x,32,4,0x0f0f0f0fu);
    }
    if(!inverse)x=nibble4(x);
    x=transpose_lane(x,1,4,0x0f0f0f0fu);
    return inverse?nibble4(x):x;
}
__device__ __forceinline__ int len(unsigned x){return ((x-1u)&16383u)+1u;}
}

namespace flat0 {
using namespace page67;
static_assert(Chunks==24 && Capacity==421760 && CS==16384,"unexpected wire ABI");

__device__ __forceinline__ int frameoff(int row){
    return 64 + ((row&3)?0:6144) + 1536 + 12672;
}
__device__ __forceinline__ void put16(byte *p, uint16_t v){
    if(reinterpret_cast<uintptr_t>(p)&1u){
        p[0]=byte(v); p[1]=byte(v>>8);
    }else *reinterpret_cast<uint16_t*>(p)=v;
}
__device__ __forceinline__ void put32(byte *p, uint32_t v){
    __builtin_memcpy(p,&v,sizeof(v));
}
// Each length is exact even if a chunk was stored uncompressed. Integer scans
// fit in uint32 (256 * 421760 bytes). A single block publishes the offsets.
__global__ __launch_bounds__(256) void locate(const uint16_t* sizes,int* used,int64_t* offsets,int n){
    __shared__ unsigned totals[4];
    int i=threadIdx.x, lane=i&63, wave=i/64; unsigned bytes=0;
    if(i<n){
        const uint4* p=reinterpret_cast<const uint4*>(sizes+i*24);
        #pragma unroll
        for(int j=0;j<3;j++){
            uint4 a=p[j];
            bytes+=cell8::len(a.x)+cell8::len(a.x>>16)+cell8::len(a.y)+cell8::len(a.y>>16)
                +cell8::len(a.z)+cell8::len(a.z>>16)+cell8::len(a.w)+cell8::len(a.w>>16);
        }
        bytes=max(15864u,bytes+56u+frameoff(i));used[i]=bytes;
    }
    unsigned sum=bytes;
    #pragma unroll
    for(int d=1;d<64;d*=2){
        unsigned x=__shfl_up(sum,d,64);
        if(lane>=d)sum+=x;
    }
    if(lane==63)totals[wave]=sum;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<3;j++)if(j<wave)sum+=totals[j];
    if(i<n)offsets[i]=sum-bytes;
}
__device__ __forceinline__ void index_pack(int b,byte *packet,int slot,const int64_t* qsa,const int64_t* rows){
    const int group=b*8+threadIdx.x/32,lane=threadIdx.x%32;
    const auto* src=reinterpret_cast<const uint2*>(qsa[group/16])+rows[slot]*512+(group%16)*32;
    uint2 x=src[lane]; unsigned v[4]={x.x&65535,x.x>>16,x.y&65535,x.y>>16};
    unsigned maximum=max(max(v[0]&32767u,v[1]&32767u),max(v[2]&32767u,v[3]&32767u));
    #pragma unroll
    for(int step=16;step;step/=2)maximum=max(maximum,__shfl_xor(maximum,step,32));
    float peak=0;
    if(maximum>=32640){
        #pragma unroll
        for(int j=0;j<4;j++)peak=fmaxf(peak,fabsf(__uint_as_float(v[j]<<16)));
        for(int step=16;step;step/=2)peak=fmaxf(peak,__shfl_xor(peak,step,32));
    }
    unsigned result=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int q=0;
        if(maximum<32640)q=fastqsa::magnitude(v[j]&32767u,maximum);
        else if(peak>0){for(int k=0;k<7;k++)q+=double(fabsf(__uint_as_float(v[j]<<16)))*14.0>=double(peak)*double(2*k+1);}
        q=(v[j]&32768u)?-q:q;result|=unsigned(q+8)<<(j*4);
    }
    if(maximum>=32640)maximum=__float_as_uint(peak)>>16;
    byte* dest=packet+frameoff(slot)-12672+group*66;
    put16(dest+lane*2,uint16_t(result));
    if(!lane)put16(dest+64,uint16_t(maximum));
}


// Verify the inverse entirely on device. Invalid metadata poisons the
// length, so the existing length validator prevents any transport commit.
__device__ __forceinline__ uint16_t pair_id(uint16_t low,uint16_t step,
   const byte* d,int* published){
    const auto* enc=reinterpret_cast<const uint16_t*>(d+65536);
    const auto* dec=reinterpret_cast<const unsigned*>(enc+256*4609);
    unsigned row=d[low];
    unsigned k=step==0x7f80?4608u:unsigned(step)-0x3600u;
    unsigned code=enc[row*4609u+min(k,4608u)];
    if(dec[code]!=(unsigned(low)|(unsigned(step)<<16))||code>=32428u)
        atomicExch(published,0);
    return uint16_t(code);
}
template<int Vec>
__global__ __launch_bounds__(256) void finish(const byte* slots,const uint16_t* sizes,byte* wire,
       int* used,const uint16_t* km,const uint16_t* ks,const uint16_t* vm,const uint16_t* vs,
       const int64_t* qsa,const int64_t* rows,int count,int padded,const int64_t* offsets,const byte* lut,int version){
    // 4*(24 payload + 24 QSA + 3 V metadata) + 12 K blocks.
    const int block=blockIdx.x%216, base=(blockIdx.x/216)*4;
    const int sub=block<204?block/51:0, b=block<204?block%51:51+block-204;
    const int slot=base+sub, tid=threadIdx.x;
    if(slot>=count)return;
    byte* packet=wire+offsets[slot];
    if(b>=51){
        int ix=b-51, j=(ix*(padded/4)+base/4)*256+tid;
        put16(packet+64+2*(ix*256+tid),pair_id(km[j],ks[j],lut,used+slot));
    }else if(b>=48){
        int j=(b-48)*256+tid, p=((j/64)*padded+slot)*64+j%64;
        put16(packet+64+(sub?0:6144)+j*2,pair_id(vm[p],vs[p],lut,used+slot));
    }else if(b>=24)index_pack(b-24,packet,slot,qsa,rows);
    else{
        const uint16_t* row=sizes+slot*24;
        int lane=tid&63;
        int prefix=(lane<b)?int(cell8::len(row[lane])):0;
        #pragma unroll
        for(int d=32;d;d/=2)prefix+=__shfl_xor(prefix,d,64);
        const int length=cell8::len(row[b]);
        byte* frame=packet+frameoff(slot);
        if(b==0){
            unsigned span=lane<24?unsigned(cell8::len(row[lane])):0;
            #pragma unroll
            for(int delta=32;delta;delta/=2)span+=__shfl_xor(span,delta,64);
            span+=56u;
            unsigned logical=span+frameoff(slot);
            for(unsigned j=logical+tid;j<15864u;j+=256)packet[j]=0;
            if(tid<16){
                unsigned h=0;
                switch(tid){
                    case 0:h=uint32_t(Magic);break;
                    case 1:h=uint32_t(Magic>>32);break;
                    case 2:h=version;break;
                    case 3:h=max(15864u,logical);break;
                    case 4:h=span;break;
                    case 5:h=-sub*Capacity;break;
                    case 6:h=sub?0:6144;break;
                    case 7:h=min(4,count-base);break;
                }
                put32(packet+tid*4,h);
            }
            if(tid<2)put32(frame+tid*4,tid?0:24*CS);
            if(tid<24)put16(frame+8+tid*2,row[tid]);
        }
        p0_chunk_stage::p0_compact_copy<Vec,256>(frame+56+prefix,slots+int64_t(slot*24+b)*CS,length);
    }
}
}
extern "C" int pd_meta_rank0(const byte* slots,const uint16_t* sizes,byte* wire,int* used,
        const uint16_t* km,const uint16_t* ks,const uint16_t* vm,const uint16_t* vs,
        const int64_t* qsa,const int64_t* rows,int count,int padded,hipStream_t stream,
        int64_t* offsets,int vec,const byte* lut,int version){
    if(version!=10)return -1;
    if(!lut||count<1||count>256||padded!=(count+3)/4*4||!(vec==4||vec==8||vec==16))return -1;
    flat0::locate<<<1,256,0,stream>>>(sizes,used,offsets,count);
    auto e=hipGetLastError();if(e!=hipSuccess)return int(e);
    #define FLAT_LAUNCH(V) flat0::finish<V><<<216*(padded/4),256,0,stream>>>(slots,sizes,wire,used,km,ks,vm,vs,qsa,rows,count,padded,offsets,lut,version)
    if(vec==16){FLAT_LAUNCH(16);}else if(vec==8){FLAT_LAUNCH(8);}else{FLAT_LAUNCH(4);}
    return int(hipGetLastError());
}
