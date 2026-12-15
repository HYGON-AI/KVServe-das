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

// One block produces the INT4 payload of one page and one layer.
// Input quantization and the BF16 peak are bit for bit the V10 operations.
// Codes -3..3 use one triad. The escape 7 is followed by a second triad
// in a per-group list. Layers with more than 239 exception bytes stay raw.
namespace local4 {
constexpr int capacity = 1056, pagegroups=12, max_pages=256, count_bytes=pagegroups*max_pages*sizeof(unsigned);
__device__ __forceinline__ byte* data(unsigned* slab,int tile) {
    return reinterpret_cast<byte*>(slab)+count_bytes+tile*capacity;
}
__device__ __forceinline__ int scan16(int x) {
    int lane=threadIdx.x&15;
    #pragma unroll
    for(int d=1;d<16;d*=2){int prev=__shfl_up(x,d,16);if(lane>=d)x+=prev;}
    return x;
}
__device__ __forceinline__ void keep32(const int64_t* qsa,const int64_t* rows,int slot,int layer,int tile,unsigned* slab) {
    byte* dst=data(slab,tile);
    if(!threadIdx.x)slab[tile]=1056;
    int lane=threadIdx.x%32;
    #pragma unroll
    for(int offset=0;offset<16;offset+=8){
        int group=offset+threadIdx.x/32;
        const auto* src=reinterpret_cast<const uint2*>(qsa[layer])+rows[slot]*512+group*32;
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

        if(!lane)reinterpret_cast<uint16_t*>(dst)[group]=uint16_t(maximum);
        reinterpret_cast<uint16_t*>(dst+32)[group*32+lane]=uint16_t(result);
    }
}
__global__ __launch_bounds__(256) void encode(const int64_t* qsa,const int64_t* rows,unsigned *slab,const uint16_t* km,const uint16_t* ks,const uint16_t* vm,const uint16_t* vs,const byte* lut,int padded) {
    const int tile=blockIdx.x,slot=tile/12,layer=tile%12,tid=threadIdx.x;
    unsigned short45=0;
    __shared__ unsigned keep49[4];
    if(!(slot&3)){
        int ik=(layer*(padded/4)+slot/4)*256+tid;
        unsigned mi=km[ik],scale=ks[ik];
        unsigned col=scale==0x7f80?4608u:scale-0x3600u;
        unsigned code=reinterpret_cast<const uint16_t*>(lut+65536)[unsigned(lut[mi])*4609+min(col,4608u)];
        auto hi=__ballot(code>=256u);
        if(!(tid&63))keep49[tid/64]=__popcll(hi)<=24;
    }
    // Every failed lookup is handled by the original uint16 path and its integrity guard.
    if(tid<64){
        const int i=(layer*padded+slot)*64+tid;
        const unsigned lo=vm[i],scale=vs[i];
        const unsigned col=scale==0x7f80?4608u:scale-0x3600u;
        const unsigned code=reinterpret_cast<const uint16_t*>(lut+65536)[unsigned(lut[lo])*4609+min(col,4608u)];
        short45=unsigned(__ballot(code>=256u)==0);
    }
    const int group=tid/16,lane=tid&15;
    const auto* src=reinterpret_cast<const uint4*>(qsa[layer])+rows[slot]*256;
    const uint4 vals=src[tid];
    unsigned v[8]={vals.x&65535,vals.x>>16,vals.y&65535,vals.y>>16,
                   vals.z&65535,vals.z>>16,vals.w&65535,vals.w>>16};
    unsigned maximum=0;
    #pragma unroll
    for(int j=0;j<8;j++)maximum=max(maximum,v[j]&32767u);
    #pragma unroll
    for(int d=8;d;d/=2)maximum=max(maximum,__shfl_xor(maximum,d,16));
    if(__syncthreads_or(maximum>=32640)){
        keep32(qsa,rows,slot,layer,tile,slab);
        return;
    }
    unsigned packed=0,main=0,extra=0;
    int n=0;
    #pragma unroll
    for(int j=0;j<8;j++) {
        int q=fastqsa::magnitude(v[j]&32767u,maximum);
        q=(v[j]&32768u)?-q:q;
        packed|=unsigned(q+8)<<(4*j);
        const bool rare=unsigned(q+3)>6;
        main|=(rare?7u:unsigned(q+3))<<(3*j);
        extra|=(rare?(q<0?unsigned(q+7):unsigned(q)):0u)<<(3*n);
        n+=rare;
    }
    __shared__ int counts[16],starts[17];
    __shared__ byte symbols[16][128];
    const int end=scan16(n);
    if(lane==15)counts[group]=end;
    #pragma unroll
    for(int i=0;i<8;i++)if(i<n)symbols[group][end-n+i]=byte((extra>>(i*3))&7);
    __syncthreads();
    if(tid<16) {
        int sz=(3*counts[tid]+7)>>3;
        int count=scan16(sz);
        starts[tid]=count-sz;
        if(tid==15)starts[16]=count;
    }
    __syncthreads();
    int total=starts[16];
    byte* out=data(slab,tile);
    if(tid==0){
        unsigned k49=(slot&3)?0u:(keep49[0]&keep49[1]&keep49[2]&keep49[3]);
        slab[tile]=unsigned(min(1056,816+total))|(short45<<16)|(k49<<17);
    }
    if(!lane)reinterpret_cast<uint16_t*>(out)[group]=uint16_t(maximum);
    if(total>=240){
        reinterpret_cast<unsigned*>(out+32)[tid]=packed;
        return;
    }
    const int begin=starts[group];
    if(!lane)out[32+group]=byte(begin);
    out[48+tid]=byte(main);
    out[304+tid]=byte(main>>8);
    out[560+tid]=byte(main>>16);
    if(lane*8<counts[group]){
        unsigned tail=0;int k=min(8,counts[group]-lane*8);
        #pragma unroll
        for(int i=0;i<8;i++)if(i<k)tail|=unsigned(symbols[group][lane*8+i])<<(i*3);
        byte* p=out+816+begin+lane*3;
        p[0]=byte(tail);
        if(k>=3)p[1]=byte(tail>>8);
        if(k>=6)p[2]=byte(tail>>16);
    }
}
} // local4

namespace flat0 {
using namespace page67;
static_assert(Chunks==24 && Capacity==421760 && CS==16384,"unexpected wire ABI");

__device__ __forceinline__ int frameoff(int row,unsigned mask,unsigned kmask){
    return 64 + ((row&3)?0:6144-128*__popc(kmask)) + 1536 + 12672 - 64*__popc(mask);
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
__global__ __launch_bounds__(256) void locate(const uint16_t* sizes,int* used,int64_t* offsets,int n,unsigned* slab){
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
        unsigned total=0,mask=0,kmask=0;
        #pragma unroll
        for(int k=0;k<12;k++){
            unsigned tile=slab[i*12+k];
            mask|=((tile>>16)&1u)<<k;kmask|=(tile>>17)<<k;total+=tile&65535;
            slab[i*12+k]=total|(k==11?(mask<<16):0);
        }
        slab[i*12+10]|=kmask<<16;
        bytes=max(15864u,bytes+56u+frameoff(i,mask,kmask)-12672u+total);used[i]=bytes;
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
       const int64_t* qsa,const int64_t* rows,int count,int padded,const int64_t* offsets,const byte* lut,int version,unsigned* slab){
    // 4*(24 payload + 12 QSA + 3 V metadata) + 12 K blocks.
    const int block=blockIdx.x%168, base=(blockIdx.x/168)*4;
    const int sub=block<156?block/39:0, b=block<156?block%39:39+block-156;
    const int slot=base+sub, tid=threadIdx.x;
    if(slot>=count)return;
    byte* packet=wire+offsets[slot];
    const unsigned mask=slab[slot*12+11]>>16;
    const unsigned kmask=slab[slot*12+10]>>16;
    const int kbytes=sub?0:6144-128*__popc(kmask);
    if(b>=39){
        int ix=b-39, j=(ix*(padded/4)+base/4)*256+tid;
        const unsigned code=pair_id(km[j],ks[j],lut,used+slot);
        byte* kdst=packet+64+512*ix-128*__popc(kmask&((1u<<ix)-1));
        if(kmask&(1u<<ix)){
            byte* p=kdst+(tid/64)*96;
            unsigned lane=tid&63;
            const unsigned long long high=__ballot(code>=256u);
            const unsigned n=__popcll(high);
            if(n>24){if(!lane)atomicExch(used+slot,0);return;}
            p[lane]=byte(code);
            if(lane<8)p[64+lane]=byte(high>>(8*lane));
            if(lane>=n&&lane<24)p[72+lane]=0;
            if(code>=256u)p[72+__popcll(high&((1ull<<lane)-1ull))]=byte(code>>8);
        }else put16(kdst+tid*2,code);
    }else if(b>=36){
        int j=(b-36)*256+tid, p=((j/64)*padded+slot)*64+j%64;
        const unsigned layer=j>>6;
        const unsigned prefix=__popc(mask&((1u<<layer)-1));
        byte* vbase=packet+64+kbytes+128*layer-64*prefix;
        unsigned code=pair_id(vm[p],vs[p],lut,used+slot);
        if(mask&(1u<<layer)){
            if(code>255)atomicExch(used+slot,0);
            vbase[j&63]=byte(code);
        }else put16(vbase+2*(j&63),code);
    }else if(b>=24){
        const int layer=b-24,tile=slot*12+layer;
        const unsigned lo=layer?(slab[tile-1]&65535u):0u,hi=slab[tile]&65535,size=hi-lo;
        if(tid==0)put16(packet+32+2*layer,uint16_t(hi));
        byte* dst=packet+frameoff(slot,mask,kmask)-12672+lo;
        const byte* src=local4::data(slab,tile);
        for(unsigned pos=tid*4;pos<size;pos+=1024){
            if(pos+4<=size)put32(dst+pos,*reinterpret_cast<const unsigned*>(src+pos));
            else for(unsigned r=pos;r<size;r++)dst[r]=src[r];
        }
    }else{
        const uint16_t* row=sizes+slot*24;
        int lane=tid&63;
        int prefix=(lane<b)?int(cell8::len(row[lane])):0;
        #pragma unroll
        for(int d=32;d;d/=2)prefix+=__shfl_xor(prefix,d,64);
        const int length=cell8::len(row[b]);
        int front=frameoff(slot,mask,kmask)-12672+(slab[slot*12+11]&65535);
        byte* frame=packet+front;
        if(b==0){
            unsigned span=lane<24?unsigned(cell8::len(row[lane])):0;
            #pragma unroll
            for(int delta=32;delta;delta/=2)span+=__shfl_xor(span,delta,64);
            span+=56u;
            unsigned logical=span+front;
            for(unsigned j=logical+tid;j<15864u;j+=256)packet[j]=0;
            if(tid<8|| (tid>=14&&tid<16)){
                unsigned h=0;
                switch(tid){
                    case 0:h=uint32_t(Magic);break;
                    case 1:h=uint32_t(Magic>>32);break;
                    case 2:h=version;break;
                    case 3:h=max(15864u,logical);break;
                    case 4:h=span;break;
                    case 5:h=-sub*Capacity;break;
                    case 6:h=kbytes;break;
                    case 7:h=min(4,count-base);break;
                    case 14:h=mask;break;
                    case 15:h=kmask;break;
                }
                put32(packet+tid*4,h);
            }
            if(tid<2)put32(frame+tid*4,tid?0:24*CS);
            if(tid<24)put16(frame+8+tid*2,row[tid]);
        }
        // The chunk slab is naturally 16-byte aligned. Keep the whole receive stream byte-packed.
        // Unaligned writes are expressed through fixed-width memcpy; never cross a cell boundary.
        byte* to=frame+56+prefix;
        const auto* from=slots+int64_t(slot*24+b)*CS;
        const unsigned words=unsigned(length)/8;
        for(unsigned i=tid;i<words;i+=256){
           auto q=reinterpret_cast<const unsigned long long*>(from)[i];
           __builtin_memcpy(to+8*i,&q,8);
        }
        if(tid<(length&7))to[words*8+tid]=from[words*8+tid];
    }
}
}
extern "C" int pd_meta_rank0(const byte* slots,const uint16_t* sizes,byte* wire,int* used,
        const uint16_t* km,const uint16_t* ks,const uint16_t* vm,const uint16_t* vs,
        const int64_t* qsa,const int64_t* rows,int count,int padded,hipStream_t stream,
        int64_t* offsets,int vec,const byte* lut,int version,unsigned* slab){
    if(version!=49||!slab)return -1;
    if(!lut||count<1||count>256||padded!=(count+3)/4*4||!(vec==4||vec==8||vec==16))return -1;
    local4::encode<<<count*12,256,0,stream>>>(qsa,rows,slab,km,ks,vm,vs,lut,padded);
    auto first_err=hipGetLastError();if(first_err!=hipSuccess)return int(first_err);
    flat0::locate<<<1,256,0,stream>>>(sizes,used,offsets,count,slab);
    auto e=hipGetLastError();if(e!=hipSuccess)return int(e);
    #define FLAT_LAUNCH(V) flat0::finish<V><<<168*(padded/4),256,0,stream>>>(slots,sizes,wire,used,km,ks,vm,vs,qsa,rows,count,padded,offsets,lut,version,slab)
    if(vec==16){FLAT_LAUNCH(16);}else if(vec==8){FLAT_LAUNCH(8);}else{FLAT_LAUNCH(4);}
    return int(hipGetLastError());
}
