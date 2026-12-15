// One local head only. Main stride is 16384 bytes, QSA stride is 4096.
#define PACKET_MODE 1
#define LUT_KEY 1
#define LUT_VALUE 1
#define REGISTER_VALUE 1
#define FRAME_SCAN 1
#define INGRESS_MODE 1
#define LC_LAYOUT 1
#define RESTORE_ORDER 2
#define REGISTER_KEY 1
#define RESTORE_OCC 3
#define V_STORE4 1
#include "fp8_headmix.h"
#include "qwen-opt70-restore.hip"

#include <hip/hip_fp16.h>
// Specialized to the BF16-rounded output of dequantization. Exactness against
// the generic FP8 converter is checked for every 16-bit BF16 bit pattern.
__device__ __forceinline__ uint8_t headmix_fp8_bf16(float x){
 if(isnan(x))return 0x7f;
 float v=copysignf(fminf(fabsf(x),57344.0f),x);
 unsigned h=__half_as_ushort(__float2half_rn(v));
 return uint8_t((h+127+((h>>8)&1))>>8);
}
__global__ void test_conversion(int* mismatches){
 unsigned bits=blockIdx.x*blockDim.x+threadIdx.x;
 if(bits<65536){float x=__uint_as_float(bits<<16);if(headmix_fp8(x)!=headmix_fp8_bf16(x))atomicAdd(mismatches,1);}
}
extern "C" int headmix_test_conversion(int* result,hipStream_t stream){
 test_conversion<<<256,256,0,stream>>>(result);return int(hipGetLastError());}

// Same LC70 Mode4 inverse path, adapted to independent native-L3 page packets.
template<int Layout>
__device__ __forceinline__ void opt140_expand(
        int& size, byte* in, unsigned long long* output, byte* temp) {
    const int tid=threadIdx.x;
    const int end=size-2;
    size=int(in[end])|(int(in[end+1])<<8);
    if (end==0) {
        __syncthreads();
        for (int i=tid;i<CS/8;i+=TPB) output[i]=0;
        return;
    }
    auto* carry=reinterpret_cast<int*>(temp);
    auto* bitmap=temp+WS*sizeof(int);
    auto* rpos=reinterpret_cast<int*>(temp+FX_RED_OFF);
    if (tid<WS) {
        const int start=p0_ingress_decode_tail<true>(in,end,bitmap+1024);
        if (tid==0) *rpos=start;
    }
    __syncthreads();
    const unsigned bmp=p0_bitmap_pair<3>(in+*rpos,bitmap+1024,carry);
    const int pos=p0_bitmap_scan_dpp<3>(__popc(bmp),rpos+4);
    const auto* data=reinterpret_cast<const unsigned short*>(in);
    auto* stripe=reinterpret_cast<unsigned long long*>(temp);
    const int source_column=tid/8;
    const int source_row=4*(tid%8);
    __syncthreads();
    #pragma unroll
    for (unsigned row=0; row<4; ++row) {
        const unsigned mask=(bmp>>(4*row))&15u;
        const int offset=pos+__popc(bmp&((1u<<(4*row))-1u));
        const int r=source_row+row;
        const int address=r*16+(source_column/8)*2+(source_column&1);
        if((source_column&6)==6)stripe[address]=p0_restore_zero_expand<0>(data,(offset<<4)|mask);
    }
    __syncthreads();
    const int lane=tid%32, wave=tid/32;
    #pragma unroll
    for (int i=0; i<2; ++i) {
        const int row=wave+i*(TPB/32);
        const int address0=row*16+(lane/8)*2+(lane&1);
        const int address1=row*16+((lane+32)/8)*2+(lane&1);
        unsigned long long lo=0,hi=0;if((lane&6)==6){lo=stripe[address0];hi=stripe[address1];}
        fx_bit8_net(lo,hi,lane);
        const int at=row*64+lane;
        output[at]=lo;
        output[at+32]=hi;
    }
}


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

namespace page67 {
constexpr int Frame=28480,Capacity=421760;
constexpr uint64_t Magic=0x47434c383357514bULL;
// The compact RDMA frame never pads individual packets for typed loads.
// memcpy keeps the byte alignment contract through compilation to gfx936.
template<class T>
__device__ __forceinline__ T read_wire(const byte* address) {
 T value;
 __builtin_memcpy(&value,address,sizeof(T));
 return value;
}

struct WireHalfWords {
 const byte* base;
 __device__ __forceinline__ uint16_t operator[](int index) const {
  return read_wire<uint16_t>(base+2*index);
 }
 __device__ __forceinline__ WireHalfWords operator+(int index) const {
  return {base+2*index};
 }
};
__device__ __forceinline__ void unpack_codes(const byte* q,unsigned (&result)[8]){
 const auto* src=reinterpret_cast<const uint32_t*>(q);unsigned words[8],lohi[4][2];
 #pragma unroll
 for(int i=0;i<8;i++)words[i]=src[i*(CS/32)+threadIdx.x];
 #pragma unroll
 for(int i=0;i<4;i++){
  lohi[i][0]=__builtin_amdgcn_perm(words[2*i+1],words[2*i],0x05010400u);
  lohi[i][1]=__builtin_amdgcn_perm(words[2*i+1],words[2*i],0x07030602u);
 }
 #pragma unroll
 for(int i=0;i<4;i++){
  unsigned mask=(i&1)?0x07060302u:0x05040100u;
  result[2*i]=__builtin_amdgcn_perm(lohi[1][i/2],lohi[0][i/2],mask);
  result[2*i+1]=__builtin_amdgcn_perm(lohi[3][i/2],lohi[2][i/2],mask);
 }
}
__device__ __forceinline__ unsigned lookup49(const byte* ptr,bool small,int tid,int* error){
    if(!small)return read_wire<uint16_t>(ptr+2*tid);
    const byte* wave=ptr+96*(tid>>6);
    const unsigned long long flags=read_wire<unsigned long long>(wave+64);
    int lane=tid&63;
    unsigned at=__popcll(flags&((1ull<<lane)-1ull));
    if(__popcll(flags)>24){atomicExch(error,183);return 0;}
    return wave[lane]|(((flags>>lane)&1ull)?unsigned(wave[72+at])<<8:0u);
}
template<bool Fast>
__device__ void write_key_registers(const byte* codes,byte* table,const byte* key_meta,bool small49,const int64_t* bases,int64_t target,int layer,int levels,const unsigned* lut,int* error){

 if(threadIdx.x<256){
  int col=threadIdx.x;
  unsigned id=lookup49(key_meta,small49,col,error);
  if(id>=32428)atomicExch(error,128);
  unsigned data=Fast?lut[65536+id]:lut[id];
  #pragma unroll
  for(int q=0;q<3;q++){
   unsigned char result;
   if constexpr(Fast)result=uint8_t(data>>(q*8));
   else result=headmix_fp8_bf16(qwen_writeback::bf_round(qwen_writeback::bf_round(
         float(q)*qwen_writeback::bf_value(data>>16))+qwen_writeback::bf_value(uint16_t(data))));
   table[q*256+(col%32)*8+col/32]=result;
  }
 }
 __syncthreads();
 unsigned values[8];unpack_codes(codes,values);
 auto* dst=reinterpret_cast<uint4*>(bases[layer*2])+target*1024+threadIdx.x*2;
 unsigned packed_values[8];
 #pragma unroll
 for(int i=0;i<8;i++){
  unsigned result=0;int col=(threadIdx.x%8)*32+i*4;
  #pragma unroll
  for(int d=0;d<4;d++)result|=unsigned(table[((values[i]>>(8*d))&255)*256+((col+d)%32)*8+(col+d)/32])<<(8*d);
  packed_values[i]=result;
 }
 dst[0]=make_uint4(packed_values[0],packed_values[1],packed_values[2],packed_values[3]);
 dst[1]=make_uint4(packed_values[4],packed_values[5],packed_values[6],packed_values[7]);
}
template<bool Low,bool Fast>
__device__ void write_value_registers(const byte* codes,byte* scratch,const byte* value_meta,bool byte45,const int64_t* bases,int64_t target,int layer,const unsigned* lut,int* error){
 unsigned values[8];unpack_codes(codes,values);__syncthreads();
 if(threadIdx.x<64){
   int r=threadIdx.x;
   unsigned id=byte45?value_meta[r]:read_wire<uint16_t>(value_meta+r*2);
   if(id>=32428)atomicExch(error,128);
   unsigned bits=0;
   if constexpr(Fast)bits=lut[65536+id];
   else {
     unsigned data=lut[id];
     #pragma unroll
     for(int q=0;q<4;q++)bits|=unsigned(headmix_fp8_bf16(qwen_writeback::bf_round(qwen_writeback::bf_round(
         float(q)*qwen_writeback::bf_value(data>>16))+qwen_writeback::bf_value(uint16_t(data)))))<<(8*q);
   }
   reinterpret_cast<unsigned*>(scratch)[r*4]=bits;
 }
 __syncthreads();
 const int row=threadIdx.x/8;unsigned lookup[4];
 #pragma unroll
 for(int i=0;i<(Low?1:4);i++)lookup[i]=reinterpret_cast<const unsigned*>(scratch)[row*4+i];

 __syncthreads();
 auto* words=reinterpret_cast<unsigned*>(scratch);
 #pragma unroll
 for(int i=0;i<8;i++){
  unsigned result=0;
  #pragma unroll
  for(int d=0;d<4;d++){
   int q=(values[i]>>(8*d))&255;unsigned word=Low?lookup[0]:q<4?lookup[0]:q<8?lookup[1]:q<12?lookup[2]:lookup[3];
   result|=((word>>((q&3)*8))&255u)<<(8*d);
  }
  int col=threadIdx.x%8*8+i;words[row*64+(col^(row&31))]=result;
 }
 __syncthreads();
 auto* dst=reinterpret_cast<unsigned*>(bases[layer*2+1])+target*4096;
#if V_STORE4
 for(int at=threadIdx.x;at<1024;at+=TPB){
  int col=at/4,row=(at%4)*16;unsigned result[4];
  #pragma unroll
  for(int q=0;q<4;q++){
   unsigned packed=0;
   #pragma unroll
   for(int d=0;d<4;d++){int rr=row+q*4+d;packed|=((words[rr*64+((col/4)^(rr&31))]>>((col&3)*8))&255u)<<(d*8);}
   result[q]=packed;
  }
  reinterpret_cast<uint4*>(dst)[at]=make_uint4(result[0],result[1],result[2],result[3]);
 }
#else
 for(int at=threadIdx.x;at<4096;at+=TPB){
  int col=at/16,row=(at%16)*4;unsigned packed=0;
  #pragma unroll
  for(int d=0;d<4;d++)packed|=((words[(row+d)*64+((col/4)^((row+d)&31))]>>((col&3)*8))&255u)<<(d*8);
  dst[at]=packed;
 }
#endif
}


__device__ __forceinline__ int sign_offset(int n,int& total,int* scratch) {
  int lane=threadIdx.x&63, wave=threadIdx.x>>6;
  int sum=n;
  sum+=__builtin_amdgcn_update_dpp(0,sum,0x111,0xf,0xf,false);
  sum+=__builtin_amdgcn_update_dpp(0,sum,0x112,0xf,0xf,false);
  sum+=__builtin_amdgcn_update_dpp(0,sum,0x114,0xf,0xf,false);
  sum+=__builtin_amdgcn_update_dpp(0,sum,0x118,0xf,0xf,false);
  const int a=__shfl(sum,15,64),b=__shfl(sum,31,64),c=__shfl(sum,47,64);
  sum+=(lane>=16?a:0)+(lane>=32?b:0)+(lane>=48?c:0);
  if(lane==63)scratch[wave]=sum;
  __syncthreads();
  total=0;
  #pragma unroll
  for(int i=0;i<8;i++){
    int v=scratch[i];
    if(i<wave)sum+=v;
    total+=v;
  }
  return sum-n;
}

// One word per worker followed by tightly packed or byte-aligned sign data when ternary.
// Prefix, length and final destination are checked before any writeback.
__device__ __forceinline__ unsigned symbol(unsigned mask,unsigned flags,int j){
    unsigned pos=__popc(mask&((1u<<j)-1));
    return ((mask>>j)&1)?2*((flags>>pos)&1):1;
}
__device__ __forceinline__ bool tile_read(bool binary,bool key,const byte* data,int length,
      unsigned& mask,unsigned& flags,byte* temp,unsigned tagbyte){
   const int t=threadIdx.x;
   if(length<256||length>=4096)return false;
   const unsigned tags=(tagbyte>>(4*(t&1)))&15;
   int total=0;
   const int pos=sign_offset(__popc(tags),total,reinterpret_cast<int*>(temp));
   const int rem=length-256-total;
   if(rem<0||rem>2048)return false;
   const byte* extra=data+256+total;
   unsigned constants=0;
   if(binary){
     if(rem!=((2048-total+7)>>3))return false;
     const unsigned cursor=4*t-pos;
     if((cursor>>3)<rem)constants=extra[cursor>>3];
     if((cursor>>3)+1<rem)constants|=unsigned(extra[(cursor>>3)+1])<<8;
     constants>>=cursor&7;
   }
   // One byte permutation instead of 4 separate speculative byte loads.
   unsigned literals=0;
   if(pos+4<=total+rem)literals=read_wire<unsigned>(data+256+pos);
   else{
     #pragma unroll
     for(int i=0;i<4;++i)if(pos+i<total)literals|=unsigned(data[256+pos+i])<<(8*i);
   }
   unsigned expanded=(tags*0x204081u)&0x01010101u;
   unsigned prefix=expanded*0x01010100u;
   unsigned filled=expanded*255u;
   unsigned pick=(prefix&filled)|((0x07060504u-prefix)&~filled);
   unsigned uniform=(((constants&15u)*0x204081u)&0x01010101u)*255u;
   unsigned tile=__builtin_amdgcn_perm(uniform,literals,pick);
   mask=cell8::rearrange(tile,key,true);
   flags=0;
   if(!binary){
     int sum=0;
     unsigned shift=sign_offset(__popc(mask),sum,reinterpret_cast<int*>(temp)+8);
     if(((sum+7)>>3)!=rem)return false;
     unsigned start=shift>>3;
     if(start+4<=rem)flags=read_wire<unsigned>(extra+start);
     else{
       #pragma unroll
       for(int j=0;j<4;j++)if(start+j<rem)flags|=unsigned(extra[start+j])<<(8*j);
     }
     flags>>=shift&7;
     if((shift&7)&&start+4<rem)flags|=unsigned(extra[start+4])<<(32-(shift&7));
   }
   return true;
}

__device__ __forceinline__ void read_quartet56(const byte* meta,bool shortcodes,int t,
        unsigned (&q)[4],const unsigned* lut,int* error){
    if(!shortcodes){
        const unsigned long long s=read_wire<unsigned long long>(meta+t*8);
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned id=unsigned(s>>(16*j))&65535u;
            if(id>=32428){atomicExch(error,132);id=0;}
            q[j]=lut[65536+id];
        }
        return;
    }
    const byte* wave=meta+96*(t>>4);
    const unsigned lane=(t&15)*4;
    const unsigned low=read_wire<unsigned>(wave+lane);
    const unsigned long long flags=read_wire<unsigned long long>(wave+64);
    const unsigned count=__popcll(flags);
    if(count>24)atomicExch(error,183);
    const unsigned at=__popcll(flags&((1ull<<lane)-1ull));
    const unsigned start=min(at,20u);
    const unsigned src=read_wire<unsigned>(wave+72+start);
    const unsigned active=((unsigned(flags>>lane)&15u)*0x204081u)&0x01010101u;
    const unsigned unpack=src>>(8*((at-start)&3));
    const unsigned high=__builtin_amdgcn_perm(unpack,unpack,active*0x01010100u)&(active*255u);
    #pragma unroll
    for(int j=0;j<4;j++){
        unsigned id=((low>>(8*j))&255u)|(((high>>(8*j))&255u)<<8);
        if(id>=32428){atomicExch(error,132);id=0;}
        q[j]=lut[65536+id];
    }
}
__device__ __forceinline__ void write_mask(bool binary,bool tile,bool key, int layer,int64_t target,
    const byte* meta,bool small49,bool byte45,const byte* data,int length,byte* temp,const int64_t* bases,
    const unsigned* lut,int* error){
  int t=threadIdx.x;
  unsigned tagbyte=tile&&length>=256?unsigned(data[t/2]):0;
  // scratch words 0..7 and 8..15 each have one producer per wave.
  // Colors start at 32, ready on the scan barrier, or a separate barrier for binary literals.
  volatile unsigned* colors=reinterpret_cast<unsigned*>(temp)+32;
  if(key){
    if(t<64){
      unsigned q[4];
      read_quartet56(meta,small49,t,q,lut,error);
      unsigned ab=__builtin_amdgcn_perm(q[1],q[0],0x05010400u);
      unsigned cd=__builtin_amdgcn_perm(q[3],q[2],0x05010400u);
      colors[t]=__builtin_amdgcn_perm(cd,ab,0x05040100u);
      colors[t+64]=__builtin_amdgcn_perm(cd,ab,0x07060302u);
      if(!binary){
        unsigned ef=__builtin_amdgcn_perm(q[1],q[0],0x07030602u);
        unsigned gh=__builtin_amdgcn_perm(q[3],q[2],0x07030602u);
        colors[t+128]=__builtin_amdgcn_perm(gh,ef,0x05040100u);
      }
    }
  }else{
    if(t<16){
      unsigned q[4];
      if(byte45){
          unsigned ids=read_wire<unsigned>(meta+t*4);
          #pragma unroll
          for(int j=0;j<4;j++)q[j]=lut[65536+((ids>>(j*8))&255u)];
      }else read_quartet56(meta,false,t,q,lut,error);
      unsigned ab=__builtin_amdgcn_perm(q[1],q[0],0x05010400u);
      unsigned cd=__builtin_amdgcn_perm(q[3],q[2],0x05010400u);
      colors[t]=__builtin_amdgcn_perm(cd,ab,0x05040100u);
      colors[t+16]=__builtin_amdgcn_perm(cd,ab,0x07060302u);
      if(!binary){
      unsigned ef=__builtin_amdgcn_perm(q[1],q[0],0x07030602u);
      unsigned gh=__builtin_amdgcn_perm(q[3],q[2],0x07030602u);
      colors[t+32]=__builtin_amdgcn_perm(gh,ef,0x05040100u);
      }
    }
  }
  unsigned mask=0,flags=0;
  if(tile){
    if(!tile_read(binary,key,data,length,mask,flags,temp,tagbyte)){
      if(!t)atomicExch(error,151);return;
    }
  }else{
  constexpr bool tight=true;
  if(length<2048||length>4096){
    if(!t)atomicExch(error,130);return;
  }
  mask=read_wire<unsigned>(data+t*4);
  if(binary){
    __syncthreads();
    if(length!=2048){if(!t)atomicExch(error,131);return;}
  }else{
    int total;
    int amount=tight?__popc(mask):(__popc(mask)+7)/8;
    int pos=sign_offset(amount,total,reinterpret_cast<int*>(temp));
    int count=tight?(total+7)>>3:total;
    int start=tight?(pos>>3):pos;
    int shift=tight?(pos&7):0;
    if(length!=2048+count){if(!t)atomicExch(error,131);return;}
    const byte* signs=data+2048+start;
    if(start+4<=count)flags=read_wire<unsigned>(signs);
    else{
      #pragma unroll
      for(int j=0;j<4;j++)if(start+j<count)flags|=unsigned(signs[j])<<(8*j);
    }
    flags>>=shift;
    if(tight && shift+amount>32)flags|=unsigned(signs[4])<<(32-shift);
  }
  }
  byte* dst=reinterpret_cast<byte*>(bases[layer*2+(!key)])+target*16384;
  if(binary){
    if(key){
       unsigned w[8];
       #pragma unroll
       for(int j=0;j<8;j++){
         const unsigned i=(t&7)*8+j;
         const unsigned x=(((mask>>(4*j))&15u)*0x204081u)&0x01010101u;
         w[j]=__builtin_amdgcn_perm(colors[64+i],colors[i],0x03020100u+(x<<2));
       }
       auto* to=reinterpret_cast<uint4*>(dst)+2*t;
       to[0]=make_uint4(w[0],w[1],w[2],w[3]);
       to[1]=make_uint4(w[4],w[5],w[6],w[7]);
    }else{
       const unsigned row=__brev(cell8::nibble4(mask));
       const unsigned a=colors[t&15],b=colors[16+(t&15)];
       #pragma unroll
       for(int j=0;j<8;j++){
         int shift=((j&1)?0:16)+4*(j/2);
         unsigned x=(((row>>shift)&15u)*0x204081u)&0x01010101u;
         reinterpret_cast<unsigned*>(dst)[t+j*512]=__builtin_amdgcn_perm(b,a,0x03020100u+(x<<2));
       }
    }
    return;
  }
  if(key){
    uint32_t out[8];
    #pragma unroll
    for(int i=0;i<8;i++){
      unsigned c=(t&7)*8+i;
      unsigned val=colors[c],mid=colors[64+c];
      unsigned x=((mask>>(4*i))&15u)*0x204081u&0x01010101u;
      unsigned present=x*255u;
      unsigned bin_value=(val&~present)|(mid&present);
      {
        unsigned pos=__popc(mask&((1u<<(4*i))-1));
        unsigned signs=((flags>>pos)&15u)*0x204081u&0x01010101u;
        unsigned positive=__builtin_amdgcn_perm(signs,signs,x*0x01010100u)*255u;
        unsigned edge=(val&~positive)|(colors[128+c]&positive);
        out[i]=binary?bin_value:((mid&~present)|(edge&present));
      }
    }
    auto* to=reinterpret_cast<uint4*>(dst)+2*t;
    to[0]=make_uint4(out[0],out[1],out[2],out[3]);
    to[1]=make_uint4(out[4],out[5],out[6],out[7]);
  }else{
    unsigned full=0;
    if(!binary){
      #pragma unroll
      for(int i=0;i<8;i++){
        unsigned x=((mask>>(4*i))&15u)*0x204081u&0x01010101u;
        unsigned n=__popc(mask&((1u<<(4*i))-1));
        unsigned signs=(((flags>>n)&15u)*0x204081u)&0x01010101u;
        unsigned expanded=__builtin_amdgcn_perm(signs,signs,x*0x01010100u);
        full|=(((expanded*0x204081u)>>21)&15u)<<(4*i);
      }
    }
    unsigned ordered=__brev(cell8::nibble4(mask));
    unsigned ones=__brev(cell8::nibble4(full));
    unsigned low=colors[t&15],mid=colors[(t&15)+16],high=colors[(t&15)+32];
    #pragma unroll
    for(int d=0;d<8;d++){
      int shift=((d&1)?0:16)+4*(d/2);
      unsigned present=((((ordered>>shift)&15u)*0x204081u)&0x01010101u)*255u;
      unsigned sign=((((ones>>shift)&15u)*0x204081u)&0x01010101u)*255u;
      unsigned edge=(low&~sign)|(high&sign);
      unsigned z=binary?((mid&present)|(low&~present)):((edge&present)|(mid&~present));
      reinterpret_cast<unsigned*>(dst)[t+d*512]=z;
    }

  }
}


// One wave per page.  The second lane group does not issue additional loads for chunk lengths.
// Always reset stale workspace on an error; subsequent kernels ignore a zero data offset.
__global__ __launch_bounds__(64) void plan59(const byte* wire,const int64_t* limits,int count,int* error,uint4* plan){
 int entry=blockIdx.x;
 int lane=threadIdx.x;
 const bool owner=lane<24;
 const int idx=entry*24+lane;
 auto fail=[&](int code){
    if(owner)plan[idx]=make_uint4(0,0,0,0);
    if(lane==0)atomicExch(error,code);
 };
 const int64_t packet_offset=limits[2*entry+1];
 const int64_t expected=limits[2*entry];
 if(packet_offset<0||expected<15864||expected>Capacity||packet_offset>int64_t(Capacity)*count-expected){
    fail(10);return;
 }
 const byte* packet=wire+packet_offset;
 const int length_total=read_wire<int>(packet+12);
 const int lc_bytes=read_wire<int>(packet+16);
 const int anchor_delta=read_wire<int>(packet+20);
 const int key_bytes=read_wire<int>(packet+24);
 const unsigned qbytes=read_wire<uint16_t>(packet+54);
 constexpr int version64=49;
 const unsigned vm=version64>=45?read_wire<unsigned>(packet+56):0u;
 const unsigned km=version64>=49?read_wire<unsigned>(packet+60):0u;
 if(read_wire<uint64_t>(packet)!=Magic||read_wire<int>(packet+8)!=version64||
    vm>4095u||km>4095u||((entry%4)!=0&&km!=0)||
    qbytes<9792u||qbytes>12672u||length_total!=expected||
    key_bytes!=((entry%4)==0?(6144-128*__popc(km)):0)||anchor_delta!=-(entry%4)*Capacity||
    lc_bytes<56||lc_bytes>Capacity||
    length_total!=max(15864,64+key_bytes+1536-64*int(__popc(vm))+int(qbytes)+lc_bytes)){
     fail(10);return;
 }
 const int anchor=entry-(entry%4);
 const int64_t base=limits[2*anchor+1];
 if(base<0||base>packet_offset||base>int64_t(Capacity)*count-6208||
    limits[2*anchor]<6208||read_wire<uint64_t>(wire+base)!=Magic||read_wire<int>(wire+base+8)!=version64){
    fail(127);return;
 }
 const unsigned am=version64>=49?read_wire<unsigned>(wire+base+60):0u;
 if(am>4095u||read_wire<int>(wire+base+24)!=6144-128*int(__popc(am))){fail(127);return;}
 const unsigned vo=unsigned(packet_offset)+64+key_bytes;
 const unsigned qo=vo+1536-64*__popc(vm);
 const unsigned layer=lane<12?lane:(lane<24?lane-12:0u);
 const unsigned qlo=layer?read_wire<uint16_t>(packet+32+2*(layer-1)):0u;
 const unsigned qhi=read_wire<uint16_t>(packet+32+2*layer);
 const bool broken=qlo>qhi||qhi>qbytes||qhi-qlo<816||qhi-qlo>1056||qlo<layer*816u||qlo>layer*1056u;
 if(__ballot(owner&&broken)){fail(163);return;}
 const unsigned bo=qo+qbytes;
 const byte* frame=wire+bo;
 if(read_wire<int64_t>(frame)!=24*CS){fail(11);return;}
 unsigned code=owner?read_wire<uint16_t>(frame+8+2*lane):0u;
 unsigned length=owner?cell8::len(code):0;
 unsigned off=length;
 #pragma unroll
 for(int d=1;d<32;d+=d){
    unsigned v=__shfl_up(off,d,64);
    if(lane>=d)off+=v;
 }
 const bool bad=owner&&(length<2||length>CS||56+off>unsigned(lc_bytes)||(lane==23&&56+off!=unsigned(lc_bytes)));
 if(__ballot(bad)){fail(11);return;}
 if(owner){
     unsigned pos=bo+56+off-length;
     // The low 16 bits of .w are the original unsigned cell length with both flags intact.
     unsigned lower=(1u<<layer)-1u;
     unsigned kaddr=unsigned(base)+64, vaddr=vo;
     if(version64>=49)kaddr+=512*layer-128*__popc(am&lower);
     if(version64>=45)vaddr+=128*layer-64*__popc(vm&lower);
     const unsigned small=((lane<12?am:vm)>>layer)&1u;
     plan[idx]=make_uint4(pos|(small<<31),lane<12?kaddr:vaddr,qo+qlo,code|((qhi-qlo)<<16));
 }
}

__global__ __launch_bounds__(TPB,RESTORE_OCC) void restore59(
 const byte* wire,const int64_t* pairs,const int64_t* bases,const uint16_t* signs,int* error,
 const int64_t* qsa,const unsigned* lut,const uint4* plan){
 constexpr bool Packed=true,Fast=true,FusedQSA=true;
 const int entry=blockIdx.x;
 const int layer=blockIdx.y/2;
 const bool key=(blockIdx.y&1)==0;
 const int chunk=layer+(key?0:12);
 const uint4 item=plan[entry*24+chunk];
 if(!item.x)return;
 const unsigned code=item.w&65535u;
 const unsigned qbytes=item.w>>16;
 const int64_t row=pairs[entry*2+1];
 const byte* key_meta=wire+item.y;
 const byte* value_meta=wire+item.y;
 const byte* layer45=value_meta;
 const bool byte45=!key&&((item.x>>31)!=0);
 const bool small49=key&&((item.x>>31)!=0);
 const byte* chunk_data=wire+(item.x&0x7fffffffu);
 int length=cell8::len(code);
 if(signs[layer]<2||signs[layer]>3){if(!threadIdx.x)atomicExch(error,140);return;}
 lut+=((key?0u:2u)+(unsigned(signs[layer])-2u))*65536u;
 alignas(16) __shared__ long long input[CS/8];__shared__ long long work[4096/8];
 byte* a=reinterpret_cast<byte*>(input);byte* temp=reinterpret_cast<byte*>(work);

 if(code&32768){
   write_mask(signs[layer]==2,(code&16384)!=0,key,layer,row,key?key_meta:layer45,small49,byte45,chunk_data,length,temp,bases,lut,error);
 }else{
 if(Packed&&length<48){
  for(int i=threadIdx.x;i<length;i+=TPB)a[i]=chunk_data[i];
 }else{
  p0_ingress_load<INGRESS_MODE>(a,chunk_data,length);
 }
 __syncthreads();
 byte* codes=a;bool registers=(key?REGISTER_KEY:REGISTER_VALUE)&&length!=CS;
 if(length!=CS){
  opt140_expand<LC_LAYOUT>(length,a,reinterpret_cast<unsigned long long*>(a),temp);__syncthreads();
  if(length!=CS){if(threadIdx.x==0)atomicExch(error,12);return;}
  if(!registers){p0_handoff_perm(reinterpret_cast<unsigned long long*>(temp),a);__syncthreads();codes=temp;}
 }
 if(registers){
  if(key)write_key_registers<Fast>(a,temp,key_meta,small49,bases,row,layer,signs[layer],lut,error);
  else write_value_registers<true,Fast>(a,a,layer45,byte45,bases,row,layer,lut,error);
 }else{
  // An uncompressed LC chunk still contains 2- or 3-level symbols.
  auto* out=reinterpret_cast<byte*>(bases[layer*2+(key?0:1)])+row*16384;
  for(int i=threadIdx.x;i<CS;i+=TPB){
   int chan=i%256, token=i/256;
   unsigned id=key?lookup49(key_meta,small49,chan,error):
                   (byte45?layer45[token]:read_wire<uint16_t>(layer45+2*token));
   unsigned code=codes[i];
   if(id>=32428 || code>2)atomicExch(error,128);
   out[key?i:chan*64+token]=uint8_t(lut[65536+id]>>((code&3)*8));
  }
 }
 }
 if constexpr(FusedQSA){
  if(key && threadIdx.x<256 && qsa[layer]){
   auto* dst=reinterpret_cast<uint16_t*>(qsa[layer]);int i=threadIdx.x*8;
const int th=threadIdx.x, group_id=th/16;
   const unsigned qlo=0,qhi=item.w>>16;
   const byte* group=wire+item.z;
   uint32_t packed=0;
   if(qhi-qlo==1056){
       packed=read_wire<uint32_t>(group+32+th*4);
   }else{
       const unsigned tri=unsigned(group[48+th])|(unsigned(group[304+th])<<8)|(unsigned(group[560+th])<<16);
       unsigned mask=(tri&(tri>>1)&(tri>>2))&0x249249u;
       const int n=__popc(mask);
       const int lane=th&15;
       int end=n;
       #pragma unroll
       for(int d=1;d<16;d*=2){int prev=__shfl_up(end,d,16);if(lane>=d)end+=prev;}
       const unsigned start=group[32+group_id];
       const unsigned stop=group_id==15?qhi-qlo-816u:unsigned(group[33+group_id]);
       const bool invalid=(start>stop||stop>qhi-qlo-816u||(!group_id&&start!=0)||
                            (lane==15 && (unsigned(end*3+7)>>3)!=stop-start));
       if(invalid)atomicExch(error,164);
       // At most 24 residual bits plus 7 bits of displacement. Clamp to the
       // final 4-byte window without crossing the layer, even on bad input.
       unsigned pos=(816u+start)*8u+unsigned(end-n)*3u;
       unsigned from=min(pos>>3,qhi-qlo-4);
       unsigned remain=read_wire<uint32_t>(group+from)>>((pos-8*from)&31);
       #pragma unroll
       for(int j=0;j<8;j++){
           unsigned t=(tri>>(3*j))&7u;
           unsigned x=remain&7u;
           packed|=(t==7u?x+1+(x>=4?7u:0u):t+5u)<<(4*j);
           remain>>=(t==7u?3u:0u);
       }
   }
   float peak=qwen_writeback::bf_value(read_wire<uint16_t>(group+group_id*2));float scale=peak>0?peak/7.f:1.f;

   unsigned out[4]={0,0,0,0};
   #pragma unroll
   for(int j=0;j<8;j++)out[j/2]|=unsigned(qwen_writeback::bf_bits(float(int((packed>>(4*j))&15)-8)*scale))<<(16*(j%2));
   reinterpret_cast<uint4*>(dst+row*2048)[threadIdx.x]=make_uint4(out[0],out[1],out[2],out[3]);
  }
 }
}


} // namespace page67
__global__ void expand_table(unsigned* lut){
 int i=blockIdx.x*256+threadIdx.x;
 if(i>=32428)return;
 unsigned pair=lut[i],result=0;
 #pragma unroll
 for(int q=0;q<4;q++){
  float x=qwen_writeback::bf_round(qwen_writeback::bf_round(
     float(q)*qwen_writeback::bf_value(pair>>16))+qwen_writeback::bf_value(uint16_t(pair)));
  result|=unsigned(headmix_fp8_bf16(x))<<(8*q);
 }
 lut[i+65536]=result;
}
extern "C" int pd_meta_expand(unsigned* lut,hipStream_t stream){
 expand_table<<<128,256,0,stream>>>(lut);
 return int(hipGetLastError());
}
extern "C" int pd_restore_page59(const byte* wire,const int64_t* pairs,const int64_t* bases,
 const int64_t* qsa,const uint16_t* signs,int* error,int count,hipStream_t stream,
 const int64_t* descriptors,const unsigned* lut,int fast,uint4* plan){
 if(!wire||!pairs||!bases||!signs||!error||!descriptors||!qsa||!lut||!plan||!fast||count<4||count>256||count%4)return -1;
 page67::plan59<<<count,64,0,stream>>>(wire,descriptors,count,error,plan);
 auto e=hipGetLastError();if(e!=hipSuccess)return int(e);
 page67::restore59<<<dim3(count,24),TPB,0,stream>>>(wire,pairs,bases,signs,error,qsa,lut,plan);
 return int(hipGetLastError());
}
