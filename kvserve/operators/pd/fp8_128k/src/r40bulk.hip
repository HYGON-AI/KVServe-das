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
template<bool Fast>
__device__ void write_key_registers(const byte* codes,byte* table,const byte* key_meta,const int64_t* bases,int64_t target,int layer,int levels,const unsigned* lut,int* error){
 const auto words=WireHalfWords{key_meta}+layer*256;
 if(threadIdx.x<256){
  int col=threadIdx.x;
  unsigned id=words[col];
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
 auto* dst=reinterpret_cast<uint4*>(bases[layer*2])+target*2048+threadIdx.x*2;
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
__device__ void write_value_registers(const byte* codes,byte* scratch,const byte* value_meta,const int64_t* bases,int64_t target,int layer,const unsigned* lut,int* error){
 unsigned values[8];unpack_codes(codes,values);__syncthreads();
 if(threadIdx.x<64){
   int r=threadIdx.x;
   unsigned id=read_wire<uint16_t>(value_meta+(layer*64+r)*2);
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
 auto* dst=reinterpret_cast<unsigned*>(bases[layer*2+1])+target*8192;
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

__device__ __forceinline__ void write_mask(bool binary,bool tile,bool key, int layer,int64_t target,
    const byte* meta,const byte* data,int length,byte* temp,const int64_t* bases,
    const unsigned* lut,int* error){
  int t=threadIdx.x;
  unsigned tagbyte=tile&&length>=256?unsigned(data[t/2]):0;
  // scratch words 0..7 and 8..15 each have one producer per wave.
  // Colors start at 32, ready on the scan barrier, or a separate barrier for binary literals.
  volatile unsigned* colors=reinterpret_cast<unsigned*>(temp)+32;
  if(key){
    if(t<64){
      unsigned q[4];
      #pragma unroll
      for(int j=0;j<4;j++){
        unsigned id=read_wire<uint16_t>(meta+(layer*256+t*4+j)*2);
        if(id>=32428)atomicExch(error,132);
        q[j]=lut[65536+id];
      }
      unsigned ab=__builtin_amdgcn_perm(q[1],q[0],0x05010400u);
      unsigned cd=__builtin_amdgcn_perm(q[3],q[2],0x05010400u);
      colors[t]=__builtin_amdgcn_perm(cd,ab,0x05040100u);
      colors[t+64]=__builtin_amdgcn_perm(cd,ab,0x07060302u);
      {
        unsigned ef=__builtin_amdgcn_perm(q[1],q[0],0x07030602u);
        unsigned gh=__builtin_amdgcn_perm(q[3],q[2],0x07030602u);
        colors[t+128]=__builtin_amdgcn_perm(gh,ef,0x05040100u);
      }
    }
  }else{
    if(t<16){
      unsigned q[4];
      #pragma unroll
      for(int j=0;j<4;j++){
        unsigned id=read_wire<uint16_t>(meta+(layer*64+t*4+j)*2);
        if(id>=32428)atomicExch(error,133);
        q[j]=lut[65536+id];
      }
      unsigned ab=__builtin_amdgcn_perm(q[1],q[0],0x05010400u);
      unsigned cd=__builtin_amdgcn_perm(q[3],q[2],0x05010400u);
      colors[t]=__builtin_amdgcn_perm(cd,ab,0x05040100u);
      colors[t+16]=__builtin_amdgcn_perm(cd,ab,0x07060302u);
      unsigned ef=__builtin_amdgcn_perm(q[1],q[0],0x07030602u);
      unsigned gh=__builtin_amdgcn_perm(q[3],q[2],0x07030602u);
      colors[t+32]=__builtin_amdgcn_perm(gh,ef,0x05040100u);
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
  byte* dst=reinterpret_cast<byte*>(bases[layer*2+(!key)])+target*32768;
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

template<bool Resident=false,bool FusedQSA=false,int Side=-1,bool Packed=false,bool Fast=true>
__global__ __launch_bounds__(TPB,RESTORE_OCC) void restore(const byte* wire,const int64_t* pairs,
 const int64_t* bases,const uint16_t* signs,int* error,int count,const int64_t* limits=nullptr,int layer_base=0,const int64_t* qsa=nullptr,const unsigned* lut=nullptr){
 // Interleave K/V work for the same layer without changing serialized chunk order.
 int entry=blockIdx.y,layer=layer_base+blockIdx.x/2;bool key=(blockIdx.x%2)==0;
#if RESTORE_ORDER == 1
 layer=layer_base+blockIdx.x%(gridDim.x/2); key=blockIdx.x<(gridDim.x/2);
#elif RESTORE_ORDER == 2
 int linear=blockIdx.y*gridDim.x+blockIdx.x;
 entry=linear%count;int side_layer=linear/count;
 layer=layer_base+side_layer/2;key=side_layer%2==0;
#endif
 if constexpr(Side>=0){
  int linear=blockIdx.y*gridDim.x+blockIdx.x;
  entry=linear%count;layer=layer_base+linear/count;key=(Side==0);
 }
 int chunk=layer+(key?0:12);
 if(signs[layer]<2||signs[layer]>3){if(threadIdx.x==0)atomicExch(error,140);return;}
 // Decoder lookups 1..4 already include the calibrated FP8 inverse transform.
 // Codes, offsets, length checks, anchors and QSA pages are unchanged.
 if constexpr(Fast) lut+=((key?0u:2u)+(unsigned(signs[layer])-2u))*65536u;
 else {if(!threadIdx.x)atomicExch(error,189);return;}
 const int64_t packet_offset=Packed?limits[entry*2+1]:pairs[entry*2];
 const byte* packet=wire+packet_offset;
 const int64_t row=pairs[entry*2+1];
 const int length_total=read_wire<int>(packet+12);
 const int lc_bytes=read_wire<int>(packet+16);
 const int anchor_delta=read_wire<int>(packet+20);
 const int key_bytes=read_wire<int>(packet+24);
 const unsigned qbytes=read_wire<uint16_t>(packet+54);
 if(read_wire<uint64_t>(packet)!=Magic||read_wire<int>(packet+8)!=12||
    qbytes<9792u||qbytes>12672u||
    (key_bytes!=0&&key_bytes!=6144)||length_total<15864||length_total>Capacity||lc_bytes<56||
    lc_bytes>Capacity||length_total!=max(15864,64+key_bytes+1536+int(qbytes)+lc_bytes)){
  if(threadIdx.x==0)atomicExch(error,10);return;
 }
 if(anchor_delta>0||anchor_delta<-3*Capacity||anchor_delta%Capacity){if(threadIdx.x==0)atomicExch(error,127);return;}
 const int anchor_index=entry+anchor_delta/Capacity;
 if constexpr(Packed){
  if(length_total!=limits[entry*2]||anchor_index!=entry-entry%4||key_bytes!=(entry==anchor_index?6144:0)){
   if(threadIdx.x==0)atomicExch(error,127);return;
  }
 }else if constexpr(Resident){
  if(length_total!=limits[entry]){if(threadIdx.x==0)atomicExch(error,13);return;}
 }
 const int64_t anchor_offset=Packed?limits[anchor_index*2+1]:packet_offset+anchor_delta;
 if(anchor_offset<0){if(threadIdx.x==0)atomicExch(error,127);return;}
 const byte* anchor=wire+anchor_offset;
 if(read_wire<uint64_t>(anchor)!=Magic||read_wire<int>(anchor+24)!=6144){if(threadIdx.x==0)atomicExch(error,127);return;}
 const byte* key_meta=anchor+64;
 const byte* value_meta=packet+64+key_bytes;
 const byte* frame=value_meta+1536+qbytes;
 const WireHalfWords sizes{frame+8};
 int offset=0;
#if FRAME_SCAN
 const int scan_lane=threadIdx.x%32;
 offset=scan_lane<chunk ? int(cell8::len(sizes[scan_lane])) : 0;
 #pragma unroll
 for(int delta=16;delta;delta>>=1)offset+=__shfl_xor(offset,delta,32);
#else
 for(int j=0;j<chunk;j++)offset+=cell8::len(sizes[j]);
#endif
 int length=cell8::len(sizes[chunk]);
 if(read_wire<int64_t>(frame)!=24*CS||length<2||length>CS||56+offset+length>lc_bytes||(chunk==23&&56+offset+length!=lc_bytes)){if(threadIdx.x==0)atomicExch(error,11);return;}
 alignas(16) __shared__ long long input[CS/8];__shared__ long long work[4096/8];
 byte* a=reinterpret_cast<byte*>(input);byte* temp=reinterpret_cast<byte*>(work);
 const byte* chunk_data=frame+56+offset;
 if(sizes[chunk]&32768){
   write_mask(signs[layer]==2,(sizes[chunk]&16384)!=0,key,layer,row,key?key_meta:value_meta,chunk_data,length,temp,bases,lut,error);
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
  if(key)write_key_registers<Fast>(a,temp,key_meta,bases,row,layer,signs[layer],lut,error);
  else write_value_registers<true,Fast>(a,a,value_meta,bases,row,layer,lut,error);
 }else{
  // An uncompressed LC chunk still contains 2- or 3-level symbols.
  auto* out=reinterpret_cast<byte*>(bases[layer*2+(key?0:1)])+row*32768;
  for(int i=threadIdx.x;i<CS;i+=TPB){
   int chan=i%256, token=i/256;
   unsigned id=key?read_wire<uint16_t>(key_meta+2*(layer*256+chan)):
                   read_wire<uint16_t>(value_meta+2*(layer*64+token));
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
   const unsigned qlo=layer?read_wire<uint16_t>(packet+32+2*(layer-1)):0u;
   const unsigned qhi=read_wire<uint16_t>(packet+32+2*layer);
   if(qlo>qhi||qhi>qbytes||qhi-qlo<816||qhi-qlo>1056||qlo<unsigned(layer)*816u||qlo>unsigned(layer)*1056u){
       if(!th)atomicExch(error,163);
       return;
   }
   const byte* group=value_meta+1536+qlo;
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
extern "C" int pd_restore_scaled40(const byte* wire,const int64_t* pairs,const int64_t* bases,
 const int64_t* qsa,const uint16_t* signs,int* error,int count,hipStream_t stream,
 const int64_t* descriptors,const unsigned* lut,int fast){
 if(!wire||!descriptors||!qsa||!lut||count<4||count>256||count%4)return -1;
 if(fast)page67::restore<false,true,-1,true,true><<<dim3(24,count),TPB,0,stream>>>(wire,pairs,bases,signs,error,count,descriptors,0,qsa,lut);
 else page67::restore<false,true,-1,true,false><<<dim3(24,count),TPB,0,stream>>>(wire,pairs,bases,signs,error,count,descriptors,0,qsa,lut);
 return int(hipGetLastError());
}
