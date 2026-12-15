#include "qwen-opt67-tuned.hip"
#include <hip/hip_fp16.h>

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

namespace p0_chunk_stage {
__device__ __forceinline__ unsigned even147(unsigned x){
 x&=0x55555555u;x=(x|(x>>1))&0x33333333u;x=(x|(x>>2))&0x0f0f0f0fu;
 x=(x|(x>>4))&0x00ff00ffu;return (x|(x>>8))&0xffffu;
}
template<int Flags,bool Key>
static __device__ inline bool lc_planes_fast(int& csize, const unsigned long long (&raw)[4],
                          byte* const out, byte* const temp,int amount,int& signpos,int& signbits,bool early)
{
  const int tid = threadIdx.x;
  const int subwarp = tid / 32;
  const int sublane = tid % 32;
  const int extra = 0;
  const int avail = CS - 2 - extra;
  int* const temp_w = (int*)temp;
  byte* const bitmap = (byte*)&temp_w[WS + 1];
  int* const slot = (int*)((Flags&8) ? out : temp + FX_SLOT_OFF);
  unsigned short* const dataout = (unsigned short*)out;
  FX_HOOK_DECL

  // 1) 转置，每线程持有 4 个输出 64 位字
  unsigned long long v[4];
  int s[4];
#pragma unroll
  for (int it = 0; it < 2; it++) {
    const int i = subwarp * 64 + sublane + it * TPB * 2;
    unsigned long long a0 = raw[2 * it];
    unsigned long long a1 = raw[2 * it + 1];
    if constexpr(Key) p0_lc_net_perm(a0,a1,sublane);
    // V input already consists of exact LC bitplanes.
    const int k = i / 64;
    v[2 * it] = a0;
    s[2 * it] = fx_slot(k, sublane);
    v[2 * it + 1] = a1;
    s[2 * it + 1] = fx_slot(k, sublane + 32);
  }
  if constexpr (Flags&8) __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; r++) slot[s[r]] = fx_nz4(v[r]);
  __syncthreads();
  FX_HOOK(0)

  // 2) 线程 t 负责 bitmap 字 t（words 16t..16t+15 = 64 位字 4t..4t+3），同 d_ZEencodebyteshort
  const int j = tid / 8;
  int sidx[4];
  int bmp = 0;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    sidx[r] = fx_slot(4 * (tid % 8) + r, j);
    bmp |= slot[sidx[r]] << (4 * r);
  }
  ((unsigned short*)bitmap)[tid] = (unsigned short)bmp;
  const int cnt = __popc(bmp);
  int pos, zero_total=0;
  if constexpr (Flags&512) {
    // A chunk has at most 8192 nonzero 16-bit words and 16384
    // non-middle symbols. No carry is possible between the two scans.
    static_assert(Flags==1663 && CS==16384 && TPB==512);
    pos=p0_lc_ze_exclusive<true>(cnt+(amount<<16),temp_w,zero_total);
    signpos=pos>>16; signbits=zero_total>>16;
    pos&=65535; zero_total&=65535;
    // The old LC must emit every nonzero word plus two size bytes.
    // Equality is resolved by running LC, preserving the exact tie rule.
    if(early && 2*zero_total+2>2048+((signbits+7)>>3))return false;
  } else {
    pos=block_prefix_sum(cnt,temp_w);
    if (tid==TPB-1) temp_w[WS]=pos;
    pos-=cnt;
  }
#pragma unroll
  for (int r = 0; r < 4; r++) slot[sidx[r]] = pos + __popc(bmp & ((1 << (4 * r)) - 1));
  __syncthreads();
  FX_HOOK(1)

  // With aliased scratch, finish every slot load before any output store.
  int offsets[4];
#pragma unroll
  for (int r=0;r<4;++r) offsets[r]=slot[s[r]];
  if constexpr (Flags&8) __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; r++) {
    int p = offsets[r];
    if constexpr (Flags&256) {
      if (fx_nz4(v[r])==15) {
        if (!(p&3)) {
          *reinterpret_cast<unsigned long long*>(dataout+p)=v[r];
        } else if (!(p&1)) {
          auto* dst=reinterpret_cast<uint32_t*>(dataout+p);
          dst[0]=uint32_t(v[r]);
          dst[1]=uint32_t(v[r]>>32);
        } else {
          dataout[p]=static_cast<unsigned short>(v[r]);
          *reinterpret_cast<uint32_t*>(dataout+p+1)=uint32_t(v[r]>>16);
          dataout[p+3]=static_cast<unsigned short>(v[r]>>48);
        }
        continue;
      }
    }
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const unsigned short val = (unsigned short)(v[r] >> (16 * w));
      if (val != 0) dataout[p++] = val;
    }
  }
  FX_HOOK(2)
  int wpos = (Flags&512)?zero_total:temp_w[WS];

  // 4) 位图重复消除与长度字段（d_RZE<unsigned short> 中零消除之后的步骤）
  wpos *= sizeof(unsigned short);
  if (wpos >= avail) return false;
  if constexpr (!(Flags&2)) __syncthreads();
  FX_HOOK(3)

  // check if not all zeros
  if (wpos != 0) {
    // 第 1 级（1024 字节）：原实现
    int cnt = avail - wpos;
    if constexpr (Flags&2) {
      auto* re_work=reinterpret_cast<int*>(temp+FX_RED_OFF);
      if (!p0_re_first<(Flags&16)!=0,(Flags&64)!=0>(bitmap,out+wpos,cnt,bitmap+1024,re_work)) return false;
    } else {
      if (!d_REencode<byte, 2048 / sizeof(unsigned short), true>(&bitmap[0], 2048 / sizeof(unsigned short), &out[wpos], cnt, &bitmap[2048 / sizeof(unsigned short)], temp_w)) return false;
    }
    wpos += cnt;
    __syncthreads();
    FX_HOOK(4)

    // 第 2、3 级与末级 bitmap：单个 wave 完成，结果经 LDS 广播（省掉约 5 次全块同步）
    if (tid < WS) {
      int r;
      if constexpr (Flags&4)
        r=p0_re_tail_ballot<(Flags&64)!=0>(bitmap+1024,out,wpos,avail);
      else
        r=fx_re_tail_encode_wave(bitmap+1024,out,wpos,avail);
      if (tid == 0) temp_w[WS] = r;
    }
    __syncthreads();
    wpos = temp_w[WS];
    if (wpos < 0) return false;
    FX_HOOK(5)
  }
  FX_HOOK(6)

  // output old csize and update csize
  const int new_size = wpos + 2 + extra;
  if (tid == 0) {
    out[new_size - 2] = csize;  // bottom byte
    out[new_size - 1] = csize >> 8;  // second byte
  }
  csize = new_size;
  return true;
}

}
namespace value_fusion {
__device__ __forceinline__ float val(uint8_t b){return __half2float(__ushort_as_half(uint16_t(b)<<8));}
__device__ __forceinline__ uint16_t bf(float x){unsigned b=__float_as_uint(x);return (b+0x7fff+((b>>16)&1))>>16;}
__device__ __forceinline__ float fv(uint16_t x){return __uint_as_float(unsigned(x)<<16);}
__device__ __forceinline__ float br(float x){return fv(bf(x));}
__device__ __forceinline__ uint8_t quant(float x,float lo,float inv,int levels){return min(levels-1,max(0,__float2int_rn(br(br(x-lo)*inv))));}

__device__ __forceinline__ uint8_t quant23(float x,float lo,float inv,int levels){
 float y=br(x-lo)*inv;
 // Exact midpoints of the BF16 rounding bins at 0.5 and 1.5.
 // Ties at 0.501953125 round to 0.5 (then integer zero).
 // Ties at 1.49609375 round to 1.5 (then integer two).
 return uint8_t((y>0.501953125f)+((levels==3)&&(y>=1.49609375f)));
}

struct QuantPart{const int64_t* pointers;const int* precision;uint8_t* codes;uint16_t* minimum;uint16_t* scale;};

using namespace p0_chunk_stage;

}
/* One immutable LUT per encoder, initialized on the codec stream. Entries
 * are ordered FP8 boundary bytes for 2 levels and 3 levels, respectively. */
namespace value_fusion {
__device__ __forceinline__ unsigned order4(unsigned q){
    unsigned pos=q^(((q&0x80808080u)>>7)*127u|0x80808080u);
    unsigned nan_bits=((q&0x7f7f7f7fu)+0x03030303u)&0x80808080u;
    return pos&~((nan_bits>>7)*255u);
}
__device__ __forceinline__ unsigned gep4(unsigned q,unsigned threshold){
    unsigned different=q^threshold;
    unsigned ge=(q|0x80808080u)-(threshold&0x7f7f7f7fu);
    return (((different&q)|(~different&ge))&0x80808080u)>>7;
}
__device__ __forceinline__ unsigned bin4(unsigned src,unsigned a,unsigned b){
    const unsigned x=order4(src),l=gep4(x,a),h=gep4(x,b);
    return (l^h)|(h<<1);
}
__device__ __forceinline__ unsigned find_cut(float lo,float hi,int level,int q){
    float scale=br(fmaxf(br(hi-lo),br(1e-5f))/float(level-1));
    float inv=1.f/scale;
    unsigned left=4,right=252;
    #pragma unroll
    for(int i=0;i<8;i++){
        unsigned order=(left+right)>>1;
        unsigned symbol=order^((order&128)?128u:255u);
        unsigned up=quant23(val(uint8_t(symbol)),lo,inv,level)>=q;
        if(left<right){
            left=up?left:order+1;
            right=up?order:right;
        }
    }
    return left;
}
__global__ void init_cuts(unsigned* table){
    unsigned id=blockIdx.x*256+threadIdx.x;
    unsigned l=id&255,h=id>>8;
    float lo=val(l),hi=val(h);
    unsigned cut=0xffffffffu;
    if((l&127)<124 && (h&127)<124 && lo<=hi){
        unsigned a=find_cut(lo,hi,2,1);
        unsigned b=find_cut(lo,hi,3,1),c=find_cut(lo,hi,3,2);
        cut=a|(b<<8)|(c<<16)|0xff000000u;
    }
    table[id]=cut;
}
__device__ __forceinline__ unsigned cut_a(unsigned cut,int level){return (cut>>(level==2?0:8))&255;}
__device__ __forceinline__ unsigned cut_b(unsigned cut,int level){return (cut>>(level==2?24:16))&255;}
__global__ void validate_cuts(const unsigned* table,unsigned* report){
    unsigned id=blockIdx.x,l=id&255,h=id>>8,v=threadIdx.x;
    if((l&127)>124 || (h&127)>124)return;
    float lo=val(l),hi=val(h),x=val(v);
    if(lo>hi || x<lo || x>hi)return;
    #pragma unroll
    for(int level=2;level<=3;level++){
        float scale=br(fmaxf(br(hi-lo),br(1e-5f))/float(level-1));
        float inv=1.f/scale;
        unsigned ref=quant23(x,lo,inv,level);
        unsigned cut=table[id];
        unsigned a=cut_a(cut,level)*0x01010101u,b=cut_b(cut,level)*0x01010101u;
        unsigned r=bin4(v*0x01010101u,a,b);
        if(r!=ref*0x01010101u){
            atomicAdd(report,1);
            atomicMin(report+1,id|(v<<16)|(level<<24));
        }
    }
}
} // namespace value_fusion
extern "C" int pd_cuts_init(unsigned* table,hipStream_t stream){
 if(!table)return -1;
 value_fusion::init_cuts<<<256,256,0,stream>>>(table);
 return int(hipGetLastError());
}
extern "C" int pd_cuts_validate(const unsigned* table,unsigned* report,hipStream_t stream){
 if(!table||!report)return -1;
 value_fusion::validate_cuts<<<65536,256,0,stream>>>(table,report);
 return int(hipGetLastError());
}

namespace value_fusion {
}

namespace value_fusion {
using h2_kv = _Float16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ h2_kv evens(unsigned p){return __builtin_bit_cast(h2_kv,(p&0x00ff00ffu)<<8);}
__device__ __forceinline__ h2_kv odds(unsigned p){return __builtin_bit_cast(h2_kv,p&0xff00ff00u);}
__device__ __forceinline__ h2_kv sml(h2_kv a,h2_kv b){return __builtin_elementwise_min(a,b);}
__device__ __forceinline__ h2_kv big(h2_kv a,h2_kv b){return __builtin_elementwise_max(a,b);}
__device__ __forceinline__ h2_kv adj(h2_kv a,int d){
 return __builtin_bit_cast(h2_kv,__shfl_xor(__builtin_bit_cast(unsigned,a),d,64));}
struct Span4 {
 h2_kv a=evens(0x7c7c7c7cu),b=a,c=evens(0xfcfcfcfcu),d=c;
 __device__ __forceinline__ void consume(unsigned q){
    h2_kv x=evens(q),y=odds(q);
    a=sml(a,x);b=sml(b,y);c=big(c,x);d=big(d,y);
 }
 __device__ __forceinline__ void exchange(int i){
    a=sml(a,adj(a,i));b=sml(b,adj(b,i));
    c=big(c,adj(c,i));d=big(d,adj(d,i));
 }
 __device__ __forceinline__ float lower(int r){return float((r&1?b:a)[r>>1]);}
 __device__ __forceinline__ float upper(int r){return float((r&1?d:c)[r>>1]);}
};
} 

namespace value_fusion {
template<int Columns>
__global__ __launch_bounds__(256) void key_tile(QuantPart p,const int64_t* pages,int groups,const unsigned* cuts){
 constexpr int Lanes=Columns/4,Rows=256/Lanes,Repeats=256/Rows;
 int tile=blockIdx.x%(256/Columns),lg=blockIdx.x/(256/Columns),layer=lg/groups,group=lg%groups;
 if(p.precision[layer]<2||p.precision[layer]>3){__builtin_trap();return;}
 int lane=threadIdx.x%Lanes,row=threadIdx.x/Lanes,col=tile*Columns+lane*4;
 const uint8_t* src=reinterpret_cast<const uint8_t*>(p.pointers[layer]);
 uint32_t packed[Repeats];float lo[4],hi[4];
 #pragma unroll
 for(int d=0;d<4;d++){lo[d]=INFINITY;hi[d]=-INFINITY;}
 #pragma unroll
 for(int i=0;i<Repeats;i++){
  int token=row+i*Rows;int64_t physical=pages[group*4+token/64];
  packed[i]=*reinterpret_cast<const uint32_t*>(src+physical*16384+(token%64)*256+col);
  #pragma unroll
  for(int d=0;d<4;d++){float x=val(uint8_t(packed[i]>>(d*8)));lo[d]=fminf(lo[d],x);hi[d]=fmaxf(hi[d],x);}
 }
 __shared__ uint32_t extrema[Rows][Columns];
 __shared__ unsigned cuts0[Columns],cuts1[Columns];
 #pragma unroll
 for(int d=0;d<4;d++)extrema[row][lane*4+d]=unsigned(bf(lo[d]))|(unsigned(bf(hi[d]))<<16);
 __syncthreads();
 if(threadIdx.x<Columns){
  int c=threadIdx.x;float low=INFINITY,high=-INFINITY;
  #pragma unroll
  for(int r=0;r<Rows;r++){unsigned x=extrema[r][c];low=fminf(low,fv(uint16_t(x)));high=fmaxf(high,fv(uint16_t(x>>16)));}
  float scale=br(fmaxf(br(high-low),br(1e-5f))/float(p.precision[layer]-1));
  unsigned il=__half_as_ushort(__float2half_rn(low))>>8;
  unsigned ih=__half_as_ushort(__float2half_rn(high))>>8;
  unsigned pair=cuts[il|(ih<<8)];
  cuts0[c]=cut_a(pair,p.precision[layer]);
  cuts1[c]=cut_b(pair,p.precision[layer]);
  p.minimum[lg*256+tile*Columns+c]=bf(low);p.scale[lg*256+tile*Columns+c]=bf(scale);
 }
 __syncthreads();
 unsigned a=0,b=0;
 #pragma unroll
 for(int d=0;d<4;d++){
   a|=cuts0[lane*4+d]<<(8*d);
   b|=cuts1[lane*4+d]<<(8*d);
 }
 #pragma unroll
 for(int i=0;i<Repeats;i++){
  unsigned result=bin4(packed[i],a,b);
  unsigned lo4=((result&0x01010101u)*0x01020408u)>>24;
  unsigned hi4=(((result>>1)&0x01010101u)*0x01020408u)>>24;
  p.codes[lg*16384+(row+i*Rows)*64+col/4]=uint8_t(lo4|(hi4<<4));
 }
}
} // namespace value_fusion
extern "C" int pd_key_cuts(value_fusion::QuantPart p,const int64_t* pages,const uint16_t*,int groups,
 int columns,hipStream_t stream,const unsigned* cuts){
 if(!cuts||groups<1||groups>64||!p.codes)return -1;
 if(columns==64)value_fusion::key_tile<64><<<12*groups*4,256,0,stream>>>(p,pages,groups,cuts);
 else if(columns==128)value_fusion::key_tile<128><<<12*groups*2,256,0,stream>>>(p,pages,groups,cuts);
 else if(columns==32)value_fusion::key_tile<32><<<12*groups*8,256,0,stream>>>(p,pages,groups,cuts);
 else return -2;
 return int(hipGetLastError());
}

namespace kvsign {

__device__ __forceinline__ unsigned compact_flags(unsigned high,unsigned mask){
 // Each bit of high implies the corresponding bit of mask.
 unsigned jump=((high>>1)&~mask)&0x55555555u;
 unsigned x=high^(jump*3u);
 const unsigned full=mask&(mask>>1)&0x11111111u;
 const unsigned one=(mask^(mask>>1))&0x11111111u;
 const unsigned b=(x>>2)&0x33333333u;
 unsigned y=(x&0x33333333u)|(b&~((one|full)*3u))|((b&(one*3u))<<1)|((b&(full*3u))<<2);
 unsigned z=0;
 #pragma unroll
 for(int i=0;i<8;i++)z|=((y>>(i*4))&15u)<<__popc(mask&((1u<<(i*4))-1));
 return z;
}
}
using kvsign::compact_flags;
namespace mixedencode {
__device__ __forceinline__ unsigned merge4(unsigned x){
 x&=0x0f0f0f0fu;
 x=(x|(x>>4))&0x00ff00ffu;
 return (x|(x>>8))&65535u;
}

using namespace p0_chunk_stage;

__device__ __forceinline__ int sign_offset(int n,int& total,int* scratch) {
  int lane=threadIdx.x&63, wave=threadIdx.x>>6;
  int sum=n;
  #pragma unroll
  for(int step=1;step<=32;step*=2){
    unsigned other=__shfl_up(sum,step,64);
    if(lane>=step)sum+=other;
  }
  if(lane==63)scratch[wave]=sum;
  __syncthreads();
  total=0;
  #pragma unroll
  for(int i=0;i<8;i++){
    int v=scratch[i];
    if(i<wave)sum+=v;
    total+=v;
  }
  __syncthreads();
  return sum-n;
}

// Two-stage coding: a fixed "not middle" mask, followed by byte- or bit-aligned
// signs. A block must beat the already computed LC output before it is used.
__device__ __forceinline__ bool emit_sign_mask(bool tight,unsigned mask,unsigned high,int original,
   int chunk,byte* payload,unsigned short* sizes,byte* temp,int pos,int total){
  const int amount=tight?__popc(mask):(__popc(mask)+7)/8;
  if(!tight)__builtin_trap();
  const int length=2048+(tight?(total+7)/8:total);
  if(length>=original)return false;
  unsigned flags=compact_flags(high,mask);
  auto* out=payload+CS*chunk;
  reinterpret_cast<unsigned*>(out)[threadIdx.x]=mask;
  if(tight){
    // Install packed signs in 2 KiB of reusable scratch. Each sign contributes
    // exactly once. The last worker may have no signs and pos==16384.
    unsigned* bits=reinterpret_cast<unsigned*>(temp);
    int t=threadIdx.x,shift=pos&31;
    bits[t]=0;
    __syncthreads();
    if(amount>0){
      if(flags<<shift)atomicOr(bits+(pos>>5),flags<<shift);
      if(shift+amount>32)atomicOr(bits+(pos>>5)+1,flags>>(32-shift));
    }
    __syncthreads();
    if(t<(total>>5))reinterpret_cast<unsigned*>(out+2048)[t]=bits[t];
    if(t<(((total&31)+7)>>3))out[2048+(total>>5)*4+t]=temp[(total>>5)*4+t];
  }else{
    #pragma unroll
    for(int j=0;j<4;j++)if(j<amount)out[2048+pos+j]=byte(flags>>(j*8));
  }
  if(threadIdx.x==0)sizes[chunk]=uint16_t(0x8000|length);
  return true;
}
/* The TUPL permutation packs four columns per lane, then transposes 16
   aligned lanes of equal parity to one LC word. V already owns its two
   16-bit LC words in-register. Each nonzero LC word costs at least 2 B. */
template<bool Key>
__device__ __forceinline__ int tile_nz(unsigned lo,unsigned hi){
 if constexpr(Key){
   #pragma unroll
   for(int d=2;d<=16;d*=2) {
     lo|=__shfl_xor(lo,d,64);
     hi|=__shfl_xor(hi,d,64);
   }
   return (threadIdx.x&30)?0:(__popc(lo)+__popc(hi));
 }
 return int((lo&65535)!=0)+int((lo>>16)!=0)+int((hi&65535)!=0)+int((hi>>16)!=0);
}
template<bool Key>
__device__ __forceinline__ bool tile_encode(unsigned low,unsigned hi,bool binary,byte* payload,
        unsigned short* sizes,int chunk,byte* temp,int policy){
 const unsigned t=threadIdx.x,lane=t&63;
 const unsigned mark=binary?low:~low;
 const unsigned mask=cell8::rearrange(mark,Key,false);
 unsigned tags=0;
 #pragma unroll
 for(int j=0;j<4;j++){
    const unsigned b=(mask>>(8*j))&255u;
    tags|=unsigned(b!=0 && !(binary && b==255u))<<j;
 }
 const int literals=__popc(tags);
 int* scratch=reinterpret_cast<int*>(temp);
 int nz=tile_nz<Key>(low,hi);
 #pragma unroll
 for(int d=32;d;d/=2)nz+=__shfl_xor(nz,d,64);
 if(!lane)scratch[8+(t>>6)]=nz;
 int counts;
 int prefix=p0_lc_ze_exclusive<true>(literals+((binary?0:__popc(mark))<<12),scratch,counts);
 int nonzeros=0;
 #pragma unroll
 for(int j=0;j<8;j++)nonzeros+=scratch[8+j];
 int pos=prefix&4095,total=counts&4095;
 int bitpos=binary?(t*4-pos):(prefix>>12);
 int bits=binary?(2048-total):(counts>>12);
 int old=2048+(binary?0:((bits+7)>>3));
 int size=256+total+((bits+7)>>3);
 bool take=size<old;
 int outsize=take?size:old;
 __syncthreads();
 if(outsize>2*nonzeros+2)return false;
 auto* dst=payload+chunk*CS;
 if(!take){
   if(binary){
     reinterpret_cast<unsigned*>(dst)[t]=mark;
     if(t==0)sizes[chunk]=0x8800;
     return true;
   }
   return emit_sign_mask(true,mark,hi,CS,chunk,payload,sizes,temp,bitpos,bits);
 }
 unsigned extra=0;
 const unsigned other=__shfl_xor(tags,1,64);
 if(!(t&1))dst[t/2]=byte(tags|(other<<4));
 int bitcount=binary?4-literals:__popc(mark);
 #pragma unroll
 for(int j=0;j<4;j++){
    unsigned at=__popc(tags&((1u<<j)-1));
    if((tags>>j)&1)dst[256+pos+at]=byte(mask>>(8*j));
    else if(binary)extra|=((mask>>(8*j))&1u)<<(j-at);
 }
 if(!binary){
   extra=compact_flags(hi,mark);
 }
 unsigned* words=reinterpret_cast<unsigned*>(temp);
 if(t<(bits+31)/32)words[t]=0;
 __syncthreads();
 if(bitcount){
   unsigned left=bitpos&31;
   if((extra<<left)!=0u)atomicOr(words+(bitpos>>5),extra<<left);
   if(left+bitcount>32)atomicOr(words+(bitpos>>5)+1,extra>>(32-left));
 }
 __syncthreads();
 for(int j=t;j<((bits+7)>>3);j+=512)dst[256+total+j]=temp[j];
 if(!t)sizes[chunk]=uint16_t(0xc000u|size);
 return true;
}

__device__ __forceinline__ unsigned key_mask(uint4 p,uint4 q,int shift){
  // Pack one bit from each of 32 byte-sized symbols in little-endian order.
  unsigned input[8]={p.x,p.y,p.z,p.w,q.x,q.y,q.z,q.w}, out=0;
  #pragma unroll
  for(int j=0;j<8;j++){
    unsigned bits=((input[j]>>shift)&0x01010101u);
    out|=((bits*0x01020408u)>>24)<<(4*j);
  }
  return out;
}

using namespace p0_chunk_stage;
using namespace value_fusion;
template<int Flags=1663,int PageSide=0>
__device__ __forceinline__ void key(int enable,int block,const byte* symbols,byte* payload,unsigned short* sizes,int padded,byte* a,byte* temp){
    auto* abuf=reinterpret_cast<long long*>(a);
    static_assert(PageSide >= -1 && PageSide <= 1, "Invalid page side");
    // Keep the original LC arithmetic; select disjoint K/V chunks per page.
    const int chunk = PageSide < 0 ? int(block)
        : int(block) / 12 * 24 + PageSide * 12 + int(block) % 12;
    const int tid = threadIdx.x;
    const auto* from=reinterpret_cast<const uint2*>(symbols+(int(block)%12*padded+int(block)/12)*(CS/4));
    uint2 h=from[tid];
    unsigned first=merge4(h.x)|(merge4(h.y)<<16);
    bool binary=enable&1;
    unsigned upper=binary?0:merge4(h.x>>4)|(merge4(h.y>>4)<<16);
    if(tile_encode<true>(first,upper,binary,payload,sizes,chunk,temp,0))return;
    // Rare sparse blocks still go through the reference TUPL/LC path.
    unsigned o[8];
    #pragma unroll
    for(int j=0;j<8;j++){
       unsigned lo=((first>>(4*j))&15u),hi=((upper>>(4*j))&15u);
       o[j]=((lo*0x204081u)&0x01010101u)|(((hi*0x204081u)&0x01010101u)<<1);
    }
    uint4 p=make_uint4(o[0],o[1],o[2],o[3]),q=make_uint4(o[4],o[5],o[6],o[7]);
    const unsigned long long raw[4]={
        p.x|(static_cast<unsigned long long>(p.y)<<32),p.z|(static_cast<unsigned long long>(p.w)<<32),
        q.x|(static_cast<unsigned long long>(q.y)<<32),q.z|(static_cast<unsigned long long>(q.w)<<32),
    };
    p0_tupl_store_perm(a,raw);
    __syncthreads();
    int length=CS,signpos=0,signbits=0;

    bool good;
    if constexpr (Flags&126) {
        unsigned long long transformed[4];
        fx_bit8_load(reinterpret_cast<const unsigned long long*>(a),transformed);
        good=lc_planes_fast<Flags,true>(length,transformed,a,temp,binary?0:__popc(~first),signpos,signbits,enable&2);
    } else {
        good=fx_bit8_rze2_encode(length,reinterpret_cast<const unsigned long long*>(a),a,temp);
    }
    __syncthreads();
    auto* dst=reinterpret_cast<uint4*>(payload+chunk*CS);
    if(length>2048){
        if(binary){
            reinterpret_cast<unsigned*>(dst)[tid]=first;
            if(!tid)sizes[chunk]=0x8800;
            return;
        }
        if(emit_sign_mask(true,~first,upper,good?length:CS,chunk,payload,sizes,temp,signpos,signbits))return;
    }
    if constexpr (Flags&1) {
        if (!good || length>=CS) {
            length=CS;
            dst[2*tid]=p;
            dst[2*tid+1]=q;
        }
    } else {
        if (!good || length>=CS) {
            length=CS;
            #pragma unroll
            for (int j=0;j<4;++j) abuf[4*tid+j]=raw[j];
        }
        __syncthreads();
    }
    if (tid==0) sizes[chunk]=length;
    if (!(Flags&1) || (good && length<CS)) {
        const auto* src=reinterpret_cast<const uint4*>(a);
        const int words=length/16;
        if constexpr (Flags&128) {
            if (tid<words) dst[tid]=src[tid];
            if (tid+TPB<words) dst[tid+TPB]=src[tid+TPB];
        } else {
            for (int i=tid;i<words;i+=TPB) dst[i]=src[i];
        }
        if (tid<(length&15)) {
            const int i=(length&~15)+tid;
            payload[chunk*CS+i]=a[i];
        }
    }
}
template<bool Swizzle,int Flags=1663>
__device__ __forceinline__ void value(const unsigned* cuts,int enable,int block,QuantPart part,const int64_t* pages,int groups,byte* payload,unsigned short* sizes,byte* a,byte* temp){
 if(part.precision[block/(groups*4)]<2 || part.precision[block/(groups*4)]>3 || part.codes){__builtin_trap();return;}
 auto* abuf=reinterpret_cast<long long*>(a);
 const int tid=threadIdx.x;
 int page=block%(groups*4),layer=block/(groups*4);
 int row=(threadIdx.x%16)*4,channel=threadIdx.x/16,warp=threadIdx.x/64;
 const uint8_t* src=reinterpret_cast<const uint8_t*>(part.pointers[layer])+pages[page]*16384;
 uint32_t packed[8];Span4 span;
 #pragma unroll
 for(int d=0;d<8;d++){
  packed[d]=*reinterpret_cast<const uint32_t*>(src+(channel+d*32)*64+row);
  span.consume(packed[d]);
 }
 span.exchange(16);span.exchange(32);
 float (*lows)[64]=reinterpret_cast<float (*)[64]>(temp);float (*highs)[64]=lows+8;unsigned* bounds=reinterpret_cast<unsigned*>(&highs[8][0]);
 uint8_t* scratch=a;
 if(channel%4==0){
  #pragma unroll
  for(int r=0;r<4;r++){lows[warp][row+r]=span.lower(r);highs[warp][row+r]=span.upper(r);}
 }
 __syncthreads();
 if(threadIdx.x<64){
  int r=threadIdx.x;float lo=INFINITY,hi=-INFINITY;
  #pragma unroll
  for(int w=0;w<8;w++){lo=fminf(lo,lows[w][r]);hi=fmaxf(hi,highs[w][r]);}
  float scale=br(fmaxf(br(hi-lo),br(1e-5f))/float(part.precision[layer]-1));
  unsigned il=__half_as_ushort(__float2half_rn(lo))>>8;
  unsigned ih=__half_as_ushort(__float2half_rn(hi))>>8;
  unsigned cut=cuts[il|(ih<<8)];
  bounds[r]=cut_a(cut,part.precision[layer]);
  bounds[64+r]=cut_b(cut,part.precision[layer]);
  int ix=(layer*groups*4+page)*64+r;part.minimum[ix]=bf(lo);part.scale[ix]=bf(scale);
 }
 __syncthreads();
 unsigned interleaved[2]={0,0};
 unsigned ca=0,cb=0;
 #pragma unroll
 for(int r=0;r<4;r++){
   ca|=bounds[row+r]<<(8*r);
   cb|=bounds[64+row+r]<<(8*r);
 }
 #pragma unroll
 for(int d=0;d<8;d++){
   unsigned q=bin4(packed[d],ca,cb);
   interleaved[d&1]|=q<<(2*(3-d/2));
 }
 #pragma unroll
 for(int i=0;i<2;i++)interleaved[i]=__builtin_amdgcn_perm(interleaved[i],interleaved[i],0x00010203u);
 const int tile_chunk=page*24+12+layer;
 const unsigned tile_lo=even147(interleaved[0])|(even147(interleaved[1])<<16);
 const bool tile_bin=enable&1;
 const unsigned tile_hi=tile_bin?0:(even147(interleaved[0]>>1)|(even147(interleaved[1]>>1)<<16));
 __syncthreads();
 if(tile_encode<false>(tile_lo,tile_hi,tile_bin,payload,sizes,tile_chunk,temp,0))return;
 #pragma unroll
 for(int side=0;side<2;side++){
  #pragma unroll
  for(int bit=0;bit<2;bit++){
   int ix=((bit*4+row/16)*64+channel+side*32)*4+3-(row%16)/4;
   if constexpr(Swizzle)ix^=(ix>>4)&63;
   reinterpret_cast<unsigned short*>(a)[ix]=even147(interleaved[side]>>bit);
  }
 }
 __syncthreads();
 unsigned long long planes[4]={};
 const int subwarp=tid/32,lane=tid%32;
 if((lane&6)==6){
  #pragma unroll
  for(int it=0;it<2;it++){
   #pragma unroll
   for(int side=0;side<2;side++){
    int cbase=(side?0:32)+(3-lane/8)*8+subwarp/4+it*4;
    int word=((7-lane%8)*4+subwarp%4)*64+cbase;
    if constexpr(Swizzle){
     unsigned long long v=0;
     #pragma unroll
     for(int h=0;h<4;h++){int ix=word*4+h;ix^=(ix>>4)&63;v|=static_cast<unsigned long long>(reinterpret_cast<unsigned short*>(a)[ix])<<(16*h);}
     planes[2*it+side]=v;
    }else planes[2*it+side]=reinterpret_cast<unsigned long long*>(a)[word];
   }
  }
 }
 // lc_planes147 completes all input reads before reusing the same scratch as slots.
 const int chunk=page*24+12+layer;
 unsigned mask=~(even147(interleaved[0])|(even147(interleaved[1])<<16));
 int length=CS,signpos=0,signbits=0;
 bool binary=enable&1;
 bool good=lc_planes_fast<Flags,false>(length,planes,a,temp,binary?0:__popc(mask),signpos,signbits,enable&2);
 __syncthreads();
 if(length>2048){
   unsigned hi=even147(interleaved[0]>>1)|(even147(interleaved[1]>>1)<<16);
   if(binary){
     reinterpret_cast<unsigned*>(payload+CS*chunk)[tid]=~mask;
     if(!tid)sizes[chunk]=0x8800;
     return;
   }
   if(emit_sign_mask(true,mask,hi,good?length:CS,chunk,payload,sizes,temp,signpos,signbits))return;
 }
 auto* dst=reinterpret_cast<uint4*>(payload+chunk*CS);
 if(!good || length>=CS){
  // Safe original-byte fallback; small alphabets normally cannot reach this bound.
  length=CS;
  #pragma unroll
  for(int j=0;j<32;j++){
   int g=tid*32+j,token=g/256,col=g%256,ix=(layer*groups*4+page)*64+token;
   payload[chunk*CS+g]=quant(val(src[col*64+token]),fv(part.minimum[ix]),1.f/fv(part.scale[ix]),part.precision[layer]);
  }
 }else{
  const auto* from=reinterpret_cast<const uint4*>(a);
  for(int i=tid;i<length/16;i+=TPB)dst[i]=from[i];
  if(tid<(length&15)){int i=(length&~15)+tid;payload[chunk*CS+i]=a[i];}
 }
 if(tid==0)sizes[chunk]=length;
}

template<int Order,int Occupancy,int Flags>
__global__ __launch_bounds__(512,Occupancy) void run(const unsigned* cuts,const byte* codes,QuantPart part,const int64_t* pages,int groups,int count,byte* payload,unsigned short* sizes){
 alignas(16) __shared__ long long buf[CS/8];
 __shared__ long long tmp[(FX_SLOT_OFF<4608?4608:FX_SLOT_OFF)/8];
 byte* a=reinterpret_cast<byte*>(buf);byte* temp=reinterpret_cast<byte*>(tmp);
 int b=blockIdx.x;bool iskey;int logical;
 if constexpr(Order==1){
  if(count==groups*4){iskey=(b%2)==0;logical=b/2;}
  else{iskey=b<count*12;logical=iskey?b:b-count*12;}
 }else{iskey=b<count*12;logical=iskey?b:b-count*12;}

 if(iskey)key(int(part.precision[logical%12]==2)|((Flags&1)*2),logical,codes,payload,sizes,groups*4,a,temp);
 else value<false>(cuts,int(part.precision[logical/(groups*4)]==2)|(Flags&2),logical,part,pages,groups,payload,sizes,a,temp);
}
}

extern "C" int lc_v10_cuts(const byte* codes,value_fusion::QuantPart part,const int64_t* pages,int groups,int count,byte* payload,unsigned short* sizes,hipStream_t stream,int variant,const unsigned* cuts){
 if(!cuts||groups<1||groups>64||count!=4*groups||variant!=3)return -1;
 mixedencode::run<0,2,3><<<12*(count+groups*4),512,0,stream>>>(cuts,codes,part,pages,groups,count,payload,sizes);
 return int(hipGetLastError());
}
