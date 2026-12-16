// Modified by Hygon Information Technology Co., Ltd., 2026.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
namespace gather93 {
using u=unsigned;
using B=unsigned char;
// E5M2 is exactly the upper byte of IEEE binary16; model descales act before BF16 packing.
template<bool Unit> __device__ __forceinline__ u bf(B x,float s){
   const float y=__half2float(__ushort_as_half(unsigned(x)<<8));
   unsigned bits=__float_as_uint(Unit?y:y*s);
   if constexpr(!Unit)bits+=0x7fffu+((bits>>16)&1u);
   return bits>>16;
}
template<bool Unit> __device__ __forceinline__ uint2 conv(u v,float scale){
    return make_uint2(bf<Unit>(B(v),scale)|(bf<Unit>(B(v>>8),scale)<<16),
                      bf<Unit>(B(v>>16),scale)|(bf<Unit>(B(v>>24),scale)<<16));
}
__device__ __forceinline__ u join(u a,u b,u c,u d,int r){
    const u sh=0x04000400u + u(r)*0x01010101u;
    u xy=__builtin_amdgcn_perm(b,a,sh),zw=__builtin_amdgcn_perm(d,c,sh);
    return __builtin_amdgcn_perm(zw,xy,0x05040100u);
}
__device__ __forceinline__ u pick(u colors,u codes){
    return __builtin_amdgcn_perm(colors,colors,codes&0x03030303u);
}
__device__ __forceinline__ u key(u k,uint4 palette,int t){
    u q=k>>(2*t);
    return ((palette.x>>(8*(q&3)))&255)
          |((palette.y>>(8*((q>>8)&3))&255)<<8)
          |((palette.z>>(8*((q>>16)&3))&255)<<16)
          |((palette.w>>(8*((q>>24)&3))&255)<<24);
}
template<int W,bool Unit,int Profile>
__global__ __launch_bounds__(W*64) void gather(
    const B* __restrict__ k,const B* __restrict__ v,
    const B* __restrict__ kc,const B* __restrict__ vc,
    const int* __restrict__ valid_page,const int* __restrict__ table,
    const int* rid,const int* lens,const int* idx,int* counts,int* cu,
    uint2* __restrict__ ko,uint2* __restrict__ vo,int stride,int rows,float ks,float vs){
  const int t=threadIdx.x, lane=t&63, col=lane*4, head=blockIdx.y;
  const int g=(int(blockIdx.x)-1)*W+(t>>6),base=g*4;
  constexpr int count=2051;
  // A separate workgroup handles valid length, in parallel with the reads.
  // Shape 1x2051 only. QSA selectors place invalid entries at the end.
  if(blockIdx.x==0){
    if(head)return;
    const int n=lens[0];
    __shared__ int sums[W];
    int block=0;
    #pragma unroll
    for(int k0=0;k0<2051;k0+=64*W){
       int i=k0+t;
       const int tok=i<2051?idx[i]:-1;
       block+=__popcll(__ballot(tok>=0&&tok<n));
    }
    if(!lane)sums[t>>6]=block;
    __syncthreads();
    if(!t){
       int result=0;
       #pragma unroll
       for(int r=0;r<W;r++)result+=sums[r];
       *counts=result;cu[0]=0;cu[1]=result;
    }
    return;
  }
  if(base>=count||base>=2051)return;
  const int n=lens[0], req=rid[0];
  const int* page_index=table+int64_t(req)*stride;
  int slot[4];
  #pragma unroll
  for(int i=0;i<4;i++){
     int tok=(base+i<count&&base+i<2051)?idx[base+i]:-1;
     slot[i]=(tok>=0&&tok<n&&tok<stride)?page_index[tok]:-1;
  }
  const bool aligned=slot[0]>=0&&!(slot[0]&3)&&slot[1]==slot[0]+1
      &&slot[2]==slot[0]+2&&slot[3]==slot[0]+3;
  const int p=slot[0]>>6,off=slot[0]&63;
  const int out=base*128+head*64+lane;
  if(aligned&&p<rows){
    const int is_compact=Profile?valid_page[p]:-1;
    int side=head==0?is_compact:-1;
    if(side>=0&&side<rows){

      const B* a=k+int64_t(p)*32768;
      const B* b=v+int64_t(p)*32768;
      const int pair=off>>2;
      unsigned xk=0,xv=0;
      uint4 colors;
      const u* vt;
      uint4 v8;
      if constexpr(Profile==4||Profile==5)b=a;
      constexpr int kstep=Profile==5?512:256;
      constexpr int vstart=Profile==5?256:(Profile==4?5120:0);
      constexpr int cstart=Profile==5?8192:4096;
      constexpr int vst=(Profile==4||Profile==5)?9216:4096;
      if constexpr(Profile!=2&&Profile!=3){
        xk=*reinterpret_cast<const u*>(a+pair*kstep+col);
        colors=reinterpret_cast<const uint4*>(a+cstart)[lane];
      }
      if constexpr(Profile==2){
        v8=*reinterpret_cast<const uint4*>(b+pair*1024+col*4);
      }else{
        xv=*reinterpret_cast<const u*>(b+vstart+pair*kstep+col);
        vt=reinterpret_cast<const u*>(b+vst)+off;
      }
      #pragma unroll
      for(int i=0;i<4;i++){
         unsigned xx,yy;
         if constexpr(Profile==2||Profile==3)xx=*reinterpret_cast<const u*>(a+(off+i)*256+col);
         else xx=key(xk,colors,i);
         if constexpr(Profile==2)yy=join(v8.x,v8.y,v8.z,v8.w,i);
         else yy=pick(vt[i],xv>>(2*i));
         ko[out+i*128]=conv<Unit>(xx,ks);
         vo[out+i*128]=conv<Unit>(yy,vs);
      }
    }else{
      const int64_t a=(int64_t(p)*2+head)*16384;
      const B* keyptr=k+a+off*256+col;
      if constexpr(Profile==11||Profile==12){
        // One four-token request group. If history is compact, read a HCU-local
        // copy that belongs to the same request. The other physical head is immutable.
        if(head&&is_compact>=0&&is_compact<rows){
           const B* local=((off<32)?k:v)+int64_t(p)*32768+8192;
           uint4 y4;
           if constexpr(Profile==11)y4=*reinterpret_cast<const uint4*>(local+(off&31)*256+4*col);
           #pragma unroll
           for(int i=0;i<4;i++){
             u x=*reinterpret_cast<const u*>(keyptr+256*i);
             u y;
             if constexpr(Profile==11)y=join(y4.x,y4.y,y4.z,y4.w,i);
             else y=*reinterpret_cast<const u*>(local+((off&31)+i)*256+col);
             ko[out+i*128]=conv<Unit>(x,ks);
             vo[out+i*128]=conv<Unit>(y,vs);
           }
           return;
        }
      }
      const B* value=v+a+64*col+off;
      u y0=*reinterpret_cast<const u*>(value),y1=*reinterpret_cast<const u*>(value+64);
      u y2=*reinterpret_cast<const u*>(value+128),y3=*reinterpret_cast<const u*>(value+192);
      #pragma unroll
      for(int i=0;i<4;i++){
          u x=*reinterpret_cast<const u*>(keyptr+256*i);
          ko[out+i*128]=conv<Unit>(x,ks);
          vo[out+i*128]=conv<Unit>(join(y0,y1,y2,y3,i),vs);
      }
    }
    return;
  }
  // Real page allocations can split a group. Preserve the original order,
  // including the final one to three tokens and non-contiguous page maps.
  #pragma unroll 1
  for(int i=0;i<4;i++){
    int pp=slot[i]>>6, j=slot[i]&63;
    if(slot[i]<0||pp>=rows)continue;
    int side=(Profile&&head==0)?valid_page[pp]:-1;
    u x=0,y=0;
    if(side>=0&&side<rows){

      const B* a=k+int64_t(pp)*32768;
      const B* b=v+int64_t(pp)*32768;
      if constexpr(Profile==4||Profile==5)b=a;
      constexpr int kstep=Profile==5?512:256;
      constexpr int vstart=Profile==5?256:(Profile==4?5120:0);
      constexpr int cstart=Profile==5?8192:4096;
      constexpr int vst=(Profile==4||Profile==5)?9216:4096;
      if constexpr(Profile==2||Profile==3)x=*reinterpret_cast<const u*>(a+j*256+col);
      else{
        const u qk=*reinterpret_cast<const u*>(a+(j>>2)*kstep+col);
        x=key(qk,reinterpret_cast<const uint4*>(a+cstart)[lane],j&3);
      }
      if constexpr(Profile==2){
         const uint4 z=*reinterpret_cast<const uint4*>(b+(j>>2)*1024+col*4);
         y=join(z.x,z.y,z.z,z.w,j&3);
      }else{
         const u qv=*reinterpret_cast<const u*>(b+vstart+(j>>2)*kstep+col);
         y=pick(reinterpret_cast<const u*>(b+vst)[j],qv>>(2*(j&3)));
      }
    }else{
      const int64_t a=(int64_t(pp)*2+head)*16384;
      x=*reinterpret_cast<const u*>(k+a+j*256+col);
      #pragma unroll
      for(int h=0;h<4;++h)y|=u(v[a+(col+h)*64+j])<<(8*h);
    }
    ko[out+i*128]=conv<Unit>(x,ks);
    vo[out+i*128]=conv<Unit>(y,vs);
  }
}
}
extern "C" int read93(
 const uint8_t* k,const uint8_t* v,const uint8_t* sk,const uint8_t* sv,const int* valid_page,
 const int* table,const int* rid,const int* lens,const int* idx,int* counts,int* cu,uint2* ko,uint2* vo,
 int stride,int rows,float ks,float vs,int waves,int compact,hipStream_t stream){
    if(!k||!v||!cu||!table||!rid||!lens||!idx||!counts||!ko||!vo||stride<1||rows<1)return -1;
    if(compact&&(!valid_page||!sk||!sv))return -2;
    const bool unit=(ks==1.f&&vs==1.f);
#define RUN(W,U,C) gather93::gather<W,U,C><<<dim3(1+(513+W-1)/W,2),W*64,0,stream>>>(k,v,sk,sv,valid_page,table,rid,lens,idx,counts,cu,ko,vo,stride,rows,ks,vs)

#define CHOOSE(W,C) do{if(unit){RUN(W,true,C);}else{RUN(W,false,C);}}while(0)
#define GO(W) if(compact==11){CHOOSE(W,11);} else if(compact==12){CHOOSE(W,12);} else return -4;
    if(waves==4){GO(4)}
    else if(waves==2){GO(2)}
    else if(waves==8){GO(8)}
    else return -3;
    return int(hipGetLastError());
}

namespace spare93 {
using u=unsigned;using byte=unsigned char;
template<int Kind>
__global__ __launch_bounds__(256) void copy93(const int64_t* bases,const int* valid_page){
    const int p=blockIdx.x,layer=blockIdx.y;
    if(valid_page[p]<0)return;
    byte* K=reinterpret_cast<byte*>(bases[2*layer])+int64_t(p)*32768;
    byte* V=reinterpret_cast<byte*>(bases[2*layer+1])+int64_t(p)*32768;
    const u* src=reinterpret_cast<const u*>(V+16384);
    __shared__ u cache[256*17];
    int t=threadIdx.x;
    // One source element is four neighboring FP8 tokens of one channel.
    #pragma unroll
    for(int r=0;r<16;r++){
       int j=t+256*r;
       cache[j+j/16]=src[j];
    }
    __syncthreads();
    if constexpr(Kind==11){
        #pragma unroll
        for(int g=0;g<16;g++){
           u* dst=reinterpret_cast<u*>((g<8?K:V)+8192);
           dst[(g&7)*256+t]=cache[t*17+g];
        }
    }else{
        #pragma unroll
        for(int j=0;j<16;j++){
           int g=j*4+(t>>6),c=t&63;
           u* dst=reinterpret_cast<u*>((g<32?K:V)+8192);
           u v=0;
           #pragma unroll
           for(int l=0;l<4;l++)v|=u((cache[(c*4+l)*17+(g>>2)]>>((g&3)*8))&255u)<<(8*l);
           dst[(g&31)*64+c]=v;
        }
    }
}
}
extern "C" int build93(const int64_t* bases,const int* valid_page,int count,int fmt,hipStream_t stream){
    if(!bases||!valid_page||count<2048||count>1048576)return -1;
    if(fmt==11)spare93::copy93<11><<<dim3(count,12),256,0,stream>>>(bases,valid_page);
    else if(fmt==12)spare93::copy93<12><<<dim3(count,12),256,0,stream>>>(bases,valid_page);
    else return -2;
    return int(hipGetLastError());
}
