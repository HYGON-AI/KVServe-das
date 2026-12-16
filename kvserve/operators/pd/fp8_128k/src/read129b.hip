// Modified by Hygon Information Technology Co., Ltd., 2026.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
namespace lane129 {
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

using h4=short __attribute__((ext_vector_type(4)));
using vec4=float __attribute__((ext_vector_type(4)));
__device__ __forceinline__ u scale_byte(u x){
    float val=__uint_as_float(x<<16);
    u bits=__float_as_uint(val*(0.0625f*1.4426950408f));
    return (bits+0x7fffu+((bits>>16)&1))>>16;
}
__device__ __forceinline__ u qs(u x){return scale_byte(x)|(scale_byte(x>>16)<<16);}
template<int Storage,bool Unit>
__device__ __forceinline__ void scatter_v(uint2* dest, int head, int row,int lane,u x,float scale){
    // Adjacent query channels in a single output CTA read a 32 x 32 tile.
    // Value identity is preserved for all E5M2 bytes. No quantization stage.
    int slice=lane>>3;
    int pos=((head*8+slice)*2080+row)*8+(lane&7);
    if constexpr(Storage==1)reinterpret_cast<u*>(dest)[pos]=x;
    else if constexpr(Storage==2)dest[pos]=conv<Unit>(x,scale);
    else dest[(row*2+head)*64+lane]=conv<Unit>(x,scale);
    return;
}
template<bool Unit,int Profile,int Storage>
__device__ __forceinline__ void produce(const B* k,const B* v,const int* order,const int* bound,const int* valid_page,const int* table,
    const int* rid,const int* lens,const int* idx,uint2* tile,uint2* vo,int stride,int rows,float ks,float vs,
    int wave,int base,int head,int lane){
  const int col=4*lane;
  constexpr int count=2051;
  const int n=lens[0], req=rid[0];
  const int* page_index=table+int64_t(req)*stride;
  int slot[4];
  int logical[4];
  #pragma unroll
  for(int i=0;i<4;i++)
      logical[i]=(base+i<count)?idx[base+i]:-1;
  int p0=logical[0], mapped=-1;
  if(Profile && p0>=0 && !(p0&3) && p0<2044*64 && n>=131072 &&
        logical[1]==p0+1 && logical[2]==p0+2 && logical[3]==p0+3 &&
        bound[0]==req){
       mapped=order[p0>>6];
  }
  bool verified=mapped>0 && mapped<rows;
  if(verified){
       int start=(mapped<<6)+(p0&63);
       #pragma unroll
       for(int i=0;i<4;i++)slot[i]=start+i;
  }else{
       #pragma unroll
       for(int i=0;i<4;i++){
          int tok=logical[i];
          slot[i]=(tok>=0&&tok<n&&tok<stride)?page_index[tok]:-1;
       }
  }
  const bool aligned=slot[0]>=0&&!(slot[0]&3)&&slot[1]==slot[0]+1
      &&slot[2]==slot[0]+2&&slot[3]==slot[0]+3;
  const int p=slot[0]>>6,off=slot[0]&63;
  const int out=base*128+head*64+lane;
  if(aligned&&p<rows){
    const int is_compact=Profile?(verified?0:valid_page[p]):-1;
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
         tile[(wave*4+i)*64+(lane^(((wave*4+i)&15)<<2))]=conv<Unit>(xx,ks);
         scatter_v<Storage,Unit>(vo,head,base+i,lane,yy,vs);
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
             tile[(wave*4+i)*64+(lane^(((wave*4+i)&15)<<2))]=conv<Unit>(x,ks);
             scatter_v<Storage,Unit>(vo,head,base+i,lane,y,vs);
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
          tile[(wave*4+i)*64+(lane^(((wave*4+i)&15)<<2))]=conv<Unit>(x,ks);
          scatter_v<Storage,Unit>(vo,head,base+i,lane,join(y0,y1,y2,y3,i),vs);
      }
    }
    return;
  }
  // Real page allocations can split a group. Preserve the original order,
  // including the final one to three tokens and non-contiguous page maps.
  #pragma unroll 1
  for(int i=0;i<4;i++){
    int pp=slot[i]>>6, j=slot[i]&63;
    if(slot[i]<0||pp>=rows){
        tile[(wave*4+i)*64+(lane^(((wave*4+i)&15)<<2))]=make_uint2(0u,0u);continue;
    }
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
    tile[(wave*4+i)*64+(lane^(((wave*4+i)&15)<<2))]=conv<Unit>(x,ks);
    scatter_v<Storage,Unit>(vo,head,base+i,lane,y,vs);
  }
}
template<int W,bool Unit,int Prof,int Storage>
__global__ __launch_bounds__(W*64) void load_k(const B* k,const B* v,const int* order,const int* bound,const int* valid_page,const int* table,
    const int* rid,const int* lens,const int* idx,int* counts,int* cu,const uint2* queries,
    float* scores,float* local,uint2* vo,int stride,int rows,float ks,float vs){
    const int t=threadIdx.x, g=t>>6, lane=t&63, head=blockIdx.y, b=int(blockIdx.x)-1;
    if(b<0){
        if(head)return;
        __shared__ int sum[W];
        int c=0,n=lens[0];
        #pragma unroll
        for(int i=0;i<2051;i+=W*64){
            int tok=i+t<2051?idx[i+t]:-1;
            c+=__popcll(__ballot(tok>=0&&tok<n));
        }
        if(!lane)sum[g]=c;
        __syncthreads();
        if(!t){
            int total=0;
            #pragma unroll
            for(int j=0;j<W;j++)total+=sum[j];
            *counts=total;cu[0]=0;cu[1]=total;
        }
        return;
    }
    __shared__ uint2 tile[32*64];
    __shared__ float top[32];
    // Each wave decodes one group of four, in the original QSA order.
    #pragma unroll 1
    for(int r=g;r<8;r+=W)
        produce<Unit,Prof,Storage>(k,v,order,bound,valid_page,table,rid,lens,idx,tile,vo,stride,rows,ks,vs,r,b*32+4*r,head,lane);
    __syncthreads();
    const int tid=lane&15,h=lane>>4, group=head*65+b;
    if(g<2){
        vec4 accum={};
        // _score_and_max's 16x16x16 BF16 tile on gfx936, increasing K.
        // One wave owns 16 keys and 12 queries. Four query lanes are padding.
        #pragma unroll 4
        for(int i=0;i<16;i++){
            const int word=h+i*4;
            uint2 a=tid<12?queries[(head*12+tid)*64+word]:make_uint2(0u,0u);
            uint2 m=tile[(g*16+tid)*64+(word^(tid<<2))];
            a=make_uint2(qs(a.x),qs(a.y));
            accum=__builtin_hcu_mmac_f32_16x16x16bf16(__builtin_bit_cast(h4,a),__builtin_bit_cast(h4,m),accum);
        }
        float vmax=-__builtin_inff();
        #pragma unroll
        for(int j=0;j<4;j++){
            int pos=g*16+h+4*j, ix=b*32+pos;
            int token=ix<2051?idx[ix]:-1;
            float s=token>=0&&token<lens[0]?accum[j]:-__builtin_inff();
            scores[group*512+tid*32+pos]=s;
            vmax=fmaxf(vmax,s);
        }
        vmax=fmaxf(vmax,__shfl_xor(vmax,16,64));
        vmax=fmaxf(vmax,__shfl_xor(vmax,32,64));
        if(h==0)top[g*16+tid]=vmax;
    }
    __syncthreads();
    if(t<16)local[group*16+t]=fmaxf(top[t],top[t+16]);
}
}
extern "C" int read129(
  const uint8_t* k,const uint8_t* v,const int* order,const int* bound,const int* valid_page,const int* table,
  const int* rid,const int* lens,const int* idx,int* counts,int* cu,const uint2* queries,
  float* scores,float* local,uint2* vo,int stride,int rows,float ks,float vs,int waves,int format,int storage,hipStream_t stream){
  if(!order||!bound||!k||!v||!valid_page||!table||!rid||!idx||!lens||!counts||!cu||!queries||!scores||!local||!vo||stride<1||rows<1)return -1;
  if(ks!=1.f||vs!=1.f||stride<132096||rows<2064)return -2;
#define RUN(W,C,T) lane129::load_k<W,true,C,T><<<dim3(66,2),64*W,0,stream>>>(k,v,order,bound,valid_page,table,rid,lens,idx,counts,cu,queries,scores,local,vo,stride,rows,ks,vs)
#define DO(W,C) if(storage==0){RUN(W,C,0);}else if(storage==1){RUN(W,C,1);}else if(storage==2){RUN(W,C,2);}else return -3
#define GO(W) if(format==11){DO(W,11);}else if(format==0){DO(W,0);}else return -4
  if(waves==8){GO(8);}
  else if(waves==4){GO(4);}
  else return -5;
  return int(hipGetLastError());
}
