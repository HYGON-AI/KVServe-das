#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>
// Common model path only. Bypass one small activation quantization launch for the M=8 down projection.
// The original and fused implementations keep W8A8 weights and channel scales unchanged.
namespace g46 {
using u16=uint16_t;
__device__ __forceinline__ float dec(unsigned x){return __uint_as_float((x&65535u)<<16);}
__device__ __forceinline__ u16 bf(float x){
 unsigned v=__float_as_uint(x);
 return (v+0x7fffu+((v>>16)&1u))>>16;
}
__device__ __forceinline__ int dot(int4 w,int4 x,int v){
 v=__builtin_amdgcn_sdot4(w.x,x.x,v,false);
 v=__builtin_amdgcn_sdot4(w.y,x.y,v,false);
 v=__builtin_amdgcn_sdot4(w.z,x.z,v,false);
 return __builtin_amdgcn_sdot4(w.w,x.w,v,false);
}
template<int T,int W,bool Observe>
__global__ __launch_bounds__(T) void run(const uint2* __restrict__ x,const int4* __restrict__ w,
                                         const float* ws,u16* y,int* qo,float* so,int mode){
 const int id=blockIdx.x*T+threadIdx.x;
 const int warp=id/64,lane=id%64,r=id/(2560*W),c=(id/W)%2560;
 const int j=lane%W;
 const uint2 raw=lane<20?x[r*20+lane]:make_uint2(0,0);
 unsigned a=raw.x&0x7fff7fffu,b=raw.y&0x7fff7fffu;
 unsigned u=max(max(a&32767u,a>>16),max(b&32767u,b>>16));
 #pragma unroll
 for(int s=16;s;s>>=1)u=max(u,__shfl_xor(u,s,32));
 u=__shfl(u,0,64);
 const float v=fmaxf(dec(u),1.e-10f);
 float scale=(mode&1)?v*(1.f/127.f):v/127.f;
 float inv=(mode&4)?__builtin_amdgcn_rcpf(v)*127.f:(mode&2)?(1.f/v)*127.f:127.f/v;
 int bits=0;
 if(lane<20){
    const float d[4]={dec(raw.x),dec(raw.x>>16),dec(raw.y),dec(raw.y>>16)};
    unsigned temp=0;
    #pragma unroll
    for(int s=0;s<4;s++)temp|=(unsigned(int(nearbyintf(d[s]*inv)))&255u)<<(s*8);
    bits=int(temp);
 }
 if constexpr (Observe){
    if((warp%(2560*W/64))==0){
        if(lane<20)qo[r*20+lane]=bits;
        if(!lane)so[r]=scale;
    }
 }
 int result=0;
 #pragma unroll
 for(int g=0;g<(5+W-1)/W;++g){
    int iv=g*W+j;
    int4 ww=iv<5?w[c*5+iv]:make_int4(0,0,0,0);
    int4 q={__shfl(bits,iv*4,64),__shfl(bits,iv*4+1,64),
            __shfl(bits,iv*4+2,64),__shfl(bits,iv*4+3,64)};
    result=dot(ww,q,result);
 }
 #pragma unroll
 for(int i=W/2;i;i>>=1)result+=__shfl_xor(result,i,W);
 if(!j)y[r*2560+c]=bf(float(result)*(scale*ws[c]));
}
}
extern "C" int proj46_run(const uint2* x,const int4* w,const float* ws,uint16_t* y,int* inspect,float* scales,int tune,int mode,hipStream_t stream){
 if(!x||!w||!ws||!y||mode<0||mode>5||(inspect&&!scales))return -1;
 if((uintptr_t(x)&7)||(uintptr_t(w)&15))return -2;
 #define R46(T,W,O) g46::run<T,W,O><<<8*2560*W/T,T,0,stream>>>(x,w,ws,y,inspect,scales,mode)
 if(inspect){R46(128,1,true);}
 else switch(tune){
  case 0:{R46(64,1,false);}break;
  case 1:{R46(128,1,false);}break;
  case 2:{R46(256,1,false);}break;
  case 3:{R46(128,2,false);}break;
  case 4:{R46(256,2,false);}break;
  case 5:{R46(128,4,false);}break;
  case 6:{R46(256,4,false);}break;
  case 7:{R46(128,8,false);}break;
  case 8:{R46(256,8,false);}break;
  default:return -3;
 }
 return int(hipGetLastError());
}
