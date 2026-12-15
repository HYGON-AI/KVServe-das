#include <hip/hip_runtime.h>
#include <cstdint>
#include <utility>
// Experimental model Decode-only operator, separate from the KVServe codecs.
// Quantization, weights, scale tensors and token counts stay fixed.
namespace proj28 {
using u16 = uint16_t;
__device__ __forceinline__ int dp4(int a,int b,int sum) {
 return __builtin_amdgcn_sdot4(a,b,sum,false);
}
__device__ __forceinline__ int run4(int4 a,int4 b,int sum){
 return dp4(a.w,b.w,dp4(a.z,b.z,dp4(a.y,b.y,dp4(a.x,b.x,sum))));
}
__device__ __forceinline__ u16 bf(float f) {
 unsigned v=__float_as_uint(f);
 return u16((v+0x7fffu+((v>>16)&1u))>>16);
}
template<int T,int W,int M>
__global__ __launch_bounds__(T) void proj(const int* __restrict__ x, const int* __restrict__ w,
 const float* sx, const float* sw, u16* dst){
 const int tid=threadIdx.x;
 const int lane=tid%W;
 const int row=(blockIdx.x*T+tid)/W;
 const int4* x4=reinterpret_cast<const int4*>(x);
 const int4* w4=reinterpret_cast<const int4*>(w+row*640);
 int v=0;
 #pragma unroll
 for(int j=0;j<160/W;j++)v=run4(x4[j*W+lane],w4[j*W+lane],v);
 if constexpr(W==64){
    int2 a=reinterpret_cast<const int2*>(x+512)[lane];
    int2 b=reinterpret_cast<const int2*>(w+row*640+512)[lane];
    v=dp4(a.y,b.y,dp4(a.x,b.x,v));
 }
 #pragma unroll
 for(int i=W/2;i>0;i>>=1)v+=__shfl_xor(v,i,W);
 if(lane==0){
    const float a=sx[0],b=sw[row];
    float r;
    if constexpr(M==0)r=(float(v)*a)*b;
    if constexpr(M==1)r=(float(v)*b)*a;
    if constexpr(M==2)r=float(v)*(a*b);
    dst[row]=bf(r);
 }
}
}
extern "C" int proj28_run(const int *x,const int *w,const float *xs,const float *ws,uint16_t *y,int n,int k,int tune,int mode,hipStream_t stream){
 if(!x||!w||!xs||!ws||!y||n<=0||n%16||k!=2560||mode<0||mode>2)return -1;
 if((uintptr_t(x)|uintptr_t(w))&15u)return -2;
 #define M28(t,wid,m) proj28::proj<t,wid,m><<<n*wid/t,t,0,stream>>>(x,w,xs,ws,y)
 #define C28(t,wid) if(mode==0){M28(t,wid,0);}else if(mode==1){M28(t,wid,1);}else{M28(t,wid,2);}
 switch(tune){
   case 0:{C28(64,64)}break;
   case 1:{C28(128,64)}break;
   case 2:{C28(256,64)}break;
   case 3:{C28(64,32)}break;
   case 4:{C28(128,32)}break;
   case 5:{C28(256,32)}break;
   case 6:{C28(64,16)}break;
   case 7:{C28(128,16)}break;
   case 8:{C28(256,16)}break;
   default:return -3;
 }
 return int(hipGetLastError());
}
