#include <hip/hip_runtime.h>
#include <cstdint>
// Model Decode only. Shape-specialized dense INT8 projections measured by W8_LIVE41.
namespace g44 {
using u16=uint16_t;
__device__ __forceinline__ int dot(int4 a,int4 b,int q){
 q=__builtin_amdgcn_sdot4(a.x,b.x,q,false);
 q=__builtin_amdgcn_sdot4(a.y,b.y,q,false);
 q=__builtin_amdgcn_sdot4(a.z,b.z,q,false);
 return __builtin_amdgcn_sdot4(a.w,b.w,q,false);
}
__device__ __forceinline__ u16 bf(float f) {
 unsigned v=__float_as_uint(f);
 return u16((v+0x7fffu+((v>>16)&1u))>>16);
}
template<int N,int K,int W,int B,int T>
__global__ __launch_bounds__(T) void run(const int4* __restrict__ X,const int4* __restrict__ A,
                                         const float* xs,const float* as,u16* __restrict__ y,int mode){
 constexpr int cols=K/16;
 unsigned t=blockIdx.x*T+threadIdx.x;
 unsigned lane=t%W, row=(t/W)%N, b=t/(W*N)*B;
 int sums[B]={};
 #pragma unroll
 for(int z=0;z<(cols+W-1)/W;++z){
    int k=z*W+lane;
    if(k<cols){
        int4 a=A[row*cols+k];
        #pragma unroll
        for(int i=0;i<B;++i)sums[i]=dot(X[(b+i)*cols+k],a,sums[i]);
    }
 }
 #pragma unroll
 for(int s=W/2;s>0;s>>=1){
    #pragma unroll
    for(int i=0;i<B;++i)sums[i]+=__shfl_xor(sums[i],s,W);
 }
 if(lane==0){
    float sa=as[row];
    #pragma unroll
    for(int i=0;i<B;++i){
        float x=xs[b+i],d=float(sums[i]);
        float r=mode==0?(x*d)*sa:mode==1?(d*sa)*x:d*(x*sa);
        y[(b+i)*N+row]=bf(r);
    }
 }
}
}
extern "C" int proj44_run(const int4* x,const int4* w,const float *xs,const float *ws,uint16_t *y,int n,int k,int tune,int mode,hipStream_t stream){
 if(!x||!w||!xs||!ws||!y||mode<0||mode>2||tune<0||tune>8)return -1;
 if((uintptr_t(x)|uintptr_t(w))&15u)return -2;
 #define G44(N,K,W,B,T) static_assert((N*W*(8/B))%T==0); g44::run<N,K,W,B,T><<<N*W*(8/B)/T,T,0,stream>>>(x,w,xs,ws,y,mode)
 if(n==160 && k==2560) {
    switch(tune) {
     case 0:{G44(160,2560,64,1,64);} break;
     case 1:{G44(160,2560,64,1,128);} break;
     case 2:{G44(160,2560,32,1,128);} break;
     case 3:{G44(160,2560,32,2,64);} break;
     case 4:{G44(160,2560,64,2,128);} break;
     case 5:{G44(160,2560,32,4,64);} break;
     case 6:{G44(160,2560,64,4,64);} break;
     case 7:{G44(160,2560,64,8,64);} break;
     case 8:{G44(160,2560,16,1,64);} break;
    }
 } else if(n==2560 && k==80) {
    switch(tune) {
     case 0:{G44(2560,80,8,1,128);} break;
     case 1:{G44(2560,80,4,1,128);} break;
     case 2:{G44(2560,80,2,1,128);} break;
     case 3:{G44(2560,80,1,1,128);} break;
     case 4:{G44(2560,80,8,2,128);} break;
     case 5:{G44(2560,80,4,2,128);} break;
     case 6:{G44(2560,80,8,4,128);} break;
     case 7:{G44(2560,80,4,4,128);} break;
     case 8:{G44(2560,80,8,8,128);} break;
    }
 } else return -3;
 return int(hipGetLastError());
}
