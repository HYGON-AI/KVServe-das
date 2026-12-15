#include <hip/hip_runtime.h>
#include <stdint.h>
// Verification only. Expand with scalar inverse indexing independent of read86,
// in-place, after the final ACK and before comparing the original destinations.
namespace check89 {
using B=unsigned char;
__global__ __launch_bounds__(256) void expand(const int64_t* bases,const int* mask){
   int p=blockIdx.x, j=blockIdx.y,d=threadIdx.x;
   if(mask[p]<0)return;
   bool v=(j&1);
   B* slot=reinterpret_cast<B*>(bases[j])+int64_t(p)*32768;
   alignas(16) __shared__ B codes[5120];
   reinterpret_cast<uint4*>(codes)[d]=reinterpret_cast<const uint4*>(slot)[d];
   if(!v||d<64)reinterpret_cast<unsigned*>(codes+4096)[d]=reinterpret_cast<const unsigned*>(slot+4096)[d];
   __syncthreads();
   #pragma unroll 4
   for(int group=0;group<16;++group){
      B q=codes[group*256+d];
      #pragma unroll
      for(int r=0;r<4;r++){
          int tok=group*4+r;
          unsigned idx=4u*(v?tok:d)+((q>>(2*r))&3u);
          slot[v?d*64+tok:tok*256+d]=codes[4096+idx];
      }
   }
}
}
extern "C" int check89_expand(const int64_t* bases,const int* mask,int cap,hipStream_t stream){
    if(!bases||!mask||cap<2048||cap>1<<20)return -1;
    check89::expand<<<dim3(cap,24),256,0,stream>>>(bases,mask);
    return int(hipGetLastError());
}
