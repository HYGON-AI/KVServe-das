// Single scan on the restore stream. The same set is consumed for all
// twelve V1 mirrors, or for a lossless conversion back to ordinary pages.
#include <hip/hip_runtime.h>
#include <stdint.h>
namespace short105 {
using u=uint32_t;
using B=uint8_t;
__global__ __launch_bounds__(256) void active(const int* valid,int rows,int* live){
    int p=int(blockIdx.x)*256+threadIdx.x;
    const int l=threadIdx.x&63;
    bool yes=p<rows&&valid[p]>=0;
    unsigned long long ballot=__ballot(yes);
    if(!ballot)return;
    int start=l==0?atomicAdd(live,__popcll(ballot)):0;
    start=__shfl(start,0,64);
    if(yes)live[1+start+__popcll(ballot&((1ull<<l)-1))]=p;
}
template<int fmt> __global__ __launch_bounds__(256)
void copy_v(const int64_t* bases,const int* ids,int want){
    if(*ids!=want)return;
    int p=ids[1+blockIdx.x],j=blockIdx.y;
    B* k=reinterpret_cast<B*>(bases[2*j])+int64_t(p)*32768;
    B* v=reinterpret_cast<B*>(bases[2*j+1])+int64_t(p)*32768;
    const u* src=reinterpret_cast<const u*>(v+16384);
    __shared__ u tile[256*17];
    int t=threadIdx.x;
    if constexpr(fmt==1){
        #pragma unroll
        for(int i=0;i<16;i++){
            int a=t+i*256;
            tile[a+(a>>4)]=src[a];
        }
    }else{
        #pragma unroll
        for(int i=0;i<4;i++){
            int a=t+i*256,b=4*a+(a>>2);
            uint4 x=reinterpret_cast<const uint4*>(src)[a];
            tile[b]=x.x;tile[b+1]=x.y;tile[b+2]=x.z;tile[b+3]=x.w;
        }
    }
    __syncthreads();
    #pragma unroll
    for(int g=0;g<16;g++){
        u* dst=reinterpret_cast<u*>((g<8?k:v)+8192);
        dst[(g&7)*256+t]=tile[t*17+g];
    }
}
template<int fmt> __global__ __launch_bounds__(256)
void restore(const int64_t* bases,const int* ids,int active){
    if(*ids!=active)return;
    int p=ids[1+blockIdx.x],j=blockIdx.y,t=threadIdx.x;
    B* slot=reinterpret_cast<B*>(bases[j])+int64_t(p)*32768;
    alignas(16) __shared__ B code[5120];
    reinterpret_cast<uint4*>(code)[t]=reinterpret_cast<const uint4*>(slot)[t];
    if(!(j&1)||t<64)reinterpret_cast<u*>(code+4096)[t]=reinterpret_cast<const u*>(slot+4096)[t];
    __syncthreads();
    if(!(j&1)){
        const u color=reinterpret_cast<u*>(code+4096)[t];
        #pragma unroll 4
        for(int g=0;g<16;g++){
            const u x=code[g*256+t];
            #pragma unroll
            for(int i=0;i<4;i++)slot[(g*4+i)*256+t]=B(color>>(8*((x>>(2*i))&3)));
        }
    }else{
        #pragma unroll 4
        for(int i=0;i<16;i++){
            // Align adjacent lanes to adjacent 32-bit stores on the V page.
            int channel=(t>>4)+16*i, g=t&15;
            u x=code[g*256+channel];
            u out=0;
            #pragma unroll
            for(int r=0;r<4;r++){
                int idx=(g*4+r)*4+((x>>(2*r))&3u);
                out|=u(code[4096+idx])<<(8*r);
            }
            reinterpret_cast<u*>(slot)[channel*16+g]=out;
        }
    }
}
}
extern "C" int active105(const int64_t* bases,const int* valid,int rows,int* list,int n,int mode,hipStream_t stream){
    if(!bases||!list||!valid||rows<2048||rows>1048576||n!=2044||n>rows||mode<1||mode>3)return -1;
    auto e=hipMemsetAsync(list,0,sizeof(int),stream);
    if(e!=hipSuccess)return int(e);
    short105::active<<<(rows+255)/256,256,0,stream>>>(valid,rows,list);
    if((e=hipGetLastError())!=hipSuccess)return int(e);
    if(mode==1)short105::copy_v<1><<<dim3(n,12),256,0,stream>>>(bases,list,n);
    if(mode==2)short105::copy_v<2><<<dim3(n,12),256,0,stream>>>(bases,list,n);
    if(mode==3)short105::restore<3><<<dim3(n,24),256,0,stream>>>(bases,list,n);
    return int(hipGetLastError());
}
