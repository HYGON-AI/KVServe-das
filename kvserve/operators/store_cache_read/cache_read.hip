// Read a TP-local FP8 page into the native packed NHD buffers used by QSA.
// No arithmetic on cache values. The byte layout used here is specific to
// one local KV head, page=64, head_dim=256, K[P,1,T,D] and V[P,1,D,T].
#include <hip/hip_runtime.h>
#include <stdint.h>
using U=unsigned;
using B=unsigned char;
template<class Rid, class Idx>
__global__ void read_pages(const B* __restrict__ k,const B* __restrict__ v,
      const Idx* __restrict__ table, const Rid* __restrict__ rid,
      B* __restrict__ ko,B* __restrict__ vo,int* lens,int64_t* cumulative,
      int length,int64_t stride,int rows,int pages) {
    const unsigned batch=blockIdx.y, part=blockIdx.x&3u;
    const int off=(blockIdx.x/4)*64, tid=threadIdx.x, a=tid>>2, b=tid&3;
    __shared__ int slots[64];
    __shared__ int scattered;
    __shared__ U tile[16][65];
    if(tid==0) {
        scattered=0;
        if(blockIdx.x==0) {
            lens[batch]=length;
            cumulative[batch+1]=int64_t(batch+1)*length;
            if(batch==0)cumulative[0]=0;
        }
    }
    if(tid<64) {
        int64_t r=rid[batch];
        if(r<0 || r>=rows)__builtin_trap();
        int64_t loc=off+tid<length ? table[r*stride+off+tid] : 0;
        if(loc<0 || loc>=int64_t(pages)*64)__builtin_trap();
        slots[tid]=int(loc);
    }
    __syncthreads();
    if(tid<64 && off+tid<length && (slots[0]%64!=0 || slots[tid]!=slots[0]+tid))
        atomicExch(&scattered,1);
    uint64_t base=uint64_t(batch)*length+off;
    const int col=part*64+b*16;
    if(off+a<length) {
        auto s=*reinterpret_cast<const uint4*>(k+uint64_t(slots[a])*256+col);
        *reinterpret_cast<uint4*>(ko+(base+a)*256+col)=s;
    }
    __syncthreads();
    if(scattered || off+64>length) {
        // Partial, shifted and discontinuous pages. Never access another
        // request's slot or its unwritten page tail.
        if(off+a<length) {
            uint64_t p=uint64_t(slots[a]/64)*16384+col*64+(slots[a]&63);
            #pragma unroll
            for(int i=0;i<4;i++){
                U packed=0;
                #pragma unroll
                for(int j=0;j<4;j++)packed|=U(v[p+(i*4+j)*64])<<(8*j);
                *reinterpret_cast<U*>(vo+(base+a)*256+col+4*i)=packed;
            }
        }
        return;
    }
    // Read a 64x64 byte tile of V with aligned 16-byte loads. Transpose
    // groups in LDS and emit four adjacent bytes per NHD store.
    uint64_t p=uint64_t(slots[0]/64)*16384+(part*64+a)*64+16*b;
    uint4 u=*reinterpret_cast<const uint4*>(v+p);
    tile[b*4+0][a]=u.x; tile[b*4+1][a]=u.y;
    tile[b*4+2][a]=u.z; tile[b*4+3][a]=u.w;
    __syncthreads();
    int i=tid>>4,j=(tid&15)*4;
    U x0=tile[i][j],x1=tile[i][j+1],x2=tile[i][j+2],x3=tile[i][j+3];
    #pragma unroll
    for(int n=0;n<4;n++){
        U shift=n*8;
        U pack=((x0>>shift)&255)|(((x1>>shift)&255)<<8)|(((x2>>shift)&255)<<16)|(((x3>>shift)&255)<<24);
        *reinterpret_cast<U*>(vo+(base+i*4+n)*256+part*64+j)=pack;
    }
}
extern "C" int kvserve_cache_nd(const B *k,const B *v,const void *table,
      const void *req,B *ko,B *vo,int *lens,int64_t *cu,int n,int length,
      int64_t stride,int rows,int pages,int rid_bytes,int idx_bytes,hipStream_t st) {
    if(!k||!v||!table||!req||!ko||!vo||!lens||!cu||n<=0||n>65535||
       length<=0||length>stride||length>16777216||rows<1||pages<1||pages>33554431)return -1;
    dim3 grid((length+63)/64*4,n);
#define RUN(R,I) hipLaunchKernelGGL((read_pages<R,I>),grid,dim3(256),0,st,k,v,(const I*)table,(const R*)req,ko,vo,lens,cu,length,stride,rows,pages)
    if(rid_bytes==8 && idx_bytes==4){RUN(int64_t,int);}
    else if(rid_bytes==4 && idx_bytes==4){RUN(int,int);}
    else if(rid_bytes==8 && idx_bytes==8){RUN(int64_t,int64_t);}
    else if(rid_bytes==4 && idx_bytes==8){RUN(int,int64_t);}
    else return -2;
    return int(hipGetLastError());
}
