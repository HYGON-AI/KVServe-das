#include <hip/hip_runtime.h>
#include <stdint.h>
namespace r39 {
using U=uint32_t;
using B=uint8_t;
// Four blocks (4x4 KiB) per 64-token, 256-channel page. The offset in
// each of the 24 addresses already identifies the target head.
__global__ void collect(const int64_t* pairs,int64_t* rows,int n) {
    if(threadIdx.x<n)rows[threadIdx.x]=pairs[2*threadIdx.x+1];
}
template<bool Direct>
__global__ __launch_bounds__(256) void adjust(const int64_t* bases,const int64_t* rows,
                                               const B* tables,int row_count) {
    const int b=blockIdx.x/4;
    const int part=b%24;
    const int page=b/24;
    const int t=threadIdx.x;
    if (page>=row_count)return;
    const int64_t row=rows[Direct ? page*2+1 : page];
    auto page_ptr=reinterpret_cast<uint4*>(bases[part]+row*32768);
    uint4* addr=page_ptr+(blockIdx.x%4)*256+t;
    uint4 val=*addr;
    __shared__ U tab[256];
    tab[t]=tables[part*256+t];
    __syncthreads();
    auto pack=[&](U v){
        return tab[v&255U]|(tab[(v>>8)&255U]<<8)|(tab[(v>>16)&255U]<<16)|(tab[v>>24]<<24);
    };
    *addr=make_uint4(pack(val.x),pack(val.y),pack(val.z),pack(val.w));
}
}
extern "C" int remap39(const int64_t* bases,const int64_t* pairs,int64_t* scratch,const uint8_t* tables,int count,hipStream_t stream){
    if(!bases||!pairs||!tables||count<=0||count>256)return -1;
    if(scratch) {
        r39::collect<<<1,256,0,stream>>>(pairs,scratch,count);
        if(hipGetLastError()!=hipSuccess)return -2;
        r39::adjust<false><<<96*count,256,0,stream>>>(bases,scratch,tables,count);
    } else r39::adjust<true><<<96*count,256,0,stream>>>(bases,pairs,tables,count);
    return int(hipGetLastError());
}
