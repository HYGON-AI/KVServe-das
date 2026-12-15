#include <hip/hip_runtime.h>
#include <stdint.h>
namespace km32 {
using U=uint32_t;
using B=uint8_t;
// Four blocks (4x4 KiB) per 64-token, 256-channel page. The offset in
// each of the 24 addresses already identifies the target head.
__global__ __launch_bounds__(256) void adjust(const int64_t* bases,const int64_t* rows,
                                               const B* tables,int row_count) {
    const int b=blockIdx.x/4;
    const int part=b%24;
    const int page=b/24;
    const int t=threadIdx.x;
    if (page>=row_count)return;
    const int64_t row=rows[page];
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
extern "C" int diag32(const int64_t* bases,const int64_t* rows,const uint8_t* tables,int count,hipStream_t stream){
    if(!bases||!rows||!tables||count<=0||count>256)return -1;
    km32::adjust<<<96*count,256,0,stream>>>(bases,rows,tables,count);
    return int(hipGetLastError());
}
