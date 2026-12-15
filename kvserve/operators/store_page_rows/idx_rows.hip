// Verify the physical 64-token runs and extract one row per page.
// The scheduler owns the input, per-request boundaries and slot list.
#include <hip/hip_runtime.h>
#include <stdint.h>
__global__ void check_pages(const int64_t* __restrict__ ids,
                             int64_t* __restrict__ out,
                             const int pages,const int64_t row_count) {
    const int slot=blockIdx.x*blockDim.x+threadIdx.x;
    const int page=slot>>6;
    if(page>=pages)return;
    const int lane=slot&63;
    const int64_t first=ids[slot-lane];
    const int64_t row=first>>6;
    if(first<0 || (first&63) || row>=row_count || ids[slot]!=first+lane)
        atomicExch(reinterpret_cast<unsigned long long*>(out),1ULL);
    if(!lane)out[1+page]=row;
}
extern "C" int kvserve_page_rows_i64(const int64_t* ids,int64_t* out,
        int pages,int64_t row_count,hipStream_t stream) {
    if(!ids || !out || pages<=0 || pages>33554431 || row_count<1)return -1;
    hipLaunchKernelGGL(check_pages,dim3((pages+3)/4),dim3(256),0,stream,ids,out,pages,row_count);
    return (int)hipGetLastError();
}
