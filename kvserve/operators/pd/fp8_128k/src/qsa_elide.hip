#include <hip/hip_runtime.h>
#include <stdint.h>
// Descriptors contain original packet length and source offset. Headers and LC
// payloads remain unchanged. Only the replicated QSA bytes are omitted on wire.
__global__ void copy_without_qsa(const uint8_t* src,uint8_t* dst,const int64_t* desc,
                               int count,int capacity,int inverse) {
 int p=blockIdx.y;if(p>=count)return;
 int n=desc[p*2],offset=desc[p*2+1];
 const uint8_t* s=src+offset;
 uint8_t* d=dst+(inverse?(int64_t)p*capacity:offset-(int64_t)p*12672);
 int metadata=int(s[24])|(int(s[25])<<8)|(int(s[26])<<16)|(int(s[27])<<24);
 int qsa_start=64+metadata+3072;
 int limit=inverse?n:n-12672;
 for(int x=blockIdx.x*1024+threadIdx.x;x<limit && x<(blockIdx.x+1)*1024;x+=blockDim.x) {
  if(inverse)d[x]=x<qsa_start?s[x]:x<qsa_start+12672?0:s[x-12672];
  else d[x]=s[x<qsa_start?x:x+12672];
 }
}
extern "C" int pd_copy_without_qsa(const void* src,void* dst,const void* desc,
 int count,int capacity,int max_bytes,int inverse,void* stream) {
 if(count<1||count>512||max_bytes<15864||max_bytes>capacity||inverse<0||inverse>1)return -1;
 copy_without_qsa<<<dim3((max_bytes+1023)/1024,count),256,0,(hipStream_t)stream>>>(
  (const uint8_t*)src,(uint8_t*)dst,(const int64_t*)desc,count,capacity,inverse);
 return int(hipGetLastError());
}

// Pack directly from fixed-stride native packets, avoiding compact -> strip ->
// copy-back. The length mailbox remains the original native packet length.
__global__ void qsa_offsets(const int* used,int64_t* offsets,int count) {
 if(threadIdx.x==0) {int64_t at=0;for(int p=0;p<count;p++){offsets[p]=at;at+=used[p]-12672;}}
}
__global__ void compact_without_qsa(const uint8_t* src,uint8_t* dst,const int* used,
                                  const int64_t* offsets,int count,int capacity) {
 int p=blockIdx.y;if(p>=count)return;
 const uint8_t* s=src+(int64_t)p*capacity;
 int qsa_start=64+(int(s[24])|(int(s[25])<<8)|(int(s[26])<<16)|(int(s[27])<<24))+3072;
 int limit=used[p]-12672;uint8_t* d=dst+offsets[p];
 for(int x=blockIdx.x*1024+threadIdx.x;x<limit && x<(blockIdx.x+1)*1024;x+=blockDim.x)
  d[x]=s[x<qsa_start?x:x+12672];
}
extern "C" int pd_bulk_compact_without_qsa(const void* src,void* dst,const void* used,
 void* offsets,int count,int capacity,void* stream) {
 if(count<1||count>512||capacity<15864)return -1;
 qsa_offsets<<<1,64,0,(hipStream_t)stream>>>((const int*)used,(int64_t*)offsets,count);
 compact_without_qsa<<<dim3((capacity+1023)/1024,count),256,0,(hipStream_t)stream>>>(
  (const uint8_t*)src,(uint8_t*)dst,(const int*)used,(const int64_t*)offsets,count,capacity);
 return int(hipGetLastError());
}
