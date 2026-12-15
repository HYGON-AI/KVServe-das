#include <hip/hip_runtime.h>
#include <stdint.h>
// Exclusive offsets for up to 512 tightly packed rows. Current packets have
// a maximum of 421760 bytes, which also fits the intermediate 32-bit sums.
template<bool Elide>
__global__ void prefix(const int* used,int64_t* offsets,int count){
 __shared__ uint32_t scan[512];
 int lane=threadIdx.x;
 int a=2*lane,b=a+1;
 scan[a]=a<count?used[a]-(Elide?12672:0):0;
 scan[b]=b<count?used[b]-(Elide?12672:0):0;
 for(int stride=1;stride<512;stride*=2){
  __syncthreads();
  int right=(lane+1)*2*stride-1;
  if(right<512)scan[right]+=scan[right-stride];
 }
 __syncthreads();
 if(lane==0)scan[511]=0;
 for(int stride=256;stride>=1;stride/=2){
  __syncthreads();
  int right=(lane+1)*2*stride-1;
  if(right<512){
   uint32_t previous=scan[right-stride];
   scan[right-stride]=scan[right];
   scan[right]+=previous;
  }
 }
 __syncthreads();
 if(a<count)offsets[a]=scan[a];
 if(b<count)offsets[b]=scan[b];
 return;
}
__device__ __forceinline__ uint32_t shifted(const uint8_t* p){
 uintptr_t addr=reinterpret_cast<uintptr_t>(p);int shift=(addr&3)*8;
 const uint32_t* w=reinterpret_cast<const uint32_t*>(addr&~uintptr_t(3));
 uint32_t a=w[0];return shift?(a>>shift)|(w[1]<<(32-shift)):a;
}
template<bool Elide,int Tile>
__global__ void compact(const uint8_t* in,uint8_t* out,const int* used,const int64_t* offsets,int capacity){
 int row=blockIdx.y,n=used[row]-(Elide?12672:0);
 const uint8_t* s=in+int64_t(row)*capacity;uint8_t* d=out+offsets[row];
 int qs=Elide?(64+int(s[24])+(int(s[25])<<8)+(int(s[26])<<16)+(int(s[27])<<24)+3072):n;
 int pad=(-reinterpret_cast<uintptr_t>(d))&15;
 if(blockIdx.x==0&&threadIdx.x<pad&&threadIdx.x<n){int x=threadIdx.x;d[x]=s[x+(Elide&&x>=qs?12672:0)];}
 for(int tile=blockIdx.x*Tile;pad+tile<n;tile+=gridDim.x*Tile){
 for(int x=pad+tile+threadIdx.x*16;x<n&&x<pad+tile+Tile;x+=blockDim.x*16){
  int from=x+(Elide&&x>=qs?12672:0);
  bool within=x+16<=n&&(!Elide||x>=qs||x+16<=qs);
  // An unaligned final word loads up to 3 extra bytes; use scalar tail there.
  int segment_end=Elide&&x<qs?qs:used[row];
  if(within&&from+19<=segment_end){
   *reinterpret_cast<uint4*>(d+x)=make_uint4(shifted(s+from),shifted(s+from+4),shifted(s+from+8),shifted(s+from+12));
  }else for(int j=0;j<16&&x+j<n;j++){int at=x+j;d[at]=s[at+(Elide&&at>=qs?12672:0)];}
 }
 }
 return;
}
template<bool Elide,int Blocks>
int launch(const void* in,void* out,const void* used,void* offsets,int count,int capacity,void* stream){
 if(count<1||count>512||capacity<15864||capacity>421760||capacity%4)return -1;
 auto s=(hipStream_t)stream;
 prefix<Elide><<<1,256,0,s>>>((const int*)used,(int64_t*)offsets,count);
 auto e=hipGetLastError();
 if(e)return int(e);
 compact<Elide,4096><<<dim3(Blocks,count),256,0,s>>>((const uint8_t*)in,(uint8_t*)out,(const int*)used,(const int64_t*)offsets,capacity);
 return int(hipGetLastError());
}
#define EXPORT(N,T) \
extern "C" int pd_compact_v##N(const void*a,void*b,const void*c,void*d,int e,int f,void*g){return launch<false,T>(a,b,c,d,e,f,g);} \
extern "C" int pd_compact_v##N##_elide(const void*a,void*b,const void*c,void*d,int e,int f,void*g){return launch<true,T>(a,b,c,d,e,f,g);}
EXPORT(4,4)
EXPORT(8,8)
EXPORT(16,16)
