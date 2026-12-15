#include <hip/hip_runtime.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t shifted(const uint8_t* p) {
 uintptr_t a=(uintptr_t)p;int sh=(a&3)*8;auto w=(const uint32_t*)(a&~uintptr_t(3));
 uint32_t lo=w[0];return sh?(lo>>sh)|(w[1]<<(32-sh)):lo;
}
template<int Tile,bool Elide,bool Skip>
__global__ void unpack(const uint8_t* src,uint8_t* dst,const int64_t* desc,int capacity) {
 int page=blockIdx.y,n=desc[page*2];const uint8_t* s=src+desc[page*2+1];
 uint8_t* d=dst+int64_t(page)*capacity;
 int qs=64+(int(s[24])|(int(s[25])<<8)|(int(s[26])<<16)|(int(s[27])<<24))+3072;
 #pragma unroll
 for(int step=0;step<Tile/4096;++step) {
  int x=blockIdx.x*Tile+threadIdx.x*16+step*4096;
  if(x>=n)continue;
  if(Elide&&x>=qs&&x+16<=qs+12672) {
   if(!Skip)*reinterpret_cast<uint4*>(d+x)=make_uint4(0,0,0,0);
   continue;
  }
  int from=x-(Elide&&x>=qs+12672?12672:0);
  int available=(Elide&&x<qs)?qs:n;
  if(x+20<=available) {
   *reinterpret_cast<uint4*>(d+x)=make_uint4(shifted(s+from),shifted(s+from+4),shifted(s+from+8),shifted(s+from+12));
  } else for(int i=0;i<16&&x+i<n;i++) {
   int at=x+i;
   if(Elide&&at>=qs&&at<qs+12672){if(!Skip)d[at]=0;}
   else d[at]=s[at-(Elide&&at>=qs+12672?12672:0)];
  }
 }
}
template<int T> int dispatch(const void* src,void* dst,const void* desc,int count,int capacity,int maximum,int elide,int skip,void* stream) {
 if(count<1||count>512||maximum<15864||maximum>capacity||capacity%16||(!elide&&skip))return -1;
 dim3 grid((maximum+T-1)/T,count);auto st=(hipStream_t)stream;
 if(elide&&skip)unpack<T,true,true><<<grid,256,0,st>>>((const uint8_t*)src,(uint8_t*)dst,(const int64_t*)desc,capacity);
 else if(elide)unpack<T,true,false><<<grid,256,0,st>>>((const uint8_t*)src,(uint8_t*)dst,(const int64_t*)desc,capacity);
 else unpack<T,false,false><<<grid,256,0,st>>>((const uint8_t*)src,(uint8_t*)dst,(const int64_t*)desc,capacity);
 return hipGetLastError();
}
#define API(T) extern "C" int pd_unpack_t##T(const void* s,void* d,const void* desc,int n,int c,int m,int e,int skip,void* st){return dispatch<T*1024>(s,d,desc,n,c,m,e,skip,st);}
API(4)
API(8)
API(16)
