#include <hip/hip_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint4 load16(const uint8_t* src){
 const uintptr_t address=reinterpret_cast<uintptr_t>(src);
 const unsigned shift=address&3;
 const auto* words=reinterpret_cast<const uint32_t*>(address&~uintptr_t(3));
 if(!shift)return make_uint4(words[0],words[1],words[2],words[3]);
 const uint32_t w0=words[0],w1=words[1],w2=words[2],w3=words[3],w4=words[4];
 return make_uint4(__builtin_amdgcn_alignbyte(w1,w0,shift),
                   __builtin_amdgcn_alignbyte(w2,w1,shift),
                   __builtin_amdgcn_alignbyte(w3,w2,shift),
                   __builtin_amdgcn_alignbyte(w4,w3,shift));
}

template<bool Elide,bool Indirect,int Tile,bool Stride>
__global__ void unpack(const void* input,uint8_t* target,const int64_t* desc,int capacity){
 const auto* src=Indirect?
   reinterpret_cast<const uint8_t*>(*static_cast<const uint64_t*>(input)):
   static_cast<const uint8_t*>(input);
 const int page=blockIdx.y,n=desc[page*2];
 const uint8_t* s=src+desc[page*2+1];
 uint8_t* d=target+int64_t(page)*capacity;
 const int qsa=Elide?64+(int(s[24])|(int(s[25])<<8)|(int(s[26])<<16)|(int(s[27])<<24))+3072:n;
 const int endq=qsa+12672;
 for(int tile=blockIdx.x*Tile;tile<n;tile+=gridDim.x*Tile){
  #pragma unroll
  for(int step=0;step<Tile/4096;++step){
   const int x=tile+threadIdx.x*16+step*4096;
   if(x>=n)continue;
   if(Elide&&x>=qsa&&x+16<=endq)continue;
   const int from=x-(Elide&&x>=endq?12672:0);
   const int available=Elide&&x<qsa?qsa:n;
   // The unaligned load may read up to three bytes beyond the vector.
   if(x+19<=available&&(!Elide||x<qsa||x>=endq)){
    *reinterpret_cast<uint4*>(d+x)=load16(s+from);
   }else{
    for(int i=0;i<16&&x+i<n;i++){
     const int at=x+i;
     if(!Elide||at<qsa||at>=endq)d[at]=s[at-(Elide&&at>=endq?12672:0)];
    }
   }
  }
  if(!Stride)break;
 }
 return;
}

template<bool Indirect,int Tile,bool Stride>
int launch(const void* src,void* dst,const void* desc,int count,int capacity,int largest,int elide,int skip,void* stream){
 if(count<1||count>512||largest<15864||largest>capacity||capacity%16||elide!=skip)return -1;
 dim3 grid(Stride?8:(largest+Tile-1)/Tile,count);
 if(elide)unpack<true,Indirect,Tile,Stride><<<grid,256,0,(hipStream_t)stream>>>(src,(uint8_t*)dst,(const int64_t*)desc,capacity);
 else unpack<false,Indirect,Tile,Stride><<<grid,256,0,(hipStream_t)stream>>>(src,(uint8_t*)dst,(const int64_t*)desc,capacity);
 return int(hipGetLastError());
}
#define EXPORT(NAME,INDIRECT,TILE,STRIDE) \
extern "C" int NAME(const void* s,void* d,const void* p,int n,int c,int m,int e,int skip,void* st){ \
 return launch<INDIRECT,TILE,STRIDE>(s,d,p,n,c,m,e,skip,st); }
EXPORT(pd_unpack_alu,false,16384,false)
EXPORT(pd_unpack_stride,false,4096,true)
EXPORT(pd_unpack_mapped,true,4096,true)
