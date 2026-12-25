#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
// Same INT4 group128 packet as HybridCodec: FP32 recurrent states followed
// by BF16 convolution states. No precision/scale/layout changes.
struct Desc{int64_t base,stride,count,codes,scales,kind;};
__device__ float bf(uint16_t x){return __uint_as_float(uint32_t(x)<<16);}
__device__ uint16_t tobf(float x){unsigned u=__float_as_uint(x);return uint16_t((u+0x7fff+((u>>16)&1))>>16);}
__device__ int quant(float x,float scale){float q=x/scale;return max(-7,min(7,int(q<0?-floorf(-q+.5f):floorf(q+.5f))))+8;}

__global__ __launch_bounds__(256) void encode130(const Desc* descriptors,const int64_t* indices,uint8_t* wire,int stride,int* used,int count){
 int b=blockIdx.x,part,local;
 if(b<36*192){part=b/192;local=b%192;}else{int c=b-36*192;part=36+c/8;local=c%8;}
 int slot=blockIdx.y,tid=threadIdx.x;Desc d=descriptors[part];
 int g=local*8+tid/32,lane=tid%32,index=g*128+lane*4;
 if(g*128>=d.count)return;
 uint8_t* packet=wire+slot*int64_t(stride);
 const uint8_t* model=reinterpret_cast<const uint8_t*>(d.base)+indices[slot]*d.stride;
 float v[4];
 if(d.kind==4){float4 x=reinterpret_cast<const float4*>(model)[index/4];v[0]=x.x;v[1]=x.y;v[2]=x.z;v[3]=x.w;}
 else{uint2 x=reinterpret_cast<const uint2*>(model)[index/4];v[0]=bf(x.x&65535);v[1]=bf(x.x>>16);v[2]=bf(x.y&65535);v[3]=bf(x.y>>16);}
 float peak=fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])),fmaxf(fabsf(v[2]),fabsf(v[3])));
 #pragma unroll
 for(int step=16;step;step>>=1)peak=fmaxf(peak,__shfl_xor(peak,step,32));
 float scale=peak>0?peak/7.f:1.f;unsigned out=0;
 #pragma unroll
 for(int i=0;i<4;i++)out|=unsigned(quant(v[i],scale))<<(i*4);
 reinterpret_cast<uint16_t*>(packet+d.codes)[g*32+lane]=uint16_t(out);
 if(lane==0)reinterpret_cast<float*>(packet+d.scales)[g]=scale;
 if(b==0&&tid==0)used[slot]=stride;
}
__global__ __launch_bounds__(256) void decode130(const Desc* descriptors,const int64_t* indices,uint8_t* wire,int stride,int* used,int count){
 int b=blockIdx.x,part,local;
 if(b<36*96){part=b/96;local=b%96;}else{int c=b-36*96;part=36+c/4;local=c%4;}
 int slot=blockIdx.y,tid=threadIdx.x;Desc d=descriptors[part];int index=(local*256+tid)*8;
 if(index>=d.count)return;
 const uint8_t* packet=wire+indices[slot*2]*int64_t(stride);
 uint8_t* model=reinterpret_cast<uint8_t*>(d.base)+indices[slot*2+1]*d.stride;
 unsigned packed=reinterpret_cast<const unsigned*>(packet+d.codes)[index/8];
 float scale=reinterpret_cast<const float*>(packet+d.scales)[index/128],v[8];
 #pragma unroll
 for(int i=0;i<8;i++)v[i]=(int((packed>>(4*i))&15)-8)*scale;
 if(d.kind==4){auto* dst=reinterpret_cast<float4*>(model)+index/4;dst[0]=make_float4(v[0],v[1],v[2],v[3]);dst[1]=make_float4(v[4],v[5],v[6],v[7]);}
 else{unsigned p[4];
  #pragma unroll
  for(int i=0;i<4;i++)p[i]=unsigned(tobf(v[i*2]))|(unsigned(tobf(v[i*2+1]))<<16);
  reinterpret_cast<uint4*>(model)[index/8]=make_uint4(p[0],p[1],p[2],p[3]);
 }
 if(b==0&&tid==0)used[slot]=0;
}
extern "C" int gdn_encode(const Desc* d,const int64_t* rows,uint8_t* wire,int stride,int* used,int count,hipStream_t stream){
 if(count<1||count>4)return -1;
 encode130<<<dim3(36*(192+8),count),256,0,stream>>>(d,rows,wire,stride,used,count);return int(hipGetLastError());
}
extern "C" int gdn_decode(const Desc* d,const int64_t* pairs,uint8_t* wire,int stride,int* used,int count,hipStream_t stream){
 if(count<1||count>4)return -1;
 decode130<<<dim3(36*(96+4),count),256,0,stream>>>(d,pairs,wire,stride,used,count);return int(hipGetLastError());
}
