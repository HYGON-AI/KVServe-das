#include <hip/hip_runtime.h>
#include <stdint.h>

// P TP8 -> D TP1 geometry. Keep all 36 layers and all eight real shards.
// The wire format and INT4 scale/arithmetic are unchanged.
constexpr int Layers=36, Shards=8, RG=768, CG=30;
constexpr int RR=8+RG*68, CR=8+CG*68;

__global__ void protect_packets(const uint8_t* state,const uint8_t* conv,
 uint8_t* rs,uint8_t* cs,const int64_t* args,int64_t rls,int64_t rss,
 int64_t cls,int64_t css){
 int layer=blockIdx.y,kind=blockIdx.z/8,rank=blockIdx.z%8;
 int bytes=kind?CR:RR;
 const uint8_t* src=(kind?conv:state)+layer*(kind?cls:rls)+args[0]*(kind?css:rss)
     +rank*(kind?10240*3*2/8:48*128*128*4/8);
 uint8_t* dst=(kind?cs:rs)+(rank*Layers+layer)*bytes;
 int i=(blockIdx.x*blockDim.x+threadIdx.x)*8;
 if(i<bytes)*reinterpret_cast<uint64_t*>(dst+i)=*reinterpret_cast<const uint64_t*>(src+i);
}
__global__ void check_headers(const uint8_t* rs,const uint8_t* cs,const int64_t* args,int* done){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=Layers*Shards*2)return;
 int part=i/(Layers*Shards),packet=i%(Layers*Shards),rank=packet/Layers;
 const uint8_t* p=(part?cs:rs)+packet*(part?CR:RR);
 if(*reinterpret_cast<const int64_t*>(p)!=args[1])atomicExch(done+rank*2+part,1);
}
__device__ __forceinline__ uint16_t bf16(float x){
 uint32_t b=__float_as_uint(x);
 if((b&0x7fffffff)>0x7f800000)return uint16_t((b>>16)|0x40);
 return uint16_t((b+0x7fff+((b>>16)&1))>>16);
}
__global__ void restore_all(float* state,uint16_t* conv,const uint8_t* rs,
 const uint8_t* cs,const int64_t* args,int64_t rls,int64_t rss,int64_t cls,
 int64_t css,const int* done){
 // Any bad header invalidates the whole operation. No slot is advertised ready.
 for(int i=0;i<16;i++)if(done[i])return;
 int layer=blockIdx.y,rank=blockIdx.z,convpart=blockIdx.x>=48;
 int index=((blockIdx.x-(convpart?48:0))*256+threadIdx.x)*8;
 int groups=convpart?CG:RG;
 if(index>=groups*128)return;
 const uint8_t* p=(convpart?cs:rs)+(rank*Layers+layer)*(convpart?CR:RR);
 uint32_t codes=reinterpret_cast<const uint32_t*>(p+8+groups*4)[index/8];
 float scale=reinterpret_cast<const float*>(p+8)[index/128];
 float value[8];
 #pragma unroll
 for(int i=0;i<8;i++)value[i]=(int((codes>>(4*i))&15)-8)*scale;
 if(!convpart){
   float4* dst=reinterpret_cast<float4*>(state+layer*rls+args[0]*rss+rank*RG*128+index);
   dst[0]=make_float4(value[0],value[1],value[2],value[3]);
   dst[1]=make_float4(value[4],value[5],value[6],value[7]);
 }else{
   #pragma unroll
   for(int i=0;i<8;i++){
     int x=index+i,ch=x/3,t=x%3;
     int dstch=ch<256?rank*256+ch:(ch<512?2048+rank*256+ch-256:4096+rank*768+ch-512);
     conv[layer*cls+args[0]*css+dstch*3+t]=bf16(value[i]);
   }
 }
}
extern "C" int pd_gdn_protect(const uint8_t* state,const uint8_t* conv,uint8_t* rs,
 uint8_t* cs,const int64_t* args,int64_t rls,int64_t rss,int64_t cls,int64_t css,hipStream_t st){
 protect_packets<<<dim3((RR+2047)/2048,Layers,16),256,0,st>>>(state,conv,rs,cs,args,rls,rss,cls,css);
 return hipGetLastError();
}
extern "C" int pd_gdn_restore_fused(float* state,uint16_t* conv,const uint8_t* rs,
 const uint8_t* cs,const int64_t* args,int64_t rls,int64_t rss,int64_t cls,int64_t css,int* done,hipStream_t st){
 hipError_t e=hipMemsetAsync(done,0,16*sizeof(int),st);if(e)return e;
 check_headers<<<3,256,0,st>>>(rs,cs,args,done);
 restore_all<<<dim3(50,Layers,Shards),256,0,st>>>(state,conv,rs,cs,args,rls,rss,cls,css,done);
 return hipGetLastError();
}
