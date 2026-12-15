from pathlib import Path
import hashlib,sys
def generate(src,lut,out):
 b=lut.read_bytes()
 assert hashlib.sha256(b).hexdigest()=='45af28c7ba78072ccb9baf557517d618c8ef1b9ab6875f4737425d9cba0aa3c0'
 s=src.read_text('utf8')
 def change(x,a,z,n=1):
  if x.count(a)!=n:raise ValueError((a,x.count(a),n))
  return x.replace(a,z)
 header='''// Identical 4 x 256 FP8 byte maps as P/D. No address or packet layout change.
__device__ __constant__ unsigned char store_lut[1024]={'''+','.join(map(str,b))+'''};
__device__ __forceinline__ uint8_t store_map(uint8_t x, bool is_k, int levels) {
  return store_lut[((is_k?0:2)+(levels-2))*256+x];
}
'''
 s=change(s,'template<bool Key>\n__device__ void write_page',header+'template<bool Key>\n__device__ void write_page')
 s=change(s,'if(signs[layer]<1||signs[layer]>4)','if(signs[layer]<2||signs[layer]>3)')
 s=change(s,'dst[target*16384+at]=headmix_fp8_bf16(v[d]);','dst[target*16384+at]=store_map(headmix_fp8_bf16(v[d]),Key,signs[layer]);')
 s=change(s,'table[i]=headmix_fp8_bf16(x);','table[i]=store_map(headmix_fp8_bf16(x),true,levels);',2)
 s=change(s,'write_value_registers(const byte* codes,byte* scratch,const byte* packet,const int64_t* bases,int64_t target,int layer){','write_value_registers(const byte* codes,byte* scratch,const byte* packet,const int64_t* bases,int64_t target,int layer,int levels){')
 s=change(s,'scratch[row*16+q]=headmix_fp8_bf16(x);','scratch[row*16+q]=store_map(headmix_fp8_bf16(x),false,levels);')
 s=change(s,'(a,a,packet,bases,row,layer);','(a,a,packet,bases,row,layer,signs[layer]);',2)
 s+='\nextern "C" int kvserve_store_r40_version(){return 40;}\n'
 out.write_bytes(s.encode('utf8'))
if __name__=='__main__':generate(*(Path(v) for v in sys.argv[1:]))
