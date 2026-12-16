# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Fused expansion/count. The source is the exact now-protected DP8 single-sequence index layout."""
import torch,ctypes as C,os
from pathlib import Path
P=C.c_void_p;I=C.c_int;F=C.c_float
class Unpack:
    def __init__(self,name='read86'):
        self.lib=C.CDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/(name+'.so')))
        self.fn=self.lib.read86
        self.fn.argtypes=[P]*13+[I,I,F,F,I,I,P]
        self.fn.restype=I
    def extend(self,args,count,cuk):
        if not (count.is_contiguous()and cuk.is_contiguous()and count.numel()==1 and cuk.shape==(2,)
            and count.dtype==cuk.dtype==torch.int32 and count.is_cuda and count.device==cuk.device):
            raise ValueError('single-row lengths required')
        return (*args[:9],count.data_ptr(),cuk.data_ptr(),*args[10:])
    def issue(self,inp,waves=4,profile=1):
        n=self.fn(*inp,waves,profile,torch.cuda.current_stream().cuda_stream)
        if n:raise RuntimeError(('expand_count',n))
