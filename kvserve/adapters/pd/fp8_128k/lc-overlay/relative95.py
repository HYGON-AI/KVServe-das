# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Read the same slot image as R86 or R93, publishing BF16 selections and lengths."""
import torch,ctypes as C,os
from pathlib import Path
from count86 import Unpack,P,I
class Expand95(Unpack):
    def __init__(self):
        self.lib=C.CDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'read95.so'))
        self.fn=self.lib.read95
        self.fn.argtypes=[P]*14+[I,I,C.c_float,C.c_float,I,I,P]
        self.fn.restype=I
    def bind(self,args,rel):
        if not (rel.dtype==torch.int32 and rel.shape==(1,2051) and rel.is_cuda
                and rel.is_contiguous() and len(args)==17):
            raise ValueError('relative row shape')
        return (*args[:11],rel.data_ptr(),*args[11:])
