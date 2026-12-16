# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Optional read-only mirror of the peer V. Writes only bytes 8192:16384 of
the local owner's already compact K0 and V0 slots. Both owners must be ready.
This is not an extra copy in the transport frame and does not modify V1."""
import torch,ctypes as C,os
from pathlib import Path
from count86 import Unpack,P,I
class Side93(Unpack):
    def __init__(self):
        self.lib=C.CDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'read93.so'))
        self.fn=self.lib.read93
        self.fn.argtypes=[P]*13+[I,I,C.c_float,C.c_float,I,I,P]
        self.fn.restype=I
        self.build=self.lib.build93
        self.build.argtypes=[P,P,I,I,P]
        self.build.restype=I
    def copy(self,bases,mask,fmt):
        if not(bases.dtype==torch.int64 and bases.numel()==24 and bases.is_contiguous()and mask.device==bases.device
            and mask.ndim==1 and mask.numel()>=2048 and mask.dtype==torch.int32 and mask.is_contiguous()and fmt in (11,12)):
            raise ValueError('incorrect leased layout')
        rc=self.build(bases.data_ptr(),mask.data_ptr(),len(mask),fmt,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(('build93',rc))
