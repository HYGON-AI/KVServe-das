# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Read selected compact histories directly by QSA's native group index.
Selection is the existing fast_topk(512). Valid IDs must precede all -1 slots.
Only supported for a single rank-local QSA decode row (not speculative verify).
"""
import torch,os,ctypes as C
from pathlib import Path
from count86 import P,I,F
class Fetch:
    def __init__(self):
        self.library=C.CDLL(str(Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'fetch100.so'))
        self.fn=self.library.fetch100
        self.fn.argtypes=[P]*14+[I,I,F,F,I,I,P,I,P]
        self.fn.restype=I
    def bind(self,plan,blocks,positions,rel):
        if (len(plan)!=18 or not blocks.is_cuda or blocks.shape!=(1,512)or blocks.dtype!=torch.int32
           or not blocks.is_contiguous()or positions.dtype not in (torch.int32,torch.int64)
           or positions.device!=blocks.device or positions.numel()!=1 or rel.device!=blocks.device
           or rel.data_ptr()!=plan[11]):
            raise ValueError('expected contiguous fast_topk output for one request')
        return (*plan[:8],blocks.data_ptr(),*plan[9:],positions.data_ptr(),int(positions.dtype==torch.int64))
    def issue(self,args,fmt=11):
        rc=self.fn(*args[:18],8,fmt,*args[18:],torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(('selected group conversion',rc))
