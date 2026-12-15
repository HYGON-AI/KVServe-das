"""Optional decoder correction captured in the existing restore graph, before ACK."""
import torch,ctypes as C
from pathlib import Path
from energy32_runtime import ReconstructionCheck32
class RestoreAdjust39(ReconstructionCheck32):
    def __init__(self,codec,head,root,staged):
        super().__init__(codec,head,root)
        self.lib39=C.CDLL(str(Path(root)/'r39map.so'))
        self.dispatch=self.lib39.remap39
        self.dispatch.argtypes=[C.c_void_p]*4+[C.c_int,C.c_void_p]
        self.dispatch.restype=C.c_int
        self.tmp=torch.empty((256,),device=codec.device,dtype=torch.int64) if staged else None
        self.tmp_ptr=self.tmp.data_ptr() if self.tmp is not None else None
        self.bases_ptr=codec.bases.data_ptr()
        self.table_ptr=self.tab.data_ptr()
        assert codec.bases.is_contiguous() and codec.bases.dtype==torch.int64 and codec.bases.numel()==24
    def enqueue(self,pairs,count):
        if not 1<=count<=256 or not pairs:
            raise ValueError('Mapped row list is invalid')
        if self.codec.bases.data_ptr()!=self.bases_ptr:
            raise ValueError('Rebind before reusing the reconstruction graph')
        rc=self.dispatch(self.bases_ptr,pairs,self.tmp_ptr,self.table_ptr,count,self.codec.stream.cuda_stream)
        if rc:raise RuntimeError(('R39 adjust failed',rc))
