# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Single-reader mirror and escape using only occupied pages at the handoff."""
from pathlib import Path
from count86 import I,P
import ctypes as C,hashlib,os,torch
class Occupied:
    def __init__(self,lease,mode=2):
        if mode not in (1,2):raise ValueError('invalid mode')
        root=Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])
        if hashlib.sha256((root/'active105.so').read_bytes()).hexdigest()!='c6575878ccc63ec552004880d90dafe6184690a4f1db8b518194ebf2a0d49582':
            raise ValueError('unexpected binary')
        self.lease=lease
        self.so=C.CDLL(str(root/'active105.so'))
        self.fn=self.so.active105
        self.fn.argtypes=[P,P,I,P,I,I,P]
        self.fn.restype=I
        self.list=torch.empty(lease.cap+1,dtype=torch.int32,device=lease.mask.device)
        self.host=torch.empty(1,dtype=torch.int32,pin_memory=True)
        self.mode=mode
    def _launch(self,bases,mask,mode):
        z=self.lease
        if (bases is not z.c.bases or mask is not z.mask or mask.numel()!=z.cap or
            mask.dtype!=torch.int32 or not mask.is_contiguous() or z.state!='reading' or
            z.reader!=torch.cuda.current_stream(mask.device) or mask.device!=bases.device):
            raise RuntimeError('mirror ownership or stream mismatch')
        rc=self.fn(bases.data_ptr(),mask.data_ptr(),z.cap,self.list.data_ptr(),2044,mode,z.reader.cuda_stream)
        if rc:raise RuntimeError(('map105',rc))
        self.host.copy_(self.list[:1],non_blocking=True)
        z.reader.synchronize()
        if self.host.item()!=2044:raise RuntimeError('incomplete or stale KVServe bulk')
    def copy(self,bases,mask,fmt):
        if fmt!=11:raise ValueError('unsupported V layout')
        self._launch(bases,mask,self.mode)
    def expand(self,bases,mask,n,stream):
        z=self.lease
        if (bases!=z.c.bases.data_ptr()or mask!=z.mask.data_ptr() or n!=z.cap or stream!=z.reader.cuda_stream):
            raise RuntimeError('mismatched expansion arguments')
        self._launch(z.c.bases,z.mask,3)
        return 0
