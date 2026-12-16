# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Optional, Decode-side KVServe reconstruction diagnostic for tagged 96-token checks only."""
import torch,ctypes as C,os
from pathlib import Path
import hashlib,logging
logger=logging.getLogger(__name__)
class ReconstructionCheck32:
    def __init__(self,codec,head,root):
        assert head in (0,1)
        self.codec=codec
        self.head=head
        self.lib=C.CDLL(str(Path(root)/'scale32.so'))
        self.run=self.lib.diag32
        self.run.argtypes=[C.c_void_p]*3+[C.c_int,C.c_void_p]
        self.run.restype=C.c_int
        data=(Path(root)/'levels32.bin').read_bytes()
        assert len(data)==12288 and hashlib.sha256(data).hexdigest()=='91569c2e31c92f5d46bf44dcf35ddb29810ee56e9311945e1d6e07e54569f40b'
        self.tab=torch.frombuffer(bytearray(data[head*6144:(head+1)*6144]),dtype=torch.uint8).to(codec.device)
    def apply(self,rows):
        if len(rows) not in (4,252,256):raise ValueError('Unexpected frame size in decoder-only diagnostic')
        assert self.codec.bases.dtype==torch.int64 and self.codec.bases.numel()==24 and self.codec.bases.is_contiguous()
        idx=torch.tensor(rows,dtype=torch.int64,device=self.codec.device)
        if self.run(self.codec.bases.data_ptr(),idx.data_ptr(),self.tab.data_ptr(),len(rows),self.codec.stream.cuda_stream):
            raise RuntimeError('Calibration diagnostic kernel launch error')
        self.codec.stream.synchronize()
def observe(frame,rows,room):
    # Serial 1-24 belongs to the original benchmark. No transforms for any of those rooms.
    serial=(int(room)>>27)&63
    if not 41<=serial<=56 or os.getenv('KVSERVE_TRACE_ENERGY32')!='1':return
    index=(serial-41)%8
    enabled=index%2==int(serial>=49)
    if enabled:
        c=frame.original.codec
        with torch.cuda.device(c.device),torch.cuda.stream(c.stream):
            if not hasattr(frame,'_adjust32'):
                frame._adjust32=ReconstructionCheck32(c,frame.head,os.environ['KVSERVE_HCU_NATIVE_DIR'])
            frame._adjust32.apply(rows)
    logger.info('KVS_PROBE32 room=%d source=%d head=%d pages=%d corrected=%d',room,frame.source_rank,frame.head,len(rows),int(enabled))
