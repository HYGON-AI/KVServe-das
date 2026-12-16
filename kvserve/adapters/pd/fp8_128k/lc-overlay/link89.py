# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Isolated KVServe reader experiment. One rank-0 DP request with no prefix reuse.
An R67 receiver reserves the destination. All its original byte, ticket and ACK
checks stay in force. A lease may have one reader stream and no overlapping reuse.
Require explicit opt-in on a *dedicated* receiver. Never bind a normal FP8 reader.
"""
import os,ctypes as C,hashlib,inspect
from pathlib import Path
import torch
from count86 import Unpack
P=C.c_void_p
I=C.c_int
WIRE='selected153-dense-pd-v49'
# The adapter is mounted from mooncake-package; the other Python files come
# from lc-overlay in the FP8 128K runtime map.
_PINS={
'fp8_headmix_base127.py':'8e14e27f9176816c10fd65d8c711a77a7178d933133cff2123caefa9f5d6a4d2',
'r40meta.py':'eedcf89b7fea64c0b529f08d880328db883e4f656bdee4e95c52a75a624f04a7',
'hetero_tp8.py':'294c23b919815dea4e44f08db0c96a490f3449b239704f6fd218ec78f8c1f8a2',
'qwen_packet127.py':'f99d3ad75fcbcd10db4c110494c6014531e6ad1f6bae309cdb4da4329d724f60',
'kvserve.py':'96075b3ad5886e46e805e29cbb654c8d708e368b65d50cc11538086dc8e9f7e9',
'r64m49h2.so':'bdf66ad51e9773ac60cc73193b8b1e3559153893470cffafc4098edf446aac36',
'early2.so':'bb3cc338a79fb621d3131dc1c49aba96f0a07f1fd41477672c36e6551074eaa6',
'resident87.so':'43526f454b751562b3159807977a0318d2b079946220a03c3936f665aee52191',
'read86.so':'c79ab3676c2f4d9651e67e44fd4243cc740d419164dd029e10b5ca5195714b92',
}
def pin(path):
    p=Path(path)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=_PINS[p.name]:
        raise ValueError('unverified R67 binding '+p.name)
class Resident:
    chunks=(256,)*7+(252,4)
    def __init__(self,adapter,*,exclusive=False):
        if not exclusive:
            raise RuntimeError('require exclusive consumer for compact pages')
        d=adapter.split
        f=d.original
        c=f.codec
        if (d.source_rank!=0 or d.head!=0 or not d.direct_ids or not d.ordered_ids or f.elide_qsa
            or f.target_heads!=2 or f.source_rank!=0 or f.profile[-4]!=WIRE or f.profile[-2:]!=[8,2]
            or f.meta_shapes!=(4,252,256) or c._async_controls or not hasattr(c,'_adjust39')
            or adapter.rooms or adapter.runtime is not f.runtime or adapter.runtime.stream!=c.stream):
            raise RuntimeError('need an unused R67 TP8 owner0 two-head direct MR')
        for fn,expected in ((d._restore_rows,'hetero_tp8.py'),(f.restore,'qwen_packet127.py'),
             (f.meta_read.read,'r40meta.py'),(adapter._restore_frame,'kvserve.py')):
            path=Path(inspect.getfile(fn))
            if path.name!=expected:raise ValueError('unexpected binding '+path.name)
            pin(path)
        pin(Path(inspect.getfile(f.restore)).parent/'fp8_headmix_base127.py')
        for fn,name in [(f.meta_read.lib._name,'r64m49h2.so'),(f.meta_small.lib._name,'early2.so')]:
            if Path(fn).name!=name:raise ValueError('different restore kernel')
            pin(fn)
        self.cap=d.capacity
        self.kv=[t[0]for t in d.main]
        if self.cap<2048 or len(self.kv)!=24 or len(d.qsa)!=12:raise ValueError('incomplete KV or QSA')
        for l,v in enumerate(self.kv):
            expected=(self.cap,2,64,256)if l<12 else(self.cap,2,256,64)
            if (v.shape!=expected or v.device!=c.device or not v.is_contiguous()
                or v.dtype!=torch.float8_e5m2 or v.data_ptr()%16):raise ValueError('wrong FP8 page storage')
        self.a=adapter
        self.c=c
        self.m=f.meta_read
        self.state='idle'
        self.key=None
        self.captures=0
        root=Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])
        pin(root/'resident87.so')
        pin(root/'read86.so')
        self.lib=C.CDLL(str(root/'resident87.so'))
        self.fn=self.lib.pd_restore_history87
        self.fn.restype=I
        self.fn.argtypes=[P]*6+[I,P,P,P,I,P,P,I]
        self.unpack=Unpack()
        self.mask=torch.full((self.cap,),-1,device=c.device,dtype=torch.int32)
        self.delegate=d._restore_rows
        self.m.read=self._write
        d._restore_rows=self._rows
    def _write(self,*args):
        if self.state!='restoring' or args[6]not in(252,256)or args[2]!=self.c.bases.data_ptr():
            raise RuntimeError('unsupported compact restore')
        self.captures+=1
        return self.fn(*args,self.m.addr,3,self.m._ptr59,self.mask.data_ptr(),self.cap)
    def _rows(self,rows,size,extra,room,wire):
        try:
            state=self.a.rooms[room]
            if self.state=='idle':
                if (len(state)!=6 or len(state[0])!=2048 or len(state[3])!=2048 or state[5]!=0
                    or len(self.a.rooms)!=1 or self.a.split.original.codec is not self.c):
                    raise ValueError('expected exactly one reservation of 2048 pages')
                self.state='restoring'
                self.key=room
                self.order=state[3]
                self.which=0
                self.n=0
                self.mask.fill_(-1)
            if (self.state!='restoring' or room!=self.key or state[5]!=self.n or state[3]is not self.order
                or self.which>=9 or len(rows)!=self.chunks[self.which] or extra[1]!=WIRE
                or self.a.runtime.stream is not self.c.stream):
                raise RuntimeError('missing, reordered or interleaved R67 frame')
            # The pinned adapter invalidates state[5] before this call on any
            # prefix mismatch. Preserving that guard avoids comparing 2048 IDs twice.
            self.delegate(rows,size,extra,room,wire)
            self.n+=len(rows)
            self.which+=1
            if self.which==9:
                if self.n!=2048 or not self.captures:raise RuntimeError('missing protected bulk')
                # Each packet's original R67 completion.synchronize() has completed,
                # including all 4 final pages. No second, late event is needed.
                self.state='sealed'
        except BaseException:
            self.state='failed'
            raise
    def acquire(self,room):
        if (self.state!='sealed' or self.key!=room or not self.a.complete(room)):
            raise RuntimeError('room not committed')
        self.reader=torch.cuda.current_stream(self.mask.device)
        self.state='reading'
    def arguments(self,layer,table,rid,lens,idx,count,cu,ko,vo,ks=1.,vs=1.):
        if not 0<=layer<12:raise ValueError('unsupported layer')
        k,v=self.kv[layer],self.kv[layer+12]
        if (table.ndim!=2 or not 0<table.shape[1]==table.stride(0)<2**31 or table.stride(1)!=1
            or idx.shape!=(1,2051) or count.numel()!=1 or lens.numel()!=1 or rid.numel()!=1 or cu.shape!=(2,)
            or not all(t.dtype==torch.int32 for t in (table,rid,lens,idx,count,cu))):
            raise ValueError('requires DP8 topk=512 single sequence')
        if not(ko.shape==vo.shape and ko.shape[0]>=2051 and ko.shape[1:]==(2,256)
                and ko.dtype==vo.dtype==torch.bfloat16 and ko.data_ptr()%8==vo.data_ptr()%8==0):
            raise ValueError('unsupported destination')
        vals=(k,v,k,v,self.mask,table,rid,lens,idx,count,cu,ko,vo)
        if not all(t.is_contiguous()and t.device==k.device for t in vals):
            raise ValueError('noncontiguous or wrong device')
        return (*[x.data_ptr()for x in vals],table.stride(0),self.cap,float(ks),float(vs))
    def read(self,args):
        if self.state!='reading' or self.reader!=torch.cuda.current_stream(self.mask.device):
            raise RuntimeError('no active reader')
        self.unpack.issue(args,8,1)
    def retire(self,room):
        if self.state!='reading' or room!=self.key:raise RuntimeError('wrong reader lease')
        self.reader.synchronize()
        self.state='idle'
        self.order=None
        self.key=None
