# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Optional D-side KVServe adapter for the fixed FP8 128K request.
Bind once, before receiving the nine frames. Acquire only at the original
handoff after the two main owners finish. Do not release ordinary state gates
(GDN, PLE, QSA ring). The caller retains all graph-visible buffers.
"""
import torch,os,hashlib,ctypes as C
from pathlib import Path
from link89 import Resident
from relative95 import Expand95
from side93 import Side93

class SelectedHistory:
    def __init__(self,owner0,owner4,*,exclusive=False):
        f=owner4.split
        if f.source_rank!=4 or f.head!=1 or not f.original.elide_qsa:
            raise ValueError('requires the original secondary peer')
        if (len(f.main)!=24 or len(f.qsa)!=12 or owner0.split.capacity<2064 or owner0.split.capacity!=f.capacity):
            raise ValueError('layout or span')
        for a,b in zip(owner0.split.main,f.main):
            if (a[0].data_ptr()!=b[0].data_ptr() or a[0].shape!=b[0].shape or
                a[0].stride()!=b[0].stride() or a[0].device!=b[0].device):
                raise ValueError('independent owner destinations')
        for name,want in (('read93.so','263b72443ceb9b0dc3818fbc1351309e9eccbae2bc2c1a0f7884aab0427d8947'),
                          ('read95.so','8a41c260926558ab377fc06a9c7084aa9c380697583f4a4d00a4bd89484b7b7d')):
            if hashlib.sha256((Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/name).read_bytes()).hexdigest()!=want:
                raise ValueError('unverified '+name)
        self.peer=owner4
        self.expand=Expand95()
        self.mirror=Side93()
        self.link=Resident(owner0,exclusive=exclusive)
        self.active=None
    def acquire(self,key):
        z=self.link
        if (self.active is not None or z.key!=key or z.state!='sealed' or
            not z.a.complete(key) or not self.peer.complete(key)):
            raise RuntimeError('incomplete main pages or reentry')
        # The original peer has already synchronized the final restore ticket.
        # Both adapted peers must resolve to the same physical slots.
        if z.order!=self.peer.rooms[key][3]:
            raise RuntimeError('owner page order mismatch')
        z.acquire(key)
        try:
            self.mirror.copy(z.c.bases,z.mask,11)
        except BaseException:
            z.state='failed';raise
        self.active=key
    def plan(self,layer,table,rid,lens,idx,count,cu,ko,vo,rel,ks=1.,vs=1.):
        if rel.device!=ko.device:raise ValueError('relative row on wrong device')
        if not 0<table.shape[0] or table.shape[1]<132096:
            raise ValueError('sequence table cannot address full request')
        args=self.link.arguments(layer,table,rid,lens,idx,count,cu,ko,vo,ks,vs)
        return self.expand.bind(args,rel)
    def _check(self,key):
        z=self.link
        if (key!=self.active or z.state!='reading' or z.key!=key or
            torch.cuda.current_stream(z.mask.device)!=z.reader):
            raise RuntimeError('no active read lease on this stream')
    def read(self,key,args):
        self._check(key)
        self.expand.issue(args,8,11)
    def replay(self,key,graph):
        self._check(key)
        graph.replay()
    def retire(self,key):
        self._check(key)
        self.link.retire(key)
        self.active=None
