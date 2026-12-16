# Modified by Hygon Information Technology Co., Ltd., 2026.

"""An explicit service boundary for one active KVServe D request.
Guard both producers. Permit preflight and ordinary warmups to use original
destination pages; compact transport stays enabled for both. No model hooks.
"""
import threading,ctypes as C,hashlib,os
from pathlib import Path
import torch
from history98 import SelectedHistory
from live101 import SelectedBlocks

class SingleRoom:
    def __init__(self,a,b,*,exclusive=False):
        primary=a.split.original.meta_read
        self.ordinary_read=primary.read
        self.hist=SelectedHistory(a,b,exclusive=exclusive)
        self.live=SelectedBlocks(self.hist)
        z=self.hist.link
        self.compact_read=primary.read
        self.compact_write=z._rows
        self.ordinary_write=z.delegate
        self.room=None
        self.route=None
        self.phase='free'
        self.mutex=threading.RLock()
        # Never ack an owner0 restore without a corresponding reservation.
        a.split._restore_rows=self.dispatch
        x=Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'expand89.so'
        if hashlib.sha256(x.read_bytes()).hexdigest()!='8fa7cb08232c82289135c320da92ad802310118f64691c30e759e617d496f8a2':
            raise ValueError('wrong recovery library')
        self.expander=C.CDLL(str(x))
        self.fn=self.expander.check89_expand
        self.fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_void_p]
        self.fn.restype=C.c_int
        self.groups=('ordinary','compact')
        self.s=None
        # Finish initial mask setup before any dedicated receive stream runs.
        torch.cuda.current_stream(z.mask.device).synchronize()
    def prepare(self,key,*,compact,consumer):
        # Acquire an exclusive reservation before announcing it to the remote sender.
        with self.mutex:
            h=self.hist;z=h.link
            if (self.phase!='free' or z.state!='idle' or z.a.rooms or h.peer.rooms or
                key is None or type(compact)is not bool):
                raise RuntimeError('occupied, unretired or invalid KV reservation')
            if compact and consumer not in ('selected','restore'):
                raise ValueError('compact pages must have a bound reader')
            if not compact and consumer!='ordinary':raise ValueError('invalid direct access')
            z.m.read=self.compact_read if compact else self.ordinary_read
            self.route=consumer
            self.phase='incoming'
            self.room=key
    def dispatch(self,rows,size,extra,room,wire):
        if self.phase!='incoming' or room!=self.room:raise RuntimeError('restore without matching receive lease')
        z=self.hist.link
        if self.route=='ordinary':
            if z.m.read!=self.ordinary_read:raise RuntimeError('ordinary capture identity')
            return self.ordinary_write(rows,size,extra,room,wire)
        if z.m.read!=self.compact_read:raise RuntimeError('compact capture identity')
        return self.compact_write(rows,size,extra,room,wire)
    def acquire(self,key,*,remaining_states_complete):
        # The caller retains all original PLE/GDN/replica and scheduler checks.
        with self.mutex:
            h=self.hist;z=h.link
            if self.phase!='incoming' or self.room!=key or remaining_states_complete is not True:
                raise RuntimeError('KVServe handoff not ready')
            if not (z.a.complete(key) and h.peer.complete(key)):
                raise RuntimeError('missing KV owner')
            if z.a.rooms[key][3]!=h.peer.rooms[key][3]:raise RuntimeError('wrong head slots')
            self.s=torch.cuda.current_stream(z.mask.device)
            if self.route!='ordinary':
                if self.route=='restore':
                    if z.state!='sealed' or z.key!=key:raise RuntimeError('incomplete compressed history')
                    # Reconstruct once without building a mirror for an ordinary consumer.
                    z.acquire(key)
                    h.active=key
                    self._restore()
                else:
                    h.acquire(key)
            self.phase='ready'
    def _restore(self):
        h=self.hist;z=h.link
        h._check(self.room)
        rc=self.fn(z.c.bases.data_ptr(),z.mask.data_ptr(),z.cap,self.s.cuda_stream)
        if rc:
            self.phase='failed'
            raise RuntimeError(('cannot expand reserved history',rc))
        z.mask.fill_(-1)
        self.s.synchronize()
        self.route='restored'
    def _check(self,key):
        if (self.phase!='ready' or key!=self.room or
            torch.cuda.current_stream(self.hist.link.mask.device)!=self.s):
            raise RuntimeError('no active KV read on this stream')
    def ordinary(self,key):
        # Explicit, lossless escape for an unexpected consumer before it can see K/V.
        with self.mutex:
            self._check(key)
            if self.route=='selected':self._restore()
            if self.route not in ('restored','ordinary'):raise RuntimeError('ordinary data not ready')
    def read(self,key,plan):
        self._check(key)
        if self.route!='selected':raise RuntimeError('no compact reader')
        self.live.issue(key,plan)
    def replay(self,key,graph):
        self._check(key)
        if self.route!='selected':raise RuntimeError('no compact replay')
        self.hist.replay(key,graph)
    def retire(self,key):
        # The caller forgets both rooms after this method drains the request.
        with self.mutex:
            self._check(key)
            if self.route!='ordinary':
                if self.route=='selected':self.hist.link.mask.fill_(-1)
                self.hist.retire(key)
            else:self.s.synchronize()
            self.s=None
            self.room=self.route=None
            self.phase='free'
