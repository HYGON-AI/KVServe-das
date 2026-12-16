# Modified by Hygon Information Technology Co., Ltd., 2026.

"""KVServe-only consumer plan for an isolated D-side single-sequence replay.
QSA topk and attention remain in the unmodified HCU image. Readers are explicit
hooks. They are never installed for unrelated KV buffers.
"""
import os,hashlib
from pathlib import Path
import torch
from blocks100 import Fetch
from history98 import SelectedHistory

class SelectedBlocks:
    """A single consumer, one immutable address layout per graph.
    The caller controls retirement via the original KV handoff. All selected IDs
    come from fast_topk with valid entries before -1. Only call with in-range
    sequence lengths, actual history tables and descales already verified by the caller.
    """
    def __init__(self,history):
        if not isinstance(history,SelectedHistory):raise TypeError('use the R98 owner pair')
        if hashlib.sha256((Path(os.environ['KVSERVE_HCU_NATIVE_DIR'])/'fetch100.so').read_bytes()).hexdigest()!='dc7a354b4fe8f34a50aa8f0134757f6f6bd4c822c751a9952007a194c7e69b20':
            raise ValueError('unsupported fetch kernel')
        self.history=history
        self.fetch=Fetch()
    def plan(self,layer,table,rid,lens,blocks,positions,count,cu,k,v,rel,ks=1.,vs=1.):
        import math
        if (blocks.device!=k.device or (blocks.is_cuda and k.device!=torch.device('cuda',torch.cuda.current_device()))
                or not all(math.isfinite(float(x)) and 0<float(x)<=1.e6 for x in (ks,vs))):
            raise ValueError('check owner, scales and current device')
        if k.shape!=v.shape or not (k.shape[0]>=2051 and k.shape[1:]==(2,256)):
            raise ValueError('insufficient selection workspace')
        # alias checks on full storage extents. Never publish output through KV pages.
        targets=(rel,count,cu,k,v)
        def span(x):
            a=x.data_ptr()
            return a,a+x.element_size()*x.numel()
        others=[table,rid,lens,blocks,positions,self.history.link.mask,*self.history.link.kv]
        others.extend(s[0]for s in self.history.link.a.split.qsa)
        for i,a in enumerate(targets):
            left,right=span(a)
            for b in others+list(targets[:i]):
                lo,hi=span(b)
                if left<hi and lo<right:raise ValueError('overlapping scratch')
        # The expanded index slot in the legacy shape checker is replaced
        # by the 512-block selection before dispatch. No token index is allocated.
        base=self.history.plan(layer,table,rid,lens,rel,count,cu,k,v,rel,ks,vs)
        args=self.fetch.bind(base,blocks,positions,rel)
        return ReadPlan(self,args,(table,rid,lens,blocks,positions,count,cu,k,v,rel))
    def issue(self,key,plan):
        self.history._check(key)
        if not isinstance(plan,ReadPlan)or plan.source is not self:raise RuntimeError('unrelated KV plan')
        self.fetch.issue(plan.args,11)
class ReadPlan:
    __slots__=('source','args','keep')
    def __init__(self,source,args,keep):
        self.source=source
        self.args=args
        self.keep=keep
