# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Standalone control-path test. Does not measure HCU performance."""
import time,ast,types,sys,collections
from pathlib import Path
from types import SimpleNamespace as S
from contextlib import nullcontext
import concurrent.futures as cf
ROOT=Path(__file__).parent
if (ROOT/'delta').exists():
    ROOT=ROOT/'delta/kvserve/adapters/store/ssd_state_first'
else:ROOT=ROOT/'../../../kvserve/adapters/store/ssd_state_first'
class Event:
    def record(self,stream):self.owner=stream;self.pos=len(stream.recorded);stream.recorded.append(self)
    def synchronize(self):pass
class Stream:
    def __init__(self):self.recorded=[];self.waits=[]
    def wait_event(self,e):self.waits.append(e)
    def synchronize(self):pass
fake_torch=S(cuda=S(stream=lambda x:nullcontext(),set_device=lambda x:None,Event=Event))
def extract(fn,cls,method):
    module=ast.parse((ROOT/fn).read_text('utf8'))
    if cls:module=next(k for k in module.body if isinstance(k,ast.ClassDef) and k.name==cls)
    f=next(k for k in module.body if isinstance(k,ast.FunctionDef) and k.name==method)
    return compile(ast.Module([f],type_ignores=[]),fn,'exec')
ctx=dict(torch=fake_torch,deque=collections.deque,time=time)
exec(extract('native_restore_pipeline.py',None,'restore_groups'),ctx)
def build(n,early,fail,states=True):
    logs=[];published={};reads=[];writes=[];errors=[]
    class Counter:
        def complete_event(self,index,layer,ev):
            assert index==74 and layer not in published
            published[layer]=ev
            logs.append(('release',layer,len([x for x in writes if x[0]=='kv']),len([x for x in writes if x[0]=='state'])))
        def fail(self,i,x):errors.append(str(x))
    class SSD:
        device=0
        def read_gpu(self,name,keys,wire):
            if fail and keys[-1]==fail:raise RuntimeError('simulated read failure')
            reads.append((name,tuple(keys)))
            wire.keys=keys[:]
            return wire
    class Restore:
        restore_returns_completion=True
        def __init__(self,name):self.name=name;self.stream=Stream()
        def restore(self,wire,pairs):
            part=self.name
            for offset,row in pairs:
                assert offset%7==0
                key=wire.keys[offset//7]
                assert row==key[1]
                writes.append(key)
            e=Event();e.record(self.stream)
            return e
    class Owner:
        def _restore_groups(self,groups,state_ready=None):
            ctx['restore_groups'](self,groups,state_ready=state_ready)
        def _key(self,k,v):return k,v
        def _event(self,name,**kwargs):logs.append((name,kwargs))
        _transfers=staticmethod(lambda t:t)
        _fence=staticmethod(lambda *s:None)
        _actual_payload=staticmethod(lambda name,keys:len(keys))
    x=Owner();x.ssd=SSD();x.device=0;x.stream=Stream();x.copy_stream=Stream();x.failed=False;x.layerwise=False
    x.layer_kind={i:'state' if i%4!=3 else 'kv' for i in range(48)}
    x.full_entry=None;x.index_workspaces={};x.layer_done_counter=Counter()
    x.leases=S(release=lambda x:None);x.completed_loads=[]
    x.scene='ssd';x.arm='composed'
    x.timings=S(span=lambda *a,**k:nullcontext(),finish=lambda:None)
    x.receive={kind:[S(shape=(width,)) for _ in range(depth)]for kind,width,depth in [('kv',64,4),('state',4,2)]}
    x.restore_codecs={k:S(payload_bytes=7)for k in x.receive}
    x.direct={k:Restore(k)for k in x.receive}
    plan=S(full={},state={})
    qs={}
    for j in range(n):
        plan.full[j]=list(range(j*1024,(j+1)*1024));plan.state[j]=[j]
        qs[j]=((S(keys=plan.full[j]),S(keys=[j]) if states else None),None)
    env={'KVSERVE_SSD_STATE_FIRST':str(int(early))}
    scope=dict(torch=fake_torch,time=time,os=S(environ=env),prepare_batch_indices=lambda *a:plan,logger=S(exception=lambda *a:None))
    exec(extract('parent_completed.py','Qwen38Linker','_restore_queued'),scope)
    with cf.ThreadPoolExecutor(4) as pool:
        x.ssd.executor=pool
        scope['_restore_queued'](x,qs,74)
    if fail:
        assert x.failed and errors==['simulated read failure'],errors
        assert set(published).issubset({0,1,2}) and not x.completed_loads[-1][1]
        return
    assert not x.failed and x.completed_loads[-1][1],errors
    assert sorted(writes)==sorted([('kv',k) for k in range(n*1024)]+[('state',k)for k in range(n) if states])
    assert sorted(published)==list(range(48))
    assert all(z[3]==(n if states else 0) for z in logs if z[0]=='release')
    assert all((z[2]<n*1024)==(z[1]<3 and early and states) for z in logs if z[0]=='release')
    if early and states:assert len(x.stream.waits)==(n+3)//4
    return sorted(writes)
if __name__=='__main__':
    for n in (1,4,8,12,16):
        assert build(n,True,None)==build(n,False,None)
        build(n,True,None,False)
        for failed in [('kv',63),('kv',n*1024-1),('state',n-1)]:build(n,True,failed)
    print('30 cases passed. Early state gates, all 48 layers, failure & no-state paths.')
