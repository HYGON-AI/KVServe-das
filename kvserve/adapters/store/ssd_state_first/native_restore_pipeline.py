"""Bounded native-L3 receive pipeline; codec and wire formats are unchanged."""
from collections import deque
import time
import torch


def restore_groups(owner, groups, recycle_async=False, state_ready=None):
    parts=[]
    for name,keys,targets in groups:
        if len(keys)!=len(targets):raise ValueError('Mismatched restore keys/targets')
        width=owner.receive[name][0].shape[0]
        parts.append([(name,keys[i:i+width],targets[i:i+width]) for i in range(0,len(keys),width)])
    chunks=[p[i] for i in range(max(map(len,parts),default=0)) for p in parts if i<len(p)]
    pending={n:deque(i for i,c in enumerate(chunks) if c[0]==n) for n in dict.fromkeys(c[0] for c in chunks)}
    counts={n:0 for n in pending};done={};jobs={};all_jobs=[]
    last_state=max((i for i,piece in enumerate(chunks) if piece[0]=='state'),default=-1)
    if state_ready is not None and last_state<0:raise ValueError('No GDN checkpoint to publish')
    def read_after(event,name,keys,wire,submitted):
        torch.cuda.set_device(owner.ssd.device)
        entered=time.monotonic_ns()
        if event is not None:event.synchronize()
        ready=time.monotonic_ns()
        result=owner.ssd.read_gpu(name,keys,wire)
        owner._event('native_read_queue',queue_ns=entered-submitted,recycle_wait_ns=ready-entered)
        return result
    def pump(name):
        if not pending[name]:return
        i=pending[name].popleft();_,keys,_=chunks[i]
        slot=counts[name]%len(owner.receive[name]);counts[name]+=1
        event=done.get((name,slot));wire=owner.receive[name][slot]
        typed=[owner._key(name,k) for k in keys]
        if recycle_async:
            task=owner.ssd.executor.submit(read_after,event,name,typed,wire,time.monotonic_ns())
        else:
            if event is not None:event.synchronize()
            task=owner.ssd.executor.submit(owner.ssd.read_gpu,name,typed,wire)
        jobs[i]=(task,slot);all_jobs.append(task)
    try:
        for slot in range(max((len(owner.receive[n]) for n in pending),default=0)):
            for name in pending:
                if slot<len(owner.receive[name]):pump(name)
        for i,(name,keys,targets) in enumerate(chunks):
            task,slot=jobs.pop(i);wire=task.result();c=owner.restore_codecs[name]
            pairs=[(j*c.payload_bytes,row) for j,rows in enumerate(targets) for row in rows]
            with owner.timings.span('native_l3_decode_writeback',owner.stream,object_kind=name,objects=len(keys)):
                completion=owner.direct[name].restore(wire,pairs)
            if getattr(owner.direct[name],'restore_returns_completion',False) and completion is not None:
                event=completion
            else:
                event=torch.cuda.Event();event.record(owner.stream)
            done[(name,slot)]=event
            if state_ready is not None and name=='state':
                # The completion can belong to a codec's private stream. Join
                # every state chunk before the layer counter becomes readable.
                owner.stream.wait_event(event)
                if i==last_state:
                    states_done=torch.cuda.Event();states_done.record(owner.stream)
                    state_ready(states_done)
            owner._event('restore_enqueue',object_kind=name,objects=len(keys),native_l3=True,buffer=slot)
            pump(name)
    except BaseException:
        for task in all_jobs:
            try:task.result()
            except BaseException:pass
        owner._fence(owner.stream)
        raise
