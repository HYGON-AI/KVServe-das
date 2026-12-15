"""Sparse device-event and host handoff observations; no added synchronize."""
import gc,json,logging,os,time
import torch
log=logging.getLogger(__name__)

class HandoffProbe:
    def __init__(self,rank):
        self.rank=rank;self.pending=[];self.active=None;self.gc_ns=0;self.gc_start=None
        self.enabled=os.getenv('KVSERVE_HANDOFF_PROBE')=='1'
        if self.enabled:gc.callbacks.append(self.gc_callback)
    def gc_callback(self,phase,info):
        if phase=='start':self.gc_start=time.perf_counter_ns()
        elif self.gc_start is not None:self.gc_ns+=time.perf_counter_ns()-self.gc_start;self.gc_start=None
    def begin(self,batch,scheduler):
        self.active=None
        if not self.enabled or batch is None or not batch.reqs:return
        lens=[len(r.output_ids) for r in batch.reqs]
        step=min(lens)
        if step>8 and step%64:return
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        stream=torch.cuda.current_stream()
        payload=dict(rank=self.rank,step=step,max_step=max(lens),bs=len(lens),
                     rooms=[r.bootstrap_room for r in batch.reqs],host_start_ns=time.monotonic_ns(),
                     gc_ns=self.gc_ns,stream=int(stream.cuda_stream),
                     running_transfers=len(scheduler.disagg_decode_transfer_queue.queue),
                     pending_prealloc=len(scheduler.disagg_decode_prealloc_queue.queue))
        start.record(stream);self.active=(start,end,payload)
    def submitted(self):
        if self.active:
            self.active[1].record(torch.cuda.current_stream())
            self.active[2]['host_submitted_ns']=time.monotonic_ns()
    def complete(self):
        if self.active:
            self.active[2]['host_result_ns']=time.monotonic_ns()
            self.active[2]['gc_delta_ms']=(self.gc_ns-self.active[2].pop('gc_ns'))/1e6
            self.pending.append(self.active);self.active=None
        rest=[]
        for start,end,payload in self.pending:
            if end.query():
                payload['stream_elapsed_ms']=start.elapsed_time(end)
                log.info('KVS_HANDOFF_SAMPLE %s',json.dumps(payload,sort_keys=True))
            else:rest.append((start,end,payload))
        self.pending=rest
