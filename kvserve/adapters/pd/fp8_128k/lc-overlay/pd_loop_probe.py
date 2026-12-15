"""Host wall-clock instrumentation, never labelled GPU kernel time."""
import cProfile,json,logging,os,pstats,time
from pathlib import Path
log=logging.getLogger(__name__)

class LoopProbe:
    def __init__(self,rank):
        self.enabled=os.environ.get('KVSERVE_LOOP_PROBE')=='1'
        self.rank=rank;self.rows=[];self.profile=None;self.profile_steps=0;self.profile_done=False
        self.profile_allowed=os.environ.get('KVSERVE_LOOP_CPROFILE')=='1'
    def begin(self,scheduler):
        if not self.enabled:return
        batch=getattr(scheduler,'running_batch',None)
        requests=getattr(batch,'reqs',[]) if batch else []
        self.sample=bool(requests) and all(len(r.output_ids)>=16 for r in requests)
        if not self.sample:self.rows.clear()
        if self.sample and self.profile_allowed and not self.profile_done and self.profile is None:
            self.profile=cProfile.Profile()
        if self.sample and self.profile is not None:self.profile.enable()
        self.last=time.perf_counter_ns();self.marks={}
    def mark(self,name):
        if not self.enabled:return
        now=time.perf_counter_ns();self.marks[name]=(now-self.last)/1e6;self.last=now
    def end(self,batch):
        if not self.enabled:return
        if self.profile is not None:
            self.profile.disable()
            if self.sample:self.profile_steps+=1
            if self.profile_steps>=32:
                stats=pstats.Stats(self.profile)
                rows=[dict(file=k[0],line=k[1],function=k[2],primitive=v[0],calls=v[1],self_s=v[2],cumulative_s=v[3]) for k,v in stats.stats.items()]
                Path(f'/tmp/kvs-loop-profile-rank{self.rank}.json').write_text(json.dumps(sorted(rows,key=lambda r:r['cumulative_s'],reverse=True)))
                log.info('KVS_LOOP_CPROFILE_SAVED rank=%d steps=%d',self.rank,self.profile_steps)
                self.profile=None;self.profile_done=True
        if not self.sample or not batch:return
        self.rows.append(self.marks)
        if len(self.rows)>=64:
            keys=set().union(*(x.keys() for x in self.rows))
            payload={k:sum(x.get(k,0) for x in self.rows)/len(self.rows) for k in keys}
            log.info('KVS_LOOP_BLOCK rank=%d steps=%d host_mean_ms=%s',self.rank,len(self.rows),json.dumps(payload,sort_keys=True))
            self.rows.clear()
