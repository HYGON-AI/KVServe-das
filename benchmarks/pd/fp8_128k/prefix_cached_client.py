"""P-hot/D-cold C/D test: seed unique histories, warm suffix, then timed original inputs."""
import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import math
import secrets
import statistics
import threading
import time
from full_prefill_client import emit, get_json, post

def digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def invoke(a,http,ids,room,salt,index,output,barrier):
    payload=dict(input_ids=ids,cache_salt=salt,bootstrap_host=a.bootstrap_host,
        bootstrap_port=a.bootstrap_port,bootstrap_room=room,
        sampling_params=dict(temperature=0,max_new_tokens=output,ignore_eos=True))
    barrier.wait(timeout=30)
    started=time.perf_counter_ns()
    sender=http.submit(post,a.prefill,payload,False,1800)
    receiver=http.submit(post,a.decode,payload|{'stream':True},True,1800)
    result,first,last,count=receiver.result()
    prefill=sender.result();done=time.perf_counter_ns()
    pm=prefill.get('meta_info',{});dm=result.get('meta_info',{})
    if ('error' in prefill or dm.get('finish_reason',{}).get('type')=='abort'
        or count!=output or dm.get('prompt_tokens')!=len(ids)):
        raise RuntimeError(('Incomplete request',prefill,result))
    return dict(index=index,room=room,input_tokens=len(ids),output_tokens=count,
        input_sha256=digest(ids),submit_ns=started,first_ns=first,last_ns=last,done_ns=done,
        ttft_ms=(first-started)/1e6,tpot_ms=(last-first)/max(1,count-1)/1e6,
        request_ms=(done-started)/1e6,prefill_meta=pm,decode_meta=dm,output_ids=result.get('output_ids'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefill',default='http://12.6.14.38:41820')
    p.add_argument('--decode',default='http://12.6.14.39:41821')
    p.add_argument('--bootstrap-host',default='12.6.14.38')
    p.add_argument('--bootstrap-port',type=int,default=41822)
    p.add_argument('--dataset',required=True)
    p.add_argument('--input-tokens',type=int,default=131072)
    p.add_argument('--new-tokens',type=int,default=128)
    p.add_argument('--output-tokens',type=int,default=1024)
    p.add_argument('--concurrency',type=int,default=8)
    p.add_argument('--arm',choices=['C','D'],required=True)
    p.add_argument('--room-flags',type=int,default=0)
    a=p.parse_args()
    depth=a.input_tokens-a.new_tokens
    assert 0<depth<a.input_tokens<=131072 and depth%64==0
    assert 1<=a.concurrency<=8
    data=json.loads(gzip.open(a.dataset,'rt').read())
    prompts=[list(x[:a.input_tokens]) for x in data['prefixes'][:a.concurrency]]
    assert len(prompts)==a.concurrency and all(len(x)==a.input_tokens for x in prompts)
    for url in (a.prefill,a.decode):emit('model_info',url=url,value=get_json(url+'/model_info'))
    base=secrets.randbits(30)<<33
    salts=[f'prefix128k-{base}-{i}' for i in range(a.concurrency)]
    serial=0
    def room():
        nonlocal serial
        serial+=1
        return base+serial*(1<<27)+a.room_flags*2048+382
    emit('configuration',**vars(a),waves=1,repeat=1,prefix_cache_reuse=True,
         history_tokens=depth,decode_prefix_cache=False,
         seeding_excluded_from_measurement=True,warmup_excluded_from_measurement=True,
         input_token_scope='Full logical input, including cached history; also report fresh-input throughput')
    with cf.ThreadPoolExecutor(max_workers=2*a.concurrency) as http, cf.ThreadPoolExecutor(max_workers=a.concurrency) as clients:
        def batch(stage,ids_list,output,expected_hit):
            barrier=threading.Barrier(a.concurrency+1)
            jobs=[clients.submit(invoke,a,http,ids,room(),salts[i],i,output,barrier) for i,ids in enumerate(ids_list)]
            started=time.perf_counter()
            emit('stage_started',stage=stage,requests=a.concurrency)
            barrier.wait(timeout=30)
            rows=[]
            for job in cf.as_completed(jobs):
                r=job.result();rows.append(r)
                emit('request' if stage=='formal' else stage+'_request',stage=stage,wave=0,**r)
                if r['prefill_meta'].get('cached_tokens')!=expected_hit:
                    raise RuntimeError(('Unexpected Prefill prefix hit',stage,expected_hit,r['prefill_meta']))
                # SGLang copies Prefill's hit counter through the P/D metadata.
                # This field is not Decode-local reuse. Verify cold Decode via
                # its launch flag plus the complete transferred/restored pages.
                if r['decode_meta'].get('cached_tokens')!=expected_hit:
                    raise RuntimeError(('Forwarded Prefill hit mismatch',r['decode_meta']))
            elapsed=time.perf_counter()-started
            emit('stage_summary',stage=stage,requests=len(rows),wall_s=elapsed,
                 cached_tokens=sum(r['prefill_meta']['cached_tokens'] for r in rows))
            return rows,elapsed
        batch('seed',[x[:depth] for x in prompts],1,0)
        # Change the first suffix token in warmup; the timed prompts remain byte-for-byte
        # identical to the previous C/D full-Prefill inputs and cannot hit the warm suffix.
        warm=[x[:depth]+[1000 if x[depth]!=1000 else 1001]+x[depth+1:] for x in prompts]
        batch('warmup',warm,4,depth)
        full_start=time.perf_counter()
        rows,elapsed=batch('formal',prompts,a.output_tokens,depth)
        wall=time.perf_counter()-full_start
    ttft=sorted(r['ttft_ms'] for r in rows)
    emit('run_summary',arm=a.arm,repeat=1,requests=len(rows),wall_s=wall,
         input_tok_s=sum(r['input_tokens'] for r in rows)/wall,
         fresh_input_tok_s=a.new_tokens*len(rows)/wall,
         output_tok_s=sum(r['output_tokens'] for r in rows)/wall,
         ttft_mean_ms=statistics.mean(ttft),ttft_p50_ms=statistics.median(ttft),
         ttft_p95_ms=ttft[math.ceil(.95*len(ttft))-1],
         tpot_mean_ms=statistics.mean(r['tpot_ms'] for r in rows),
         prefill_cached_tokens=sum(r['prefill_meta']['cached_tokens'] for r in rows),
         measured_new_tokens=a.new_tokens*len(rows),prefix_hit_ratio=depth/a.input_tokens)

if __name__=='__main__':main()
