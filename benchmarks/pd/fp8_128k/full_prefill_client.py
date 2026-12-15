"""Full-Prefill P/D benchmark: no history seeding and no reusable cache salt."""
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
import urllib.error
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False), flush=True)

def get_json(url, timeout=10):
    with OPENER.open(url, timeout=timeout) as r:
        return json.load(r)

def post(url, payload, streaming=False, timeout=14400):
    req = urllib.request.Request(url+'/generate', data=json.dumps(payload).encode(),
                                 headers={'Content-Type':'application/json'})
    try:
        with OPENER.open(req, timeout=timeout) as r:
            if not streaming:
                return json.load(r)
            first = last = None
            count = 0
            final = None
            for line in r:
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                final = json.loads(data)
                if 'error' in final:
                    raise RuntimeError(final)
                n = final.get('meta_info',{}).get('completion_tokens',0)
                if n > count:
                    last = time.perf_counter_ns()
                    if first is None:
                        first = last
                    count = n
            if first is None:
                raise RuntimeError(('No streamed token',final))
            return final,first,last,count
    except urllib.error.HTTPError as e:
        raise RuntimeError((url,e.code,e.read(4096).decode('utf-8','replace'))) from e

def invoke(a,http,ids,room,salt,index,barrier):
    payload = dict(input_ids=ids,cache_salt=salt,bootstrap_host=a.bootstrap_host,
                   bootstrap_port=a.bootstrap_port,bootstrap_room=room,
                   sampling_params=dict(temperature=0,max_new_tokens=a.output_tokens,ignore_eos=True))
    barrier.wait(timeout=30)
    start = time.perf_counter_ns()
    timeout=180 if a.input_tokens<=512 else 14400
    p = http.submit(post,a.prefill,payload,False,timeout)
    d = http.submit(post,a.decode,payload|{'stream':True},True,timeout)
    result,first,last,count = d.result()
    prefill = p.result()
    done = time.perf_counter_ns()
    dm = result.get('meta_info',{})
    pm = prefill.get('meta_info',{})
    if ('error' in prefill or dm.get('finish_reason',{}).get('type')=='abort'
        or count!=a.output_tokens or dm.get('prompt_tokens')!=len(ids)):
        raise RuntimeError(('Incomplete request',prefill,result))
    # A performance row is invalid if any input was served from cached history.
    if pm.get('cached_tokens') != 0:
        raise RuntimeError(('Full Prefill not confirmed',pm))
    return dict(index=index,room=room,input_tokens=len(ids),output_tokens=count,
                input_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                submit_ns=start,first_ns=first,last_ns=last,done_ns=done,
                ttft_ms=(first-start)/1e6,tpot_ms=(last-first)/max(1,count-1)/1e6,
                request_ms=(done-start)/1e6,prefill_meta=pm,decode_meta=dm,
                output_ids=result.get('output_ids'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefill',default='http://12.6.14.38:41820')
    p.add_argument('--decode',default='http://12.6.14.39:41821')
    p.add_argument('--bootstrap-host',default='12.6.14.38')
    p.add_argument('--bootstrap-port',type=int,default=41822)
    p.add_argument('--dataset',required=True)
    p.add_argument('--input-tokens',type=int,default=131072)
    p.add_argument('--output-tokens',type=int,default=1024)
    p.add_argument('--concurrency',type=int,default=8)
    p.add_argument('--waves',type=int,default=4)
    p.add_argument('--arm',required=True,choices=['A','B','C','D','qualify'])
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--room-flags',type=int,default=0)
    a=p.parse_args()
    if not 1<=a.concurrency<=8 or not 1<=a.input_tokens<=131072:
        p.error('This qualification targets up to 8 requests and 128K tokens')
    dataset=json.loads(gzip.open(a.dataset,'rt').read())
    prompts=[list(x[:a.input_tokens]) for x in dataset['prefixes'][:a.concurrency]]
    if any(len(x)!=a.input_tokens for x in prompts):raise ValueError('Insufficient input tokens')
    for url in (a.prefill,a.decode):
        emit('model_info',url=url,value=get_json(url+'/model_info'))
    base=secrets.randbits(30)<<33
    measurements=[]
    emit('configuration',**vars(a),prefix_cache_reuse=False)
    full_start=time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=2*a.concurrency) as http, cf.ThreadPoolExecutor(max_workers=a.concurrency) as clients:
        for wave in range(a.waves):
            barrier=threading.Barrier(a.concurrency+1)
            jobs=[]
            for i,ids in enumerate(prompts):
                serial=wave*a.concurrency+i+1
                # Bits 11..25 are the explicit transport experiment flags.
                # Keep request uniqueness above that range: shifting by 20
                # accidentally enables GDN_EARLY/INT3/etc as serial increases.
                room=base+serial*(1<<27)+a.room_flags*2048+382
                salt=f'full128k-{base}-{serial}'
                jobs.append(clients.submit(invoke,a,http,ids,room,salt,i,barrier))
            start=time.perf_counter()
            emit('wave_started',wave=wave,requests=a.concurrency)
            barrier.wait(timeout=30)
            rows=[]
            for job in cf.as_completed(jobs):
                row=job.result();rows.append(row)
                emit('request',wave=wave,**row)
            elapsed=time.perf_counter()-start
            measurements.extend(rows)
            emit('wave_summary',wave=wave,wall_s=elapsed,requests=len(rows),
                 input_tok_s=sum(r['input_tokens'] for r in rows)/elapsed,
                 output_tok_s=sum(r['output_tokens'] for r in rows)/elapsed,
                 ttft_mean_ms=statistics.mean(r['ttft_ms'] for r in rows),
                 ttft_p50_ms=statistics.median(r['ttft_ms'] for r in rows),
                 tpot_mean_ms=statistics.mean(r['tpot_ms'] for r in rows))
    wall=time.perf_counter()-full_start
    ttft=sorted(r['ttft_ms'] for r in measurements)
    emit('run_summary',arm=a.arm,repeat=a.repeat,requests=len(measurements),wall_s=wall,
         input_tok_s=sum(r['input_tokens'] for r in measurements)/wall,
         output_tok_s=sum(r['output_tokens'] for r in measurements)/wall,
         ttft_mean_ms=statistics.mean(ttft),ttft_p50_ms=statistics.median(ttft),
         ttft_p95_ms=ttft[math.ceil(.95*len(ttft))-1],
         tpot_mean_ms=statistics.mean(r['tpot_ms'] for r in measurements),
         prefill_cached_tokens=sum(r['prefill_meta']['cached_tokens'] for r in measurements))

if __name__=='__main__':main()
