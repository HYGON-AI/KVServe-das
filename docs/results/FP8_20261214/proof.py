"""Offline reaggregation of the 64K KVServe qualification (only Python stdlib)."""
from pathlib import Path
from collections import Counter
from statistics import mean, median
import gzip, hashlib, json, math, tarfile
DIR=Path(__file__).resolve().parent

def check(ok, label):
    if not ok:raise ValueError(label)
def near(x,y,name):
    check(math.isclose(x,y,rel_tol=2e-9,abs_tol=2e-8), (name,x,y))
def union_ns(rows):
    total=end=0
    for x,y in sorted((q['start_ns'],q['end_ns']) for q in rows):
        check(x<=y,'time reversed')
        total+=max(0,y-max(x,end))
        end=max(end,y)
    return total

def validate(get,key,row,old,raw):
    def doc(name):return json.loads(get(key+'/'+name+'.json'))
    def events(name):return [json.loads(l) for l in gzip.decompress(get(key+'/'+name+'.jsonl.gz')).splitlines()]
    client=doc('client')
    qs=client['requests']
    proof=doc('receipt')
    all_events=events('events')
    cfg=proof['configuration']
    pd=cfg['scene']=='pd'
    n=row['concurrency']
    req=4*n
    check(row['requests']==len(qs)==req and n in ((20,) if pd else (8,16)),'requests')
    check(cfg['length']==65536 and cfg['output']==(4 if pd else 16),'limits')
    check(row['input_recipe_sha256']==old['input_recipe_sha256']==raw['input_recipe_sha256'],'input recipe')
    check(row['arm']==old['arm']==cfg['test_group']=='kvserve' and raw['arm']=='raw','groups')
    check(proof['qualification_passed'] and proof['dispatch']['passed'] and row['qualification_passed'],'qualification')
    check(row['graph_requested']==cfg['graph_requested']==old['graph_requested']==dict(prefill=False,decode=True),'graphs')
    check(row['recomputed_historical_tokens']==0 and not proof['accuracy_verified'],'scope')
    check(all(x['output_tokens']==cfg['output'] and x['input_tokens']==(65536 if pd else 66036) for x in qs),'client sizes')
    e=lambda name:[x for x in all_events if x.get('event')==name]
    expected_history=(65408 if pd else 65536)*req
    check(row['cached_historical_tokens']==expected_history,'history')
    if pd:
        check(all(x['prefill_cached_tokens']==65408 and x['spec_verify_ct']==0 for x in qs),'prefix')
        check(len(client['waves'])==4 and list(Counter(x['round']for x in qs).values())==[20]*4,'P/D waves')
        for x in qs:
            near(x['ttft_ms'],(x['first_ns']-x['submit_ns'])/1e6,'ttft_ms')
            near(x['tpot_ms'],(x['last_ns']-x['first_ns'])/3e6,'tpot_ms')
        times=[q['ttft_ms']/1000 for q in qs]
        per=[q['tpot_ms']for q in qs]
        duration=(max(q['submit_ns']+round(q['request_ms']*1e6) for q in qs)-min(q['submit_ns'] for q in qs))/1e9
        calls=events('send')
        check(all(x['status']==0 for x in calls),'send status')
        counts=Counter()
        for v in calls:counts[v['kind']]+=v['payload_bytes']
        check(dict(counts)==proof['kind_bytes'],'component sizes')
        rooms={str(q['room']) for q in qs}
        check(len(rooms)==req and {str(x['room'])for x in calls}==rooms,'room correlation')
        target={(a,i):1024 for a in rooms for i in (0,1)}
        for name in ('QWEN_PACKET127_SEND','QWEN_PACKET127_RESTORE','QWEN_FULL153_RESTORE'):
            pages=Counter()
            for v in e(name):pages[str(v['room']),v['rank']]+=int(v['pages'])
            check(pages==target,name)
            if name!='QWEN_FULL153_RESTORE':
                check(sum(int(x['wire'])for x in e(name))==counts['kvserve_frame'],name+' bytes')
        check(Counter((str(v['room']),v['rank'])for v in e('GDN_INT4_SEND') if int(v['layers'])==36)=={k:1 for k in target},'GDN')
        # A successful total alone could hide a skipped rank or a duplicated frame.
        def wire_trace(tag):
            parts=e(tag)
            check(all(int(t['pages'])==256 and int(t['tokens'])==16384 for t in parts),tag+' shape')
            return Counter((str(t['room']),t['rank'],int(t['wire']))for t in parts)
        sent=wire_trace('QWEN_PACKET127_SEND')
        observed=Counter((str(t['room']),t['rank'],int(t['payload_bytes']))
                         for t in calls if t['kind']=='kvserve_frame')
        check(sent==observed==wire_trace('QWEN_PACKET127_RESTORE'),'per-room frame sizes')
        check(all(x['tp2_path']=='meta49_h1' for x in e('QWEN_FULL153_RESTORE')),'TP2 receiver')
        for kind,count in [('kvserve_frame',4),('gdn_int4',1),('qwen_aux_bundle',1),('other',1)]:
            states=Counter((str(t['room']),t['rank']) for t in calls if t['kind']==kind and t['payload_bytes']>0)
            check(states=={k:count for k in target},kind+' multiplicity')
        graphs=row['actual_graph']
        check(all(not g['prefill_actual_graph_seen'] for g in graphs.values())
              and any(k.endswith('-decode') and z['decode_actual_graph_seen'] for k,z in graphs.items()),'P/D graphs')
        size=row['transmitted_payload_bytes']
    else:
        s=client['summary']
        recorded=doc('summary')
        check(s['concurrency']==n and s['prefix_tokens']==65536 and s['count']==req and not s['forced_cpu_restore'],'storage workload')
        check(not recorded['smoke'] and not recorded['qualification_errors'] and not recorded['accuracy_verified'],'formal store run')
        check(recorded['actual_graph_by_rank']==row['actual_graph'],'store graph report')
        near(recorded['client_tpot_mean_s']*1000,row['tpot_mean_ms'],'store TPOT summary')
        near(recorded['full_window_output_token_s'],row['output_token_s'],'store full output summary')
        near(recorded['client_ttft_mean_s'],row['ttft_mean_s'],'store TTFT summary')
        check(proof['ple_startup_passed'] and not s['pilot'] and s['rounds']==4,'store checks')
        check(s['recipe_sha256']==row['input_recipe_sha256'] and s['new_prefill_tokens']==500,'store recipe')
        check(len(s['waves'])==4 and Counter(q['turn'] for q in qs)=={i:n for i in (1,2,3,4)},'store waves')
        check(all(q['actual_cached_tokens']==65536 and q['first_frame_tokens']==1 for q in qs),'cache')
        check(len(client['forward'])==req and {x['rid'] for x in client['forward']}=={q['server_rid'] for q in qs}
              and all(x['tp4_copies']==4 and x['start']==65536 and x['length']==500 for x in client['forward']),'new forward')
        check(row['actual_new_forward_tokens']==500*req,'new input')
        duration=(s['wall_end_ns']-s['wall_start_ns'])/1e9
        near(duration,s['experiment_wall_s'],'store wall')
        times=[(q['first_token_ns']-q['started_ns'])/1e9 for q in qs]
        per=[(q['last_token_ns']-q['first_token_ns'])/15e6 for q in qs]
        hbm=cfg['scene']=='hbm_cpu_offload'
        calls=e('cpu_cache_read' if hbm else 'native_l3_read')
        check(all(s['wall_start_ns']<=x['start_ns']<s['wall_end_ns'] for x in calls),'read scope')
        for i in range(4):
            rank=lambda kind:[v for v in e(kind) if v['rank']==i]
            check(any(q['passed'] for q in rank('ple_codec_startup_check')),'PLE')
            check(any(q['full_layers']==12 and q['full_cache_dtype']=='fp8_e5m2' for q in rank('lc67_runtime_bound')),'FP8 dispatch')
            model=rank('model_host_forward')
            pre=[q for q in model if q['mode'].endswith('EXTEND')]
            dec=[q for q in model if q['mode'].endswith('DECODE')]
            check(pre and not any(q['can_run_graph'] for q in pre) and dec and all(q['can_run_graph'] for q in dec),'store graphs')
            check(sum(q['input_elements']for q in pre)==req*500,'batch coverage')
            graphs=row['actual_graph'][str(i)]
            check(graphs['prefill']==dict(calls=len(pre),used=0) and
                  graphs['decode']==dict(calls=len(dec),used=len(dec)),'observed graph totals')
            check(sum(x['rank']==i for x in calls)==recorded['restoration_calls_by_rank'][i],'reads per rank')
            check(all(not x['hadamard'] and x['head_dim']==256 and len(x['mixhq_levels'])==12
                      for x in rank('lc67_runtime_bound')),'storage input format')
            check(all(x['frame_error']==0 for x in rank('lc67_decode_complete')),'decoder error')
            if hbm:
                check([x['capacity_bytes']for x in rank('cpu_cache_bound')]==[16*2**30],'fixed cache')
                check(not e('native_l3_read'),'CPU path')
                if cfg.get('store_profile')=='fp8-1214-slab':
                    alloc=rank('cpu_blocks_ready')
                    reserved=rank('cpu_blocks_reserved')
                    if 'overlay/cpu_memory_io_core.py' in cfg['fp8_store_runtime_sha256']:
                        check(n==16 and len(reserved)==1 and reserved[0]['allocated_bytes']==3<<30
                            and reserved[0]['blocks']==12 and reserved[0]['block_bytes']==256<<20
                            and reserved[0]['resident_bytes']==0 and reserved[0]['pinned']
                            and reserved[0]['allocation_policy']=='startup_prefix_then_first_write'
                            and reserved[0]['capacity_bytes']==16<<30 and reserved[0]['monotonic_ns']<s['wall_start_ns'],
                            'startup prefix backing')
                    else:
                        check(not reserved,'unexpected pinned reserve')
                    puts=rank('cpu_cache_put')
                    check(len(alloc)==1 and alloc[0]['allocation_policy']=='first_write'
                          and alloc[0]['blocks']==64 and alloc[0]['block_bytes']==256<<20 and
                          alloc[0]['pinned'] and alloc[0]['allocated_bytes']==256<<20,'first write allocation')
                    check(puts and all(0<=v['resident_bytes']<=v['allocated_bytes']<=16*2**30 for v in puts),'physical CPU pool')
                    check(all(x['allocated_bytes']<=y['allocated_bytes'] for x,y in zip(puts,puts[1:])), 'block lifetime')
            else:
                check(sum(x['logical_pages']for x in rank('selected153_materialize'))==req*1024,'SSD pages by rank')
                check(rank('lc67_decode_complete'),'SSD decoder')
                if cfg.get('store_profile')=='fp8-1214-split':
                    check(sum(x['requests'] for x in rank('ssd_state_first') if x['layers']==3)==req,'state first')
                    check(any(x['kv_width']==64 and x['kv_depth']==4 for x in rank('native_receive_config')),'native width')
                check(rank('native_l3_read') and all(q['objects']==q['disk_only_keys'] for q in rank('native_l3_read')),'SSD only')
                check(all(z['memory_replicas']==0 for z in rank('native_disk_barrier')),'replicas')
        if not hbm:
            physical=recorded['container_physical_read_bytes_by_wave']
            check(len(physical)==4 and all(x>0 for x in physical),'SSD physical reads')
        check(recorded['read_payload_bytes']==row['read_payload_bytes'],'storage receipt')
        size=row['read_payload_bytes']
    check(sum(x['payload_bytes'] for x in calls)==size,'payload size')
    near(union_ns(calls)/1e9,row['read_or_send_api_s'],'API union')
    near(duration,row['full_wall_s'],'wall')
    near(mean(times),row['ttft_mean_s'],'TTFT')
    near(median(times),row['ttft_p50_s'],'p50')
    near(req*(128 if pd else 500)/duration,row['fresh_input_token_s'],'new input')
    near(mean(per),row['tpot_mean_ms'],'TPOT')
    near(sum(q['input_tokens'] for q in qs)/duration,row['input_token_s'],'input')
    near(sum(q['output_tokens'] for q in qs)/duration,row['output_token_s'],'output')
    return req

def pd_timing(records, requests, send):
    """Bound host-side timing on each node separately, including all waves."""
    byroom={str(k['room']):k for k in requests}
    check(len(records)==len(requests)*2,'Decode ranks')
    check({(x['room'],x['rank'])for x in records}=={(r,i)for r in byroom for i in (0,1)},'Decode rooms')
    rows=[]
    for wave in sorted({x['round'] for x in requests}):
        cells=[v for v in records if byroom[v['room']]['round']==wave]
        qs=[x for x in requests if x['round']==wave]
        span=[x for x in send if byroom[str(x['room'])]['round']==wave]
        check(all(c['notice_ns']<=c['observed_ns']<=c['ready_ns']<=c['admit_ns'] for c in cells),'rank clock ordering')
        tail=max(cells,key=lambda c:c['observed_ns']-c['notice_ns'])
        delay=lambda c:(c['observed_ns']-c['notice_ns'])/1e6
        rows.append(dict(measured_wave=len(rows)+1,
            payload_bytes=sum(x['payload_bytes'] for x in span),
            prefill_send_span_ms=(max(x['end_ns'] for x in span)-min(x['start_ns']for x in span))/1e6,
            decode_notice_to_observation_max_ms=delay(tail),
            decode_notice_to_observation_median_ms=median([delay(c) for c in cells]),
            slowest_index=byroom[tail['room']]['index'],slowest_rank=tail['rank'],
            slowest_observation_to_state_ms=(tail['ready_ns']-tail['observed_ns'])/1e6,
            tpot_ms=mean([q['tpot_ms'] for q in qs])))
    return rows

def cpu_write_summary(get, key):
    """Count growth events in the timed window and find observed host-side stalls."""
    events=[json.loads(x)for x in gzip.decompress(get(key+'/events.jsonl.gz')).splitlines()]
    s=json.loads(get(key+'/client.json'))['summary']
    b,end=s['wall_start_ns'],s['wall_end_ns']
    def rows(i,name):
        return [x for x in events if x['rank']==i and x['event']==name]
    out=[]
    for i in range(4):
        initial=rows(i,'cpu_blocks_ready')+rows(i,'cpu_blocks_reserved')
        startup=sum(x['allocation_ns']for x in initial)/1e9
        backed=initial[-1]['allocated_bytes']
        grown=[]
        timed=[]
        for x in rows(i,'cpu_cache_put'):
            check(backed<=x['allocated_bytes']<=16<<30,'CPU backing order')
            if b<=x['start_ns']<end:
                elapsed=(x['end_ns']-x['start_ns'])/1e9
                timed.append(elapsed)
                if x['allocated_bytes']>backed:
                    grown.append(dict(before=backed,after=x['allocated_bytes'],start_s=(x['start_ns']-b)/1e9,write_s=elapsed))
            backed=x['allocated_bytes']
        check(timed and min(timed)>=0,'observed CPU puts')
        out.append(dict(rank=i,initial_bytes=initial[-1]['allocated_bytes'],setup_s=startup,
                        growth=grown,longest_write_s=max(timed),calls=len(timed)))
    groups=[x['batch_size'] for x in rows(0,'model_host_forward') if x['mode'].endswith('EXTEND')]
    sub=[]
    for elem in groups:
        if not sub or sum(sub[-1])==16:sub.append([])
        sub[-1].append(elem)
    check(len(sub)==4 and all(sum(z)==16 for z in sub),'HBM16 waves')
    return dict(ranks=out,batches=sub,initial_s_max=max(x['setup_s']for x in out),
                max_write_s=max(x['longest_write_s']for x in out),
                total_growth_calls=sum(len(x['growth'])for x in out))

def hbm_timings(qs,s,row):
    check(s['count']==len(qs)==64 and s['concurrency']==16,'HBM16 samples')
    check(Counter(x['turn'] for x in qs)=={n:16 for n in range(1,5)},'HBM16 waves')
    check(all(x['input_tokens']==66036 and x['output_tokens']==16 and x['actual_cached_tokens']==65536 for x in qs),'HBM16 lengths')
    check(s['wall_start_ns']<=min(x['started_ns'] for x in qs) and s['wall_end_ns']>=max(x['ended_ns']for x in qs),'window bounds')
    wall=(s['wall_end_ns']-s['wall_start_ns'])/1e9
    near(wall,row['full_wall_s'],'archived client full duration')
    first=lambda x:(x['first_token_ns']-x['started_ns'])/1e9
    per=lambda x:(x['last_token_ns']-x['first_token_ns'])/15e6
    times=sorted(first(x) for x in qs)
    check(times[0]>0 and all(per(x)>=0 for x in qs),'monotonic client')
    near(mean(times),row['ttft_mean_s'],'HBM16 client mean')
    near(median(times),row['ttft_p50_s'],'HBM16 client median')
    near(mean(per(x) for x in qs),row['tpot_mean_ms'],'HBM16 TPOT')
    for k,n in [('input_token_s',66036),('fresh_input_token_s',500),('output_token_s',16)]:
        near(len(qs)*n/wall,row[k],k)
    waves=[]
    for i in range(1,5):
        part=[x for x in qs if x['turn']==i]
        span=(max(x['ended_ns']for x in part)-min(x['started_ns'] for x in part))/1e9
        waves.append(dict(wave=i,ttft_s=mean(first(x) for x in part),
                          tpot_ms=mean(per(x)for x in part),request_span_s=span))
    return dict(waves=waves,p95_s=times[math.ceil(.95*len(times))-1])
